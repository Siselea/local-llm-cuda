"""Drive Strata's engine in --serve line-protocol mode (the way control/serve/server.py does)
to obtain a greedy continuation AND per-token logprobs (`LP` lines) for a fixed prompt.

Why: `strata.exe` (generate CLI) here requires --spec/--native for the IQ pack, and its
--dump-logits produced a 0-byte file on both 0.1.83 and 0.1.77.  Serve mode's protocol
(GEN <max_new> [keys] <ids...>  ->  T <id> / LP <logprob> [id:logprob ...] / DONE) exists
and is what the Strata HTTP server wraps (D:\\starata\\Strata\\control\\serve\\server.py:834,
2955-2968, 1684-1693).  We talk to exactly our own child process on stdin/stdout.

Usage:
  D:\\starata\\Strata\\control\\python\\python.exe engine\\build\\ref-qwen4\\strata_serve_ref.py \
      --ids-file engine\\build\\ref-qwen4\\prompt-raw.ids.txt --max-new 4 --logprobs 8 \
      --name raw --out engine\\build\\ref-qwen4
"""
from __future__ import annotations
import argparse
import json
import os
import pathlib
import queue
import subprocess
import sys
import threading
import time

EXE = pathlib.Path(os.environ.get("LOCALAPPDATA", r"C:\Users\32040\AppData\Local")) / (
    r"Strata\components\shapes\q4_lite\engine\0.1.83-windows-x86_64-cuda-cuda13\strata.exe")
MODELS = pathlib.Path(r"D:\stratamodle\models\qwen4-35b-a3b")
PACK = pathlib.Path(r"D:\stratamodle\packs\qwen4-35b-a3b-ud-iq4_xs")


def model_args() -> list[str]:
    args = [
        "--pack", str(PACK),
        "--native", str(MODELS / "trunk40-UD-IQ4_XS.gguf"),
        "--native-dense-gguf", str(MODELS / "trunk40-UD-IQ4_XS.gguf"),
        "--ple-gguf", str(MODELS / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"),
        "--mmap-experts",
        "--spec", "2",
        "--prefill", "64",
        "--expert-profile", str(MODELS / "expert-profile-40x256.bin"),
        "--expert-cache", "auto",
        "--loop-adapter", str(MODELS / "Qwen4-35B-A3B-Loop.safetensors"),
        "--loop-passes", "2",
        "--loop-coda", "universal",
        "--max-context", "256",
    ]
    return args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--ids-file2", action="append", default=[], help="extra requests, sent in order")
    ap.add_argument("--max-new", type=int, default=4)
    ap.add_argument("--logprobs", type=int, default=8)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parent))
    ap.add_argument("--greedy", action="store_true", default=True)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--extra-key", default="")
    ap.add_argument("--extra-arg", action="append", default=[], help="extra CLI args appended to the engine command")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logpath = out / f"serve-{a.name}.log"
    env = dict(os.environ)
    if a.deterministic:
        env["STRATA_DETERMINISTIC"] = "1"
    cmd = [str(EXE), "--serve", *model_args(), *a.extra_arg]
    logf = open(logpath, "w", encoding="utf-8", errors="replace")
    logf.write("CMD: " + subprocess.list2cmdline(cmd) + "\n")
    logf.flush()
    t0 = time.time()
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=logf, text=True, encoding="utf-8", errors="replace", bufsize=1,
                         env=env, cwd=str(EXE.parent))
    q: "queue.Queue[str | None]" = queue.Queue()

    def reader():
        try:
            for line in p.stdout:
                q.put(line.rstrip("\n"))
        finally:
            q.put(None)

    threading.Thread(target=reader, daemon=True).start()

    def wait_line(deadline_s, want_ready=False):
        end = time.time() + deadline_s
        while True:
            left = end - time.time()
            if left <= 0:
                return None
            try:
                line = q.get(timeout=min(left, 1.0))
            except queue.Empty:
                continue
            if line is None:
                return "EOF"
            logf.write(line + "\n")
            logf.flush()
            print("ENGINE:", line[:400], flush=True)
            if want_ready and line.startswith("READY"):
                return line
            if not want_ready:
                return line

    ready = wait_line(600, want_ready=True)
    print(f"[{time.time()-t0:.1f}s] ready={ready!r}", flush=True)
    if not ready or ready == "EOF":
        logf.write(f"FAILED to become ready (rc={p.poll()})\n"); logf.close()
        sys.exit(3)
    files = [a.ids_file] + list(a.ids_file2)
    result = {"name": a.name, "exe": str(EXE), "args": model_args() + list(a.extra_arg), "logprobs": a.logprobs,
              "requests": []}
    for k, f in enumerate(files):
        txt = pathlib.Path(f).read_text(encoding="utf-8")
        ids = [int(x) for x in txt.replace(",", " ").split()]
        key = f" logprobs={a.logprobs}" if a.logprobs else ""
        if a.extra_key:
            key += " " + a.extra_key
        line = f"GEN {a.max_new}{key} " + ",".join(map(str, ids)) + "\n"
        logf.write("SEND: " + line); logf.flush()
        t1 = time.time()
        p.stdin.write(line); p.stdin.flush()
        toks, lps = [], []
        done_line = None
        while True:
            got = wait_line(1800, want_ready=False)
            if got is None:
                logf.write("TIMEOUT waiting for request\n"); logf.flush(); break
            if got == "EOF":
                logf.write("ENGINE EOF\n"); logf.flush(); break
            if got.startswith("T "):
                toks.append(int(got[2:].strip()))
            elif got.startswith("LP "):
                lps.append(got)
            elif got.startswith("DONE"):
                done_line = got
                break
            elif got.startswith("ERR"):
                done_line = got
                break
        rec = {"ids_file": f, "prompt_ids": ids, "send": line.strip(), "tokens": toks,
               "lp_lines": lps, "done_line": done_line, "elapsed_s": time.time() - t1,
               "tokens_elapsed_s": None}
        result["requests"].append(rec)
        print(f"[{time.time()-t0:.1f}s] tokens={toks} done={done_line!r}", flush=True)
        for lp in lps:
            print("   ", lp[:300], flush=True)
    (out / f"serve-{a.name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    try:
        p.stdin.close()
    except Exception:
        pass
    try:
        p.wait(timeout=15)
    except subprocess.TimeoutExpired:
        p.terminate()
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
    logf.write(f"EXIT rc={p.returncode}\n"); logf.close()
    print(f"wrote {out / f'serve-{a.name}.json'} rc={p.returncode}")


if __name__ == "__main__":
    main()
