"""Hot-expert pin A/B runner (35B decode).

Runs the same generation once per configuration (baseline + pinned top-N), captures the
decode tok/s, the generated token ids, and the `[placement] expert_pin` line, then prints
a table and writes build/pin_ab/summary.json.

Usage:
    python tools/pin_ab.py --model <35B.gguf> --pin-dir build --pins 16,32,64 \
        --ids 760,6511,314,9338,369,11751,11,264 --n 128 --ctx 4096
    # tiny smoke test of the runner itself:
    python tools/pin_ab.py --model <tiny.gguf> --pin-dir build/tmp_pin \
        --pin-prefix tiny_pin --pins 2 --ids 1,2,3 --n 8 --ctx 64
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path


def parse_run(text):
    out = {"decode_tok_s": None, "prefill_ms": None, "gen": None, "pin_line": None,
           "load_ok": True}
    for line in text.splitlines():
        m = re.search(r"prefill ([\d.]+) ms, decode ([\d.]+) ms/token \(([\d.]+) tok/s\)", line)
        if m:
            out["prefill_ms"] = float(m.group(1))
            out["decode_tok_s"] = float(m.group(3))
        if line.strip().startswith("gen"):
            out["gen"] = line.split(":", 1)[1].strip() if ":" in line else ""
        if "[placement] expert_pin:" in line:
            out["pin_line"] = line.strip()
    if "error:" in text or "bad_alloc" in text:
        out["load_ok"] = False
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="hot-expert pin decode A/B")
    ap.add_argument("--model", required=True)
    ap.add_argument("--engine", default="build/engine.exe")
    ap.add_argument("--pin-dir", default="build")
    ap.add_argument("--pin-prefix", default="35b_pin")
    ap.add_argument("--pins", default="16,32,64")
    ap.add_argument("--ids", default="760,6511,314,9338,369,11751,11,264")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--log-dir", default="build/pin_ab")
    ap.add_argument("--timeout", type=int, default=900)
    args = ap.parse_args(argv)
    pins = [p for p in args.pins.split(",") if p.strip()]
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    configs = [("baseline", None)]
    for p in pins:
        pf = Path(args.pin_dir) / f"{args.pin_prefix}{p}.json"
        configs.append((f"pin{p}", pf))
    # resume: reuse a finished log
    summary = []
    base_gen = None
    for name, pin_file in configs:
        log = log_dir / f"{name}.log"
        if log.exists() and log.stat().st_size > 0:
            text = log.read_text(encoding="utf-8", errors="replace")
            res = parse_run(text)
            if res["decode_tok_s"] is not None:
                res["cached"] = True
                summary.append({"config": name, "pin_file": str(pin_file) if pin_file else None,
                                **res})
                continue
        if pin_file is not None and not Path(pin_file).exists():
            print(f"skip {name}: missing pin file {pin_file}")
            continue
        env = dict(os.environ)
        for k in ("ENGINE_EXPERT_PIN_FILE", "ENGINE_EXPERT_PIN_TOP", "ENGINE_EXPERT_TRACE"):
            env.pop(k, None)
        if pin_file is not None:
            n = re.search(r"(\d+)$", pin_file.stem)
            env["ENGINE_EXPERT_PIN_FILE"] = str(Path(pin_file).resolve())
            env["ENGINE_EXPERT_PIN_TOP"] = n.group(1) if n else str(pins[0])
        cmd = [args.engine, "run", args.model, "--ids", args.ids, "--n", str(args.n),
               "--ctx", str(args.ctx), "--no-interactive", "--yes"]
        t0 = time.time()
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, env=env,
                                 timeout=args.timeout, cwd=".")
            text = out.stdout + "\n" + out.stderr
        except subprocess.TimeoutExpired as e:
            text = ((e.stdout or "") if isinstance(e.stdout, str) else "") + "\n[timeout]"
        (log).write_text(text, encoding="utf-8")
        res = parse_run(text)
        res["seconds"] = round(time.time() - t0, 1)
        summary.append({"config": name, "pin_file": str(pin_file) if pin_file else None,
                        **res})
        if name == "baseline":
            base_gen = res["gen"]
        print(f"{name:9s} decode={res['decode_tok_s']} tok/s prefill={res['prefill_ms']} ms "
              f"{res['pin_line'] or ''}")
    # token comparison against the baseline
    for r in summary:
        r["tokens_match_baseline"] = (r["gen"] is not None and base_gen is not None and
                                      r["gen"] == base_gen)
    (log_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    base = next((r for r in summary if r["config"] == "baseline"), None)
    print("\nconfig      decode tok/s   speedup   tokens==baseline  placement")
    for r in summary:
        sp = (r["decode_tok_s"] / base["decode_tok_s"]) if (base and base["decode_tok_s"] and
                                                            r["decode_tok_s"]) else None
        print(f"{r['config']:11s} {('%.2f' % r['decode_tok_s']) if r['decode_tok_s'] else '-':>12s} "
              f"{('%.3fx' % sp) if sp else '-':>9s}  {str(r['tokens_match_baseline']):>16s}  "
              f"{r['pin_line'] or ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
