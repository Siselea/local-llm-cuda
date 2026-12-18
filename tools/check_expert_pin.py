"""Self-consistency test for the hot-expert pin (tiny MoE fixture, CPU/GPU tiny).

 1. run ENGINE_EXPERT_TRACE to get a routing trace, build a pin file with
    tools/expert_pin.py;
 2. run the same generation twice (pin off / pin on): the greedy tokens must be
    identical (the load-time reorder + router id remap are semantically equivalent);
 3. the pinned run must print the `[placement] expert_pin: N/layer ... coverage=..%` line
    and the pin file coverage must match what expert_pin.py computed.
Wired into tools/verify.sh after the expert-trace check.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

TOKENS = 8
IDS = "1,2,3"
PIN_TOP = 2


def run(engine, model, env_extra, trace_path=None):
    env = dict(os.environ)
    for k in ("ENGINE_EXPERT_PIN_FILE", "ENGINE_EXPERT_PIN_TOP", "ENGINE_EXPERT_TRACE"):
        env.pop(k, None)
    env.update(env_extra)
    if trace_path is not None:
        env["ENGINE_EXPERT_TRACE"] = str(trace_path)
    cmd = [engine, "run", model, "--ids", IDS, "--n", str(TOKENS), "--ctx", "64",
           "--no-interactive", "--yes"]
    return subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=".")


def gen_line(text):
    for line in text.splitlines():
        if line.strip().startswith("gen"):
            return line.strip()
    return ""


def main(argv=None):
    ap = argparse.ArgumentParser(description="hot-expert pin self-consistency test")
    ap.add_argument("model", nargs="?", default="build/fixtures/tiny_gguf_moe/model.gguf")
    ap.add_argument("--engine", default="build/engine.exe")
    ap.add_argument("--top", type=int, default=PIN_TOP)
    args = ap.parse_args(argv)
    if not Path(args.model).exists():
        print(f"check_expert_pin: SKIP (missing {args.model})")
        return 0
    if not Path(args.engine).exists():
        print("check_expert_pin: FAIL (missing engine)")
        return 1
    base = Path("build") / "expert_pin_tmp"
    base.mkdir(parents=True, exist_ok=True)
    trace = base / "tiny_trace.json"
    pin = base / "tiny_pin.json"
    if trace.exists():
        trace.unlink()
    if pin.exists():
        pin.unlink()

    r = run(args.engine, args.model, {}, trace_path=trace)
    if r.returncode != 0 or not trace.exists():
        print("check_expert_pin: FAIL could not produce a routing trace")
        print(r.stderr[-1200:])
        return 1
    r = subprocess.run([sys.executable, "tools/expert_pin.py", str(trace), "--top",
                        str(args.top), "--out", str(pin)], capture_output=True, text=True,
                       cwd=".")
    if r.returncode != 0 or not pin.exists():
        print("check_expert_pin: FAIL expert_pin.py failed")
        print(r.stdout + r.stderr)
        return 1
    pin_doc = json.loads(pin.read_text(encoding="utf-8"))
    # Lead's semantics unit test: a *real* (frequency) permutation and the identity
    # permutation must emit identical tokens; both must equal the baseline.
    ident = base / "identity_pin.json"
    ne = int(pin_doc.get("n_expert", 0))
    ident.write_text(json.dumps({
        "n_layer": pin_doc.get("n_layer", 0), "n_expert": ne,
        "top_n": args.top, "tokens": pin_doc.get("tokens", 0),
        "coverage_top_n_pooled": 100.0 * args.top / max(1, ne),
        "layers": [{"layer": l["layer"], "ids": list(range(ne)), "coverage": 0.0}
                   for l in pin_doc.get("layers", [])],
    }), encoding="utf-8")

    ident_run = run(args.engine, args.model,
                    {"ENGINE_EXPERT_PIN_FILE": str(ident.resolve()),
                     "ENGINE_EXPERT_PIN_TOP": str(args.top)})
    base_run = run(args.engine, args.model, {})
    pinned_run = run(args.engine, args.model,
                     {"ENGINE_EXPERT_PIN_FILE": str(pin.resolve()),
                      "ENGINE_EXPERT_PIN_TOP": str(args.top)})
    if base_run.returncode != 0 or pinned_run.returncode != 0:
        print("check_expert_pin: FAIL engine run failed")
        print(base_run.stderr[-800:])
        print(pinned_run.stderr[-800:])
        return 1
    if gen_line(base_run.stdout) != gen_line(ident_run.stdout):
        print("check_expert_pin: FAIL identity-permutation pin differs from baseline")
        print("  base  :", gen_line(base_run.stdout))
        print("  ident :", gen_line(ident_run.stdout))
        return 1
    if gen_line(base_run.stdout) != gen_line(pinned_run.stdout):
        print("check_expert_pin: FAIL pinned tokens differ from baseline")
        print("  base  :", gen_line(base_run.stdout))
        print("  pinned:", gen_line(pinned_run.stdout))
        return 1
    if "[placement] expert_pin:" not in pinned_run.stderr + pinned_run.stdout:
        print("check_expert_pin: FAIL no [placement] expert_pin line")
        return 1
    cov = pin_doc.get("coverage_top_n_pooled")
    print(f"check_expert_pin: PASS (top={args.top}, coverage={cov}%, tokens identical, "
          f"placement line present)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
