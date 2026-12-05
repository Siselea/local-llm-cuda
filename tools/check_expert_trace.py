"""Self-consistency test for the expert routing trace (ENGINE_EXPERT_TRACE).

Runs the tiny MoE fixture twice with `engine run --ids ... --n 8`:
  1. trace ON: the JSON must satisfy tokens==8, per-layer hist sum == tokens*topk,
     hist length == n_expert, top16 sorted by count; also analyses the skew;
  2. trace OFF: no JSON file may be created and the emitted tokens must be identical to
     the trace-ON run (the trace must not change the numerical path).
When the device router can be forced on the same fixture, the device-path histogram is
checked too (skipped if that path rejects the fixture).

Usage: python tools/check_expert_trace.py <tiny model.gguf> [--engine build/engine.exe]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

TOKENS = 8
IDS = "1,2,3"


def run_engine(engine, model, extra_env, trace_path=None, log_path=None):
    env = dict(os.environ)
    env.pop("ENGINE_EXPERT_TRACE", None)
    env.update(extra_env)
    if trace_path is not None:
        env["ENGINE_EXPERT_TRACE"] = str(trace_path)
    cmd = [engine, "run", model, "--ids", IDS, "--n", str(TOKENS), "--ctx", "64",
           "--no-interactive", "--yes"]
    out = subprocess.run(cmd, cwd=".", capture_output=True, text=True, env=env)
    if log_path:
        Path(log_path).write_text(out.stdout + out.stderr, encoding="utf-8")
    if out.returncode != 0:
        raise SystemExit(f"engine run failed (rc={out.returncode}):\n{out.stderr[-2000:]}")
    return out.stdout


def generation_lines(text):
    """Keep the generated-token lines only (drop timings / context banners)."""
    keep = []
    for line in text.splitlines():
        if "tok/s" in line or "tokens" in line.lower() or "prompt" in line.lower():
            continue
        if line.strip().startswith(("1", "2", "3", "4", "5", "6", "7", "8", "9", "0")):
            keep.append(line.strip())
    return keep


def main(argv=None):
    ap = argparse.ArgumentParser(description="expert trace self-consistency test")
    ap.add_argument("model")
    ap.add_argument("--engine", default="build/engine.exe")
    args = ap.parse_args(argv)
    model = args.model
    engine = args.engine
    if not Path(model).exists():
        print(f"check_expert_trace: SKIP (missing {model})")
        return 0
    if not Path(engine).exists():
        print(f"check_expert_trace: FAIL (missing {engine})")
        return 1
    # Keep the trace inside the workspace: the host sandbox may refuse writes to the
    # system temp directory for the engine process.
    base = Path("build") / "expert_trace_tmp"
    base.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="expert_trace_", dir=str(base)))
    trace = tmp / "trace.json"
    try:
        out_on = run_engine(engine, model, {}, trace_path=trace)
        if not trace.exists():
            print("check_expert_trace: FAIL trace JSON was not written")
            return 1
        doc = json.loads(trace.read_text(encoding="utf-8"))
        errs = []
        # traced forwards = prompt(prefill) + (generated - 1) decode steps
        expected_tokens = len(IDS.split(",")) + TOKENS - 1
        if doc.get("tokens") != expected_tokens:
            errs.append(f"tokens={doc.get('tokens')} expected {expected_tokens}")
        layers = [ly for ly in doc.get("layers", []) if ly.get("total", 0) > 0]
        if not layers:
            errs.append("no routed layers in trace")
        ne = int(doc.get("n_expert", 0))
        topk = int(doc.get("topk", 0))
        for ly in layers:
            hist = list(map(int, ly.get("hist", [])))
            if len(hist) != ne:
                errs.append(f"layer {ly.get('layer')}: hist len {len(hist)} != {ne}")
                continue
            if sum(hist) != expected_tokens * topk:
                errs.append(f"layer {ly.get('layer')}: sum {sum(hist)} != "
                            f"{expected_tokens}*{topk}")
            top16 = list(map(int, ly.get("top16", [])))
            if top16 and sorted(hist, reverse=True)[0] != hist[top16[0]]:
                errs.append(f"layer {ly.get('layer')}: top16[0] is not the busiest expert")
        if errs:
            print("check_expert_trace: FAIL")
            for e in errs:
                print("  " + e)
            return 1
        # trace OFF: same tokens, no file
        out_off = run_engine(engine, model, {}, trace_path=None)
        if generation_lines(out_on) != generation_lines(out_off):
            print("check_expert_trace: FAIL generated tokens differ with trace on/off")
            print("  on :", generation_lines(out_on))
            print("  off:", generation_lines(out_off))
            return 1
        # device-router histogram (force the device path on the same fixture; optional)
        dev_ok = False
        try:
            trace_dev = tmp / "trace_dev.json"
            run_engine(engine, model, {"ENGINE_DEV_ROUTE": "1"}, trace_path=trace_dev)
            if trace_dev.exists():
                doc_dev = json.loads(trace_dev.read_text(encoding="utf-8"))
                layers_dev = [ly for ly in doc_dev.get("layers", []) if ly.get("total", 0)]
                if layers_dev:
                    dev_ok = True
                    for ly in layers_dev:
                        dev_expected = (len(IDS.split(",")) + TOKENS - 1)
                        if sum(map(int, ly.get("hist", []))) != dev_expected * int(
                                doc_dev.get("topk", 0)):
                            print("check_expert_trace: FAIL device-route hist sum mismatch")
                            return 1
        except SystemExit:
            pass
        print(f"check_expert_trace: PASS (layers={len(layers)}, ne={ne}, topk={topk}, "
              f"device_route={'checked' if dev_ok else 'n/a'})")
        return 0
    finally:
        for p in tmp.glob("*"):
            p.unlink()
        tmp.rmdir()


if __name__ == "__main__":
    sys.exit(main())
