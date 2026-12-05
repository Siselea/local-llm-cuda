"""CPU/GPU overlap probe: run one 35B decode and parse the built-in ENGINE_PROF_ACC
breakdown into a CPU-vs-GPU time decomposition + an overlap-ceiling estimate.

No code changes are needed in the engine: `ENGINE_PROF_ACC=1` prints, per decode token,
   wall / pre / pipeline / sum(run_layer) / head / head copy
   CPU layers: count, ms/layer, and inside them pre(router+D2H+shared enqueue),
               route(host), tail(upload+add3), gemv, sync, launch, rest
   GPU layers: count, ms/layer, sync, launch, other
   launches/syncs per token (CPU / GPU)
`ENGINE_PROF_ACC_SKIP` drops warm-up tokens (graph capture / page-in).

Usage:
    python tools/overlap_probe.py --model <35B.gguf> --n 32 --ctx 4096
    python tools/overlap_probe.py --model <35B.gguf> --n 32 --log build/overlap/probe.log
The parsed numbers are written to build/overlap/summary.json.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ACC_RE = re.compile(r"\[acc\]\s+(.*)")


def gpu_snapshot():
    """Record the GPU environment so a measurement under a dirty desktop is caught."""
    out = {"compute_apps": "", "memory": "", "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        out["compute_apps"] = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20).stdout.strip()
        out["memory"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:   # nvidia-smi missing is not fatal for the parse part
        out["error"] = str(e)
    return out


def run_engine(engine, model, ids, n, ctx, log_path, timeout, extra_env):
    env = dict(os.environ)
    env.update(extra_env)
    cmd = [engine, "run", model, "--ids", ids, "--n", str(n), "--ctx", str(ctx),
           "--no-interactive", "--yes"]
    t0 = time.time()
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout,
                             cwd=".")
        text = out.stdout + "\n" + out.stderr
    except subprocess.TimeoutExpired as e:
        text = (e.stdout if isinstance(e.stdout, str) else "") + "\n[timeout]"
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    Path(log_path).write_text(text, encoding="utf-8")
    return text, round(time.time() - t0, 1)


def num(pat, text, default=None, cast=float):
    m = re.search(pat, text)
    return cast(m.group(1)) if m else default


def parse(text):
    d = {"raw_acc_lines": []}
    for line in text.splitlines():
        if "[acc]" in line:
            d["raw_acc_lines"].append(line.strip())
    # wall / pre / pipeline / head / head copy
    d["wall_ms"] = num(r"wall\s+([\d.]+) ms", text)
    d["pre_ms"] = num(r"pre \(embed/upload/setpos\)\s+([\d.]+) ms", text)
    d["pipeline_ms"] = num(r"pipeline\s+([\d.]+) ms", text)
    d["sum_layers_ms"] = num(r"sum\(run_layer\)\s+([\d.]+)", text)
    d["head_gpu_ms"] = num(r"head in pipeline \(final norm \+ lm_head \+ topk\)\s+([\d.]+)",
                           text)
    d["head_copy_ms"] = num(r"head copy \(topk/logits D2H \+ sync\)\s+([\d.]+) ms", text)
    m = re.search(r"layers: (\d+) total \| CPU ([\d.]+) layers x ([\d.]+) ms = ([\d.]+) \| "
                  r"GPU ([\d.]+) x ([\d.]+) = ([\d.]+)", text)
    if m:
        d["layers"] = int(m.group(1))
        d["cpu_layers"] = float(m.group(2))
        d["cpu_ms_per_layer"] = float(m.group(3))
        d["cpu_total_ms"] = float(m.group(4))
        d["gpu_layers"] = float(m.group(5))
        d["gpu_ms_per_layer"] = float(m.group(6))
        d["gpu_total_ms"] = float(m.group(7))
    m = re.search(r"CPU sub: pre\(router\+D2H\+shared enqueue\) ([\d.]+)\s+route\(host\) "
                  r"([\d.]+)\s+tail\(upload\+add3\+host part\) ([\d.]+)\s+gemv ([\d.]+)\s+"
                  r"sync ([\d.]+)\s+launch ([\d.]+)\s+rest ([\d.]+) ms/layer", text)
    if m:
        d["cpu_pre_ms_per_layer"] = float(m.group(1))
        d["cpu_route_ms_per_layer"] = float(m.group(2))
        d["cpu_tail_ms_per_layer"] = float(m.group(3))
        d["cpu_gemv_ms_per_layer"] = float(m.group(4))
        d["cpu_sync_ms_per_layer"] = float(m.group(5))
        d["cpu_launch_ms_per_layer"] = float(m.group(6))
        d["cpu_rest_ms_per_layer"] = float(m.group(7))
    m = re.search(r"GPU layer parts: sync ([\d.]+) ms/layer\s+launch ([\d.]+) ms/layer\s+"
                  r"other ([\d.]+) ms/layer", text)
    if m:
        d["gpu_sync_ms_per_layer"] = float(m.group(1))
        d["gpu_launch_ms_per_layer"] = float(m.group(2))
        d["gpu_other_ms_per_layer"] = float(m.group(3))
    m = re.search(r"per token: launches (\d+) \(CPU (\d+) / GPU (\d+)\)\s+syncs (\d+) "
                  r"\(CPU (\d+) / GPU (\d+)\)", text)
    if m:
        d["launches_per_token"] = int(m.group(1))
        d["cpu_launches_per_token"] = int(m.group(2))
        d["gpu_launches_per_token"] = int(m.group(3))
        d["syncs_per_token"] = int(m.group(4))
        d["cpu_syncs_per_token"] = int(m.group(5))
        d["gpu_syncs_per_token"] = int(m.group(6))
    d["decode_tok_s"] = num(r"decode ([\d.]+) ms/token \(([\d.]+) tok/s\)", text, cast=float) or None
    m = re.search(r"decode [\d.]+ ms/token \(([\d.]+) tok/s\)", text)
    if m:
        d["decode_tok_s"] = float(m.group(1))
    m = re.search(r"decode ([\d.]+) ms/token", text)
    if m:
        d["decode_ms_per_token"] = float(m.group(1))
    # overlap ceiling: CPU-layer work vs GPU-layer work + head
    if d.get("cpu_total_ms") is not None and d.get("gpu_total_ms") is not None:
        cpu_work = d["cpu_total_ms"]
        gpu_work = d["gpu_total_ms"] + (d.get("head_gpu_ms") or 0.0)
        d["overlap_ceiling_ms"] = max(cpu_work, gpu_work)
        if d.get("wall_ms"):
            d["overlap_ceiling_gain_ms"] = d["wall_ms"] - max(cpu_work, gpu_work)
            d["overlap_ceiling_gain_pct"] = (100.0 * d["overlap_ceiling_gain_ms"] /
                                             d["wall_ms"])
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(description="CPU/GPU overlap probe (35B decode)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--engine", default="build/engine.exe")
    ap.add_argument("--ids", default="760,6511,314,9338,369,11751,11,264")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--skip", type=int, default=8, help="warm-up tokens skipped")
    ap.add_argument("--timeout", type=int, default=1200)
    ap.add_argument("--log", default="build/overlap/probe.log")
    ap.add_argument("--json", default="build/overlap/summary.json")
    args = ap.parse_args(argv)
    snap = gpu_snapshot()
    print(f"GPU before run: memory={snap.get('memory')} apps={snap.get('compute_apps') or '(none)'}")
    text, secs = run_engine(args.engine, args.model, args.ids, args.n, args.ctx, args.log,
                            args.timeout, {"ENGINE_PROF_ACC": "1",
                                           "ENGINE_PROF_ACC_SKIP": str(args.skip)})
    d = parse(text)
    d["run_seconds"] = secs
    d["gpu_snapshot"] = snap
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(d, indent=2), encoding="utf-8")
    print(f"log: {args.log}   summary: {args.json}   run {secs}s")
    print(f"decode: {d.get('decode_tok_s')} tok/s ({d.get('decode_ms_per_token')} ms/token)")
    print(f"wall {d.get('wall_ms')} ms/token | pre {d.get('pre_ms')} | pipeline "
          f"{d.get('pipeline_ms')} | head_gpu {d.get('head_gpu_ms')} | head_copy "
          f"{d.get('head_copy_ms')}")
    print(f"layers: CPU {d.get('cpu_layers')} x {d.get('cpu_ms_per_layer')} = "
          f"{d.get('cpu_total_ms')} ms | GPU {d.get('gpu_layers')} x "
          f"{d.get('gpu_ms_per_layer')} = {d.get('gpu_total_ms')} ms")
    print(f"CPU sub ms/layer: pre {d.get('cpu_pre_ms_per_layer')} route "
          f"{d.get('cpu_route_ms_per_layer')} tail {d.get('cpu_tail_ms_per_layer')} "
          f"gemv {d.get('cpu_gemv_ms_per_layer')} sync {d.get('cpu_sync_ms_per_layer')} "
          f"launch {d.get('cpu_launch_ms_per_layer')} rest {d.get('cpu_rest_ms_per_layer')}")
    print(f"GPU per layer: sync {d.get('gpu_sync_ms_per_layer')} launch "
          f"{d.get('gpu_launch_ms_per_layer')} other {d.get('gpu_other_ms_per_layer')}")
    print(f"per token: launches {d.get('launches_per_token')} "
          f"(CPU {d.get('cpu_launches_per_token')} / GPU {d.get('gpu_launches_per_token')}) "
          f"syncs {d.get('syncs_per_token')} (CPU {d.get('cpu_syncs_per_token')} / GPU "
          f"{d.get('gpu_syncs_per_token')})")
    if d.get("overlap_ceiling_gain_pct") is not None:
        print(f"overlap ceiling: max(CPU {d['cpu_total_ms']:.2f}, GPU "
              f"{d['gpu_total_ms'] + (d.get('head_gpu_ms') or 0):.2f}) = "
              f"{d['overlap_ceiling_ms']:.2f} ms vs wall {d['wall_ms']:.2f} => gain "
              f"{d['overlap_ceiling_gain_ms']:.2f} ms ({d['overlap_ceiling_gain_pct']:.1f}%)")
        print("NOTE: this is an upper bound before sync/launch floors and determinism "
              "constraints.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
