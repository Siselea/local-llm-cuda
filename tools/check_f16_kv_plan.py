"""f16 KV planner accounting check (metadata only, no weights loaded).

Verifies on a real GGUF that `engine plan --kv-type f16` reports exactly half the f32
KV bytes per token and a ctx limit that grows by >=1.5x (for 9B it is exactly 2x).
"""
import re
import subprocess
import sys

model = sys.argv[1]


def plan(kv_type):
    out = subprocess.run(
        ["./build/engine.exe", "plan", model, "--kv-type", kv_type, "--vram-gib", "12"],
        capture_output=True, text=True)
    text = out.stderr + out.stdout
    m = re.search(r"\[suggested\]\s+ctx (\d+) \((\w+), (\d+) B/token", text)
    if not m:
        raise SystemExit(f"cannot parse plan output for kv_type={kv_type}")
    return int(m.group(3)), int(m.group(1))


def main():
    kv32, ctx32 = plan("f32")
    kv16, ctx16 = plan("f16")
    if kv16 * 2 != kv32:
        raise SystemExit(
            f"f16 KV accounting is not half of f32: f32={kv32} f16={kv16} B/token")
    if ctx16 < int(ctx32 * 1.5):
        raise SystemExit(f"f16 ctx limit did not grow enough: f32={ctx32} f16={ctx16}")
    print(f"  PASS f16 KV: {kv32} -> {kv16} B/token (exact half), "
          f"suggested ctx {ctx32} -> {ctx16}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
