#!/usr/bin/env bash
# Step-3 serve e2e: 35B streaming auto -- long prompt uses streaming, short prompt uses
# the existing path, both requests succeed.
set -uo pipefail
cd "$(dirname "$0")/.."
M="${MODEL_DIR:?set MODEL_DIR}/Huihui-Qwen3.6-35B-A3B-Claude-4.7-Opus-abliterated-Q4_K_M.gguf"
PORT="${PORT:-7041}"
LOG="build/pd_serve/logs/serve_e2e.log"
mkdir -p "$(dirname "$LOG")"
rm -f "$LOG"
./build/engine.exe serve --model "$M" --host 127.0.0.1 --port "$PORT" --ctx 8192 \
  --dev-route --layer-graph-auto --win-priority 1 >"$LOG" 2>&1 &
PID=$!
READY=0
for _ in $(seq 1 240); do
  if grep -q "listening on http" "$LOG" 2>/dev/null; then READY=1; break; fi
  if ! kill -0 "$PID" 2>/dev/null; then break; fi
  sleep 1
done
if [ "$READY" != "1" ]; then echo "SERVE_NOT_READY"; tail -20 "$LOG"; kill "$PID" 2>/dev/null; exit 1; fi
echo "banner: $(grep -E '\[serve\] prefill_stream' "$LOG" | head -1)"
echo "placement: $(grep -E '\[placement\] prefill_stream' "$LOG" | head -1)"
CTX_BEFORE=$(grep -c "\[pfstream\] active" "$LOG" || true)
python - "$PORT" <<'PYEOF'
import json, sys, urllib.request
port = sys.argv[1]
def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())
long_prompt = "The quick brown fox jumps over the lazy dog. " * 260
r = post("/v1/completions", {"model": "local", "prompt": long_prompt, "max_tokens": 8,
                             "temperature": 0})
print("LONG ok len=", len(r["choices"][0]["text"]), "tokens_prompt=", r.get("usage", {}).get("prompt_tokens"))
r2 = post("/v1/completions", {"model": "local", "prompt": "Hello", "max_tokens": 8,
                              "temperature": 0})
print("SHORT ok len=", len(r2["choices"][0]["text"]))
PYEOF
CTX_AFTER=$(grep -c "\[pfstream\] active" "$LOG" || true)
echo "pfstream activations before=$CTX_BEFORE after=$CTX_AFTER"
echo "--- serve log highlights ---"
grep -E "prefill_stream|\[pfstream\] (active|WARN)|prefill-trace|model ready|prefill [0-9.]+ tok/s" "$LOG" | head -10
kill "$PID" 2>/dev/null
wait "$PID" 2>/dev/null
echo SERVE_E2E_DONE
