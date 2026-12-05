#!/usr/bin/env bash
# 30-turn chat session on the 35B with streaming auto: collects prefill latency p50/p95.
set -uo pipefail
cd "$(dirname "$0")/.."
M="${MODEL_DIR:?set MODEL_DIR}/Huihui-Qwen3.6-35B-A3B-Claude-4.7-Opus-abliterated-Q4_K_M.gguf"
PORT="${PORT:-7042}"
LOG="build/pd_serve/logs/serve_30turn.log"
mkdir -p "$(dirname "$LOG")"
rm -f "$LOG"
./build/engine.exe serve --model "$M" --host 127.0.0.1 --port "$PORT" --ctx 8192 \
  --dev-route --layer-graph-auto --win-priority 1 --default-max-tokens 8 >"$LOG" 2>&1 &
PID=$!
READY=0
for _ in $(seq 1 240); do
  if grep -q "listening on http" "$LOG" 2>/dev/null; then READY=1; break; fi
  if ! kill -0 "$PID" 2>/dev/null; then break; fi
  sleep 1
done
[ "$READY" = "1" ] || { echo SERVE_NOT_READY; tail -20 "$LOG"; kill "$PID" 2>/dev/null; exit 1; }
python - "$PORT" <<'PYEOF'
import json, sys, urllib.request
port = sys.argv[1]
history = []
ok = 0
base = "请用一句话回答：第{}个问题和前面的内容连贯吗？"
for i in range(30):
    history.append({"role": "user", "content": base.format(i + 1)})
    body = {"model": "local", "messages": history, "max_tokens": 8,
            "temperature": 0.0, "stream": False}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        doc = json.loads(r.read())
    msg = doc["choices"][0]["message"]["content"]
    history.append({"role": "assistant", "content": msg})
    ok += 1
print(f"30-turn requests ok={ok}")
PYEOF
echo "--- prefill latency from the serve log ---"
grep -oE "prefill [0-9]+" "$LOG" | awk '{print $2}' | sort -n | \
  awk '{a[NR]=$1} END {if (NR==0) {print "no prefill samples"; exit}
       p50=a[int((NR+1)*0.5)]; p95=a[int((NR+1)*0.95)];
       s=0; for(i=1;i<=NR;i++) s+=a[i];
       printf "turns=%d mean=%.0f ms p50=%d ms p95=%d ms max=%d ms\n", NR, s/NR, p50, p95, a[NR]}'
echo "streaming activations: $(grep -c '\[pfstream\] active' "$LOG")"
kill "$PID" 2>/dev/null
wait "$PID" 2>/dev/null
echo SESSION30_DONE
