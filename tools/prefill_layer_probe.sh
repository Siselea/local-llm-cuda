#!/usr/bin/env bash
# Gate-1 probe: per-layer prefill timing at M=rows (layer-major relevant numbers).
# Requires ENGINE_DBG_PREFILL_LAYERMS support (src/runner.cpp) and a free GPU (~11 GiB).
# usage: bash tools/prefill_layer_probe.sh <model.gguf> <tag> <prompt-tokens> [gpu-layers] [prefill-rows]
set -uo pipefail
cd "$(dirname "$0")/.."
MODEL="${1:?model}"; TAG="${2:?tag}"; N="${3:-4096}"
GLAYERS="${4:-8}"; ROWS="${5:-$N}"
PY="${PY:-python}"
mkdir -p build/pd_logs
IDS=$("$PY" -c "print(','.join(str(100+i) for i in range($N)))")
LOG="build/pd_logs/layerms_${TAG}.log"
ENGINE_NO_VRAM_EXTEND=1 ENGINE_DBG_PREFILL_LAYERMS=1 ./build/engine.exe run "$MODEL" \
  --ids "$IDS" --n 2 --ctx 8192 --prefill-rows "$ROWS" --gpu-layers "$GLAYERS" \
  --dev-route --layer-graph-auto --win-priority 1 >"$LOG" 2>&1
grep -E "prefill chunk|\[time\]|layerms" "$LOG" | sed -E 's/sync.*//' | head -50
