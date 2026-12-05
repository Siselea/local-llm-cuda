#!/usr/bin/env bash
# PD-split spike baseline: prefill tok/s for the current layer-split placement.
# usage: bash run_prefill_baseline.sh <model.gguf> <tag> [ctx]
set -uo pipefail
cd "$(dirname "$0")/.."
MODEL="${1:?model}"
TAG="${2:?tag}"
CTX="${3:-8192}"
PY="${PY:-python}"
OUT="build/pd_logs"
mkdir -p "$OUT"
for N in 512 1024 2048 4096; do
  IDS=$("$PY" -c "print(','.join(str(100+i) for i in range($N)))")
  LOG="$OUT/${TAG}_${N}.log"
  T0=$(date +%s%N)
  ./build/engine.exe run "$MODEL" --ids "$IDS" --n 2 --ctx "$CTX" \
    --dev-route --layer-graph-auto >"$LOG" 2>&1
  RC=$?
  T1=$(date +%s%N)
  WALL_MS=$(( (T1 - T0) / 1000000 ))
  PRE=$(grep -oE "prefill [0-9.]+ ms" "$LOG" | tail -1)
  PLA=$(grep -oE "gpu_moe_layers=[-0-9]+/[0-9]+ \([a-z ]+\)" "$LOG" | head -1)
  GPUEXP=$(grep -oE "gpu_experts=[0-9]+" "$LOG" | head -1)
  MEM=$(grep -oE "\[vram\] post-load[^|]*" "$LOG" | head -1)
  echo "RESULT $TAG N=$N rc=$RC wall=${WALL_MS}ms $PRE | $PLA $GPUEXP | $MEM"
done
echo "BASELINE DONE $TAG"
