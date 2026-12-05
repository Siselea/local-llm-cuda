#!/usr/bin/env bash
# Step-0 A/B: GPU experts per layer sweep on the 35B (ctx 1024, 512-token prompt).
# For each ENGINE_GPU_EXPERTS value: load success, prefill 512 tok (ms / tok/s), decode
# tok/s (6 tokens), peak VRAM (sampled from nvidia-smi during the run).
set -uo pipefail
cd "$(dirname "$0")/.."
MODEL="${MODEL:-${MODEL_DIR:?set MODEL_DIR}/Huihui-Qwen3.6-35B-A3B-Claude-4.7-Opus-abliterated-Q4_K_M.gguf}"
CTX="${CTX:-1024}"
N="${N:-512}"
NGEN="${NGEN:-6}"
OUT="build/pd_logs"
mkdir -p "$OUT"
PY="${PY:-python}"
IDS=$("$PY" -c "print(','.join(str(100+i) for i in range($N)))")
echo "model=$MODEL ctx=$CTX prompt=$N gen=$NGEN"
for E in 16 32 48 64 96; do
  LOG="$OUT/gexp_${E}.log"
  VRAM="$OUT/gexp_${E}.vram"
  : >"$VRAM"
  # sample VRAM used every 0.3s while the run is alive
  ( while true; do
      nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >>"$VRAM" 2>/dev/null
      sleep 0.3
    done ) &
  SAMP=$!
  T0=$(date +%s%N)
  ENGINE_GPU_EXPERTS="$E" ./build/engine.exe run "$MODEL" --ids "$IDS" --n "$NGEN" \
    --ctx "$CTX" --gpu-layers -1 --dev-route --layer-graph-auto >"$LOG" 2>&1
  RC=$?
  T1=$(date +%s%N)
  kill "$SAMP" 2>/dev/null
  wait "$SAMP" 2>/dev/null
  WALL_MS=$(( (T1 - T0) / 1000000 ))
  PRE=$(grep -oE "prefill [0-9.]+ ms" "$LOG" | tail -1)
  DEC=$(grep -oE "decode [0-9.]+ ms/token \([0-9]+ tok/s\)" "$LOG" | tail -1)
  PLA=$(grep -oE "gpu_moe_layers=[-0-9]+/[0-9]+ \([a-z ]+\)" "$LOG" | head -1)
  GE=$(grep -oE "gpu_experts=[0-9]+" "$LOG" | head -1)
  POST=$(grep -oE "\[vram\] post-load used=[0-9]+ MiB free=[0-9]+ MiB" "$LOG" | head -1)
  PEAK=$(awk 'BEGIN{m=0} {if($1>m)m=$1} END{print m}' "$VRAM" 2>/dev/null)
  ERR=$(grep -iE "error|fail|cannot|out of memory|unsupported" "$LOG" | head -1)
  echo "GEXP E=$E rc=$RC wall=${WALL_MS}ms | $PRE | $DEC | $PLA $GE | $POST | peak_vram=${PEAK}MiB | ${ERR:-OK}"
done
echo GEXP_DONE
