#!/usr/bin/env bash
# v0.1.12 validation: four-size sweep (streaming auto + grouped on/off + best staging)
# and decode A/B (streaming placement vs production 13-layer placement).
set -uo pipefail
cd "$(dirname "$0")/.."
M="${MODEL_DIR:-D:/p0/models}/Huihui-Qwen3.6-35B-A3B-Claude-4.7-Opus-abliterated-Q4_K_M.gguf"
F="--ctx 8192 --dev-route --layer-graph-auto --win-priority 1"
mkdir -p build/pd_logs
wait_gpu() {
  for _ in $(seq 1 60); do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader | tr -d ' \r')
    [ "$free" -ge 11000 ] && return 0
    sleep 2
  done
  return 0
}
for N in 512 1024 2048 4096; do
  IDS=$(D:/p0/py312/python.exe -c "print(','.join(str(100+i) for i in range($N)))")
  NP=6; [ "$N" = "4096" ] && NP=2
  wait_gpu; sleep 20
  ENGINE_MOE_GROUPED=1 ./build/engine.exe run "$M" --ids "$IDS" --n $NP $F \
    > build/pd_logs/v13_${N}_stream_grouped.log 2>&1
  wait_gpu; sleep 20
  ./build/engine.exe run "$M" --ids "$IDS" --n $NP $F --prefill-stream-gpu off \
    > build/pd_logs/v13_${N}_off.log 2>&1
done
# decode A/B: production placement (13 layers, streaming off) vs streaming placement (auto)
IDS16=$(D:/p0/py312/python.exe -c "print(','.join(str(100+i) for i in range(64)))")
DF="--ctx 8192 --dev-route --layer-graph-auto --win-priority 1 --win-affinity 2 --cpu-int8 1 --prefill-rows 512"
wait_gpu; sleep 20
./build/engine.exe run "$M" --ids "$IDS16" --n 17 $DF --prefill-stream-gpu off --gpu-layers 13 \
  > build/pd_logs/v13_dec13.log 2>&1
wait_gpu; sleep 20
./build/engine.exe run "$M" --ids "$IDS16" --n 17 $DF \
  > build/pd_logs/v13_decauto.log 2>&1
echo SWEEP_DONE
