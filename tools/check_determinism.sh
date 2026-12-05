#!/usr/bin/env bash
# Determinism gate: the same prompt must produce identical greedy tokens across runs.
#
# Why: the decode path used to combine the MoE top-k expert contributions and the split-K
# GEMV partials with float atomicAdd, so the accumulation order depended on GPU block
# scheduling and near-tie arg-maxes could flip between runs (see
# docs/reports/VERIFY-DETERMINISM.md).  `deterministic=auto|on` (the default) replaces both
# reductions with fixed-order kernels; this script guards that property.
#
# Usage:
#   bash tools/check_determinism.sh                       # tiny LLM fixture (fast)
#   MODEL=<35B.gguf> CTX=4096 IDS=1,2,3 N=32 \
#     bash tools/check_determinism.sh                     # real model (GPU window)
set -uo pipefail
cd "$(dirname "$0")/.."
MODEL="${MODEL:-build/fixtures/tiny_gguf_moe/model.gguf}"
CTX="${CTX:-64}"
IDS="${IDS:-1,2,3,4,5,6,7,8}"
N="${N:-8}"
REPS="${REPS:-20}"
ROWS="${ROWS:-3}"
GEN=./build/test_gen.exe
DET=./build/det_probe.exe
fails=0

if [ ! -x "$GEN" ]; then
  echo "determinism: SKIP (missing $GEN; run bash build.sh)"
  exit 0
fi
if [ ! -f "$MODEL" ]; then
  echo "determinism: SKIP (missing model $MODEL)"
  exit 0
fi

# 1) token identity across two separate processes (same prompt / flags)
run_gen() { "$GEN" --model "$MODEL" --ids "$IDS" --n "$N" --ctx "$CTX" 2>/dev/null | sed -n 's/^gen: //p'; }
A=$(run_gen)
B=$(run_gen)
if [ -n "$A" ] && [ "$A" = "$B" ]; then
  echo "determinism: PASS (tokens identical across processes: $A)"
else
  echo "determinism: FAIL (token mismatch across processes)"
  echo "  run A: ${A:-<empty>}"
  echo "  run B: ${B:-<empty>}"
  fails=1
fi

# 2) bit-level batch-forward repeatability (20x in-process, then cross-process hash)
if [ -x "$DET" ]; then
  H1=$("$DET" --model "$MODEL" --ids "$IDS" --ctx "$CTX" --rows "$ROWS" --repeats "$REPS" 2>/dev/null)
  H2=$("$DET" --model "$MODEL" --ids "$IDS" --ctx "$CTX" --rows "$ROWS" --repeats "$REPS" 2>/dev/null)
  if echo "$H1" | grep -q "RESULT deterministic" && echo "$H2" | grep -q "RESULT deterministic" \
     && [ "$(echo "$H1" | grep hash0)" = "$(echo "$H2" | grep hash0)" ]; then
    echo "determinism: PASS (batch-forward logits bit-identical, ${REPS}x in-process + cross-process)"
  else
    echo "determinism: FAIL (batch-forward logits differ)"
    echo "$H1" | tail -3
    fails=1
  fi
else
  echo "determinism: SKIP bit-level probe (missing $DET)"
fi

exit "$fails"
