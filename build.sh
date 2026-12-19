#!/usr/bin/env bash
# Build the engine with the pip-shipped Zig toolchain (no admin, no MSVC/CUDA toolkit).
set -euo pipefail
cd "$(dirname "$0")"

# Python with the pip-installed `ziglang` package (see README "依赖").
#   PY=/path/to/python bash build.sh
PY="${PY:-${PYTHON:-python}}"
CXX=("$PY" -m ziglang c++)
# Portable CPU baseline: zig defaults to -mcpu=native, so a binary built on a
# newer CI runner (AVX-512) dies with STATUS_ILLEGAL_INSTRUCTION (0xC000001D) on
# consumer CPUs such as the Comet Lake i5-10400F.  Pin one explicit level for
# every build (local and CI) so the shipped exe runs on Haswell (2013) and later;
# x86_64_v3 keeps the AVX2/FMA/F16C paths this engine relies on.
CPU_BASELINE=(-mcpu=x86_64_v3)

mkdir -p build
SRC="src/gguf.cpp src/st.cpp src/json_parse.cpp src/ir.cpp src/planner.cpp src/cuda.cpp src/cuda_precheck.cpp src/cublas.cpp src/moe_offload.cpp src/runner.cpp src/cpu_matvec.cpp src/qwen35.cpp src/config.cpp src/kernel_select.cpp src/tokenizer.cpp src/mtp.cpp src/sampler.cpp src/http_server.cpp src/model_scan.cpp src/serve.cpp src/webui_select.cpp src/ges.cpp src/ges_energy.cpp src/quant_iq.cpp src/qwen4exp.cpp"

build() {
  "${CXX[@]}" "${CPU_BASELINE[@]}" -std=c++17 -O2 -Wall -Iinclude $SRC "$1" -o "build/$2" -lversion
  echo "built build/$2"
}

# launcher.exe: standalone SUBSYSTEM:WINDOWS GUI (no console window).  It only
# talks to engine.exe through `models --tsv` + the HTTP API, so it does not need
# the engine sources / CUDA paths at all.
build_gui() {
  "${CXX[@]}" "${CPU_BASELINE[@]}" -std=c++17 -O2 -Wall -Iinclude -Wl,--subsystem,windows "$1" -o "build/$2" \
    -lwinhttp -ldwmapi -luxtheme -lgdi32 -luser32 -lshell32
  echo "built build/$2"
}

# Optional single-target build:  bash build.sh test_ges_prototype.exe
# compiles tests/test_ges_prototype.cpp into build/test_ges_prototype.exe only.
if [[ $# -gt 0 ]]; then
  T="$1"
  T="${T%.exe}"
  build "tests/${T}.cpp" "${T}.exe"
  exit 0
fi

build src/main.cpp        engine.exe
build_gui src/launcher.cpp launcher.exe
build tests/test_cuda.cpp  test_cuda.exe
build tests/test_gemm.cpp  test_gemm.exe
build tests/test_layer.cpp test_layer.exe
build tests/test_quant.cpp test_quant.exe
build tests/test_gemv.cpp  test_gemv.exe
build tests/test_kv.cpp    test_kv.exe
build tests/test_kv_f16.cpp test_kv_f16.exe
build tests/test_model.cpp test_model.exe
build tests/test_gguf.cpp  test_gguf.exe
build tests/test_decode.cpp test_decode.exe
build tests/test_gen.cpp test_gen.exe
build tests/test_json_utf8.cpp test_json_utf8.exe
build tests/test_json_depth.cpp test_json_depth.exe
build tests/test_rope_freqs.cpp test_rope_freqs.exe
build tests/test_json_strict.cpp test_json_strict.exe
build tests/test_config_strict.cpp test_config_strict.exe
build tests/test_mla_kv.cpp test_mla_kv.exe
build tests/test_cpu_quant.cpp test_cpu_quant.exe
build tests/test_cpu_moe.cpp test_cpu_moe.exe
build tests/test_q35_conv.cpp test_q35_conv.exe
build tests/test_kernel_bounds.cpp test_kernel_bounds.exe
build tests/test_prefill_attn_gqa.cpp test_prefill_attn_gqa.exe
build tests/test_prefill_attn_gqa_quant.cpp test_prefill_attn_gqa_quant.exe
build tests/test_prefill_attn_gqa_f16.cpp test_prefill_attn_gqa_f16.exe
build tests/test_moe_grouped.cpp test_moe_grouped.exe
build tests/bench_moe_grouped.cpp bench_moe_grouped.exe
build tests/test_kv_quant_heads.cpp test_kv_quant_heads.exe
build tests/test_q35_geometry.cpp test_q35_geometry.exe
build tests/test_mla_cache_cmp.cpp test_mla_cmp.exe
build tests/test_matrix.cpp test_matrix.exe
build tests/test_tokenizer.cpp test_tokenizer.exe
build tools/det_probe.cpp det_probe.exe
build tests/test_text_util.cpp test_text_util.exe
build tests/test_prop_event.cpp test_prop_event.exe
build tests/test_tokenizer_budget.cpp test_tokenizer_budget.exe
build tests/test_sampler.cpp test_sampler.exe
build tests/test_serve_guard.cpp test_serve_guard.exe
build tests/test_serve_auth.cpp test_serve_auth.exe
build tests/test_fp16.cpp     test_fp16.exe
build tests/test_loader_bounds.cpp test_loader_bounds.exe
build tests/test_gguf_moe_offload.cpp test_gguf_moe_offload.exe
build tests/test_moe_offload.cpp test_moe_offload.exe
build tests/test_prop_moe_router.cpp test_prop_moe_router.exe
build tests/test_prop_prefill_stream.cpp test_prop_prefill_stream.exe
build tests/test_norm_resolve.cpp test_norm_resolve.exe
build tests/test_ges_prototype.cpp test_ges_prototype.exe
build tests/test_ges_rotation.cpp test_ges_rotation.exe
build tests/test_webui_select.cpp test_webui_select.exe
build tests/test_cuda_precheck.cpp test_cuda_precheck.exe
build tests/test_ges_core.cpp test_ges_core.exe
build tests/test_ges_energy.cpp test_ges_energy.exe
build tests/test_ges_kernel.cpp test_ges_kernel.exe
build tests/test_quant_iq.cpp test_quant_iq.exe
build tests/test_moe_fused_iq4.cpp test_moe_fused_iq4.exe
