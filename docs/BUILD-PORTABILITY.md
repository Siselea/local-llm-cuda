# Build portability (CPU baseline)

## Why this document exists

v0.1.12 and v0.1.13 release zips shipped `engine.exe` / `launcher.exe` that crashed with
`STATUS_ILLEGAL_INSTRUCTION` (`0xC000001D` / `-1073741795`) on the user's Comet Lake
i5-10400F.  Root cause: `build.sh` invoked the portable compiler as
`python -m ziglang c++` **without `-mcpu`**, and zig defaults to `-mcpu=native`.
The GitHub `windows-latest` runner exposes AVX-512, so the compiler auto-vectorised hot
CPU kernels with EVEX/AVX-512 instructions.  The same source built locally on a
non-AVX-512 machine ran fine, which is why the failure only appeared on user machines.

Fix: pin one explicit CPU baseline for every target, locally and in CI:

```bash
# build.sh
CPU_BASELINE=(-mcpu=x86_64_v3)
"${CXX[@]}" "${CPU_BASELINE[@]}" ...    # every target (engine.exe, launcher.exe, tests)
```

## Required CPU baseline: x86-64-v3 (Haswell, 2013+)

`x86_64_v3` = AVX, AVX2, FMA, F16C, BMI1, BMI2, LZCNT, MOVBE, SSE4.2, POPCNT.

The engine relies on this level: the CPU MoE matvec kernels use **AVX2/FMA**, and the
F16C block-header GEMV path uses **F16C**.  Machines older than Haswell (2013) are not
supported; anything above v3 (AVX-512, Skylake-X/Ice Lake+) must not be *required*.

## Guards (two independent checks)

1. `build.sh` must contain `-mcpu=` (grep in the gates below).  This catches a change that
   silently drops the flag even before any binary is produced.
2. `tools/check_cpu_baseline.py <pe files>` — parses the PE headers, linearly disassembles
   every executable section with capstone and **fails if any instruction belongs to the
   AVX-512 family** (AVX512 / VLX / BWI / DQI / CDI / PFI / ERI).  It also reports the
   baseline ISA seen (avx2/fma/f16c counts) and falls back to a strict raw EVEX-prefix
   density heuristic (exit code 2 = indeterminate) when capstone is not installed.

Wired into:

- `tools/check_clean_build.sh` — after the pristine-worktree build, before the suites
  (`[gate] 1b/6 CPU baseline`); `--quick` mode still performs it.
- `.github/workflows/build.yml` — every PR/push build is checked (capstone is installed in
  the workflow).
- `.github/workflows/release.yml` — check runs after the build and **before packaging**, so
  a release zip can never contain an AVX-512-tainted exe again.

## Reproduce the CI build locally

```bash
python -m pip install "ziglang>=0.13" "capstone>=5"
bash build.sh
python tools/check_cpu_baseline.py build/engine.exe build/launcher.exe
```

Expected output ends with:

```
[cpu] build/engine.exe
[cpu]   PASS: no AVX-512 family instructions
[cpu] build/launcher.exe
[cpu]   PASS: no AVX-512 family instructions
```

A known-bad binary (e.g. the v0.1.12/v0.1.13 release `engine.exe`) prints the offending
instructions instead, e.g.:

```
[cpu]   FAIL: 4315 AVX-512 family instruction(s) found
[cpu]     +0xacb3 [AVX512+AVX512VL] vpcmpeqq k0, xmm0, xmmword ptr [rbp + 0x98]
```

Use `--explain` for the method/baseline description.

## Changing the baseline

If the engine ever legitimately requires a higher level (e.g. AVX-512 for a new kernel),
change `CPU_BASELINE` in `build.sh`, update this document and the threshold constants in
`tools/check_cpu_baseline.py`, and announce the new CPU requirement to users.  Do not ship
binaries built with `-mcpu=native` under any circumstances.
