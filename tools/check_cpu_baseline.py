"""CPU baseline checker: reject PE binaries that require instructions above x86-64-v3.

Why: build.sh must pin the compiler target (`-mcpu=x86_64_v3`).  zig defaults to
`-mcpu=native`, so a binary built on a CI runner with AVX-512 silently emits EVEX
instructions and dies with STATUS_ILLEGAL_INSTRUCTION (0xC000001D) on consumer CPUs
(e.g. Comet Lake i5-10400F).  This script decodes every executable section and fails
if any instruction belongs to the AVX-512 family.

Usage:
    python tools/check_cpu_baseline.py build/engine.exe [build/launcher.exe ...]
    python tools/check_cpu_baseline.py build/engine.exe --explain

Exit codes:
    0 = PASS (no AVX-512 family instructions)
    1 = FAIL (AVX-512 family instruction found, or malformed PE)
    2 = INDETERMINATE (no disassembler available; install capstone)

Method (see --explain):
  - parse the PE headers, walk the sections flagged executable (or named .text)
  - disassemble each section linearly with capstone (Intel syntax, 64-bit)
  - FAIL on instructions carrying an AVX-512 family group:
    AVX512, VLX (=AVX512VL), BWI, DQI, CDI, PFI, ERI
    (x86-64-v3 = AVX2/FMA/F16C/BMI1/BMI2/LZCNT/MOVBE + SSE4.2/POPCNT, i.e. Haswell
     2013 and later; anything AVX-512 needs Skylake-X / Ice Lake)
  - also run a raw EVEX-prefix scan as secondary evidence (reported in --explain
    output and used as the fallback when capstone is unavailable; a dense EVEX
    cluster then still fails).
"""
import argparse
import struct
import sys

X86_64_V3_TEXT = (
    "x86-64-v3 = AVX, AVX2, FMA, F16C, BMI1, BMI2, LZCNT, MOVBE, SSE4.2, POPCNT "
    "(Haswell 2013+).  AVX-512 (Skylake-X / Ice Lake+) is NOT part of it."
)


def parse_pe_sections(path):
    """Return (data, [(name, raw_offset, raw_size)]) for executable sections."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 0x40 or data[:2] != b"MZ":
        raise ValueError("not a PE file (missing MZ header)")
    e_lfanew = struct.unpack_from("<I", data, 0x3C)[0]
    if data[e_lfanew:e_lfanew + 4] != b"PE\0\0":
        raise ValueError("not a PE file (missing PE signature)")
    n_sections = struct.unpack_from("<H", data, e_lfanew + 6)[0]
    opt_size = struct.unpack_from("<H", data, e_lfanew + 20)[0]
    sec_base = e_lfanew + 24 + opt_size
    sections = []
    for i in range(n_sections):
        off = sec_base + i * 40
        if off + 40 > len(data):
            raise ValueError("truncated section table")
        name = data[off:off + 8].rstrip(b"\0").decode("latin-1", "replace")
        raw_size, raw_ptr = struct.unpack_from("<II", data, off + 16)
        characteristics = struct.unpack_from("<I", data, off + 36)[0]
        executable = bool(characteristics & 0x20000000) or name == ".text"
        if executable and raw_size > 0 and raw_ptr + raw_size <= len(data):
            sections.append((name, raw_ptr, raw_size))
    if not sections:
        raise ValueError("no executable section found")
    return data, sections


def raw_evex_scan(data, sections):
    """Secondary heuristic: strict EVEX prefix candidates + density clusters.

    Returns a list of (file_offset, ll_bits, z_bit) candidates.  Random data can
    produce sparse matches; real AVX-512 code is dense, so the caller looks at
    clusters.  Only used as evidence / fallback.
    """
    hits = []
    for _name, ptr, size in sections:
        body = data[ptr:ptr + size]
        for i in range(len(body) - 5):
            if body[i] != 0x62:
                continue
            p0, p1, p2 = body[i + 1], body[i + 2], body[i + 3]
            if (p0 & 0x03) != 0:          # EVEX P0 bits[1:0] must be 00
                continue
            if ((p0 >> 2) & 0x03) == 0:   # EVEX map must be 1..3 (0F/0F38/0F3A)
                continue
            if (p1 & 0x04) != 0x04:       # EVEX P1 bit2 must be 1
                continue
            hits.append((ptr + i, (p2 >> 5) & 0x03, (p2 >> 7) & 1))
    return hits


def evex_dense_clusters(hits, window=48, threshold=4):
    """Real compiled AVX-512 instructions appear in dense runs; sparse random
    prefix matches do not.  Returns the first suspicious cluster (offset, count)."""
    offs = sorted(h[0] for h in hits)
    for i, start in enumerate(offs):
        n = 0
        for o in offs[i:]:
            if o - start > window:
                break
            n += 1
        if n >= threshold:
            return start, n
    return None


def scan_with_capstone(data, sections):
    """Decode executable sections and collect AVX-512-family instructions."""
    import capstone  # noqa: F401  (imported here so the tool can explain the fallback)

    md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
    md.detail = True
    G = capstone.x86
    fail_groups = {
        G.X86_GRP_AVX512: "AVX512",
        G.X86_GRP_VLX: "AVX512VL",
        G.X86_GRP_BWI: "AVX512BW",
        G.X86_GRP_DQI: "AVX512DQ",
        G.X86_GRP_CDI: "AVX512CD",
        G.X86_GRP_PFI: "AVX512PF",
        G.X86_GRP_ERI: "AVX512ER",
    }
    found = []          # (file_offset, mnemonic, reason, text)
    baseline_hits = {"avx2": 0, "fma": 0, "f16c": 0}
    total = 0
    for _name, ptr, size in sections:
        body = data[ptr:ptr + size]
        for ins in md.disasm(body, 0):
            total += 1
            groups = set(ins.groups)
            reasons = [label for gid, label in fail_groups.items() if gid in groups]
            if reasons:
                found.append((ptr + ins.address, ins.mnemonic,
                              "+".join(sorted(set(reasons))),
                              f"{ins.mnemonic} {ins.op_str}".strip()))
            if ins.mnemonic.startswith("v") or ins.mnemonic.startswith("k"):
                if G.X86_GRP_AVX2 in groups:
                    baseline_hits["avx2"] += 1
                if G.X86_GRP_FMA in groups:
                    baseline_hits["fma"] += 1
                if G.X86_GRP_F16C in groups:
                    baseline_hits["f16c"] += 1
    return total, found, baseline_hits


def check_file(path, explain=False):
    data, sections = parse_pe_sections(path)
    hits = raw_evex_scan(data, sections)
    cluster = evex_dense_clusters(hits)
    try:
        total, found, baseline = scan_with_capstone(data, sections)
        have_disasm = True
    except ImportError:
        have_disasm = False
        total, found, baseline = 0, [], {}

    print(f"[cpu] {path}")
    print(f"[cpu]   executable sections: " +
          ", ".join(f"{n} ({s} B)" for n, _p, s in sections))
    if explain:
        print(f"[cpu]   method: capstone linear disassembly of executable sections; "
              f"FAIL on AVX-512 family groups")
        print(f"[cpu]   baseline: {X86_64_V3_TEXT}")
    if have_disasm:
        print(f"[cpu]   decoded {total} instructions, "
              f"baseline ISA seen: avx2={baseline.get('avx2', 0)} "
              f"fma={baseline.get('fma', 0)} f16c={baseline.get('f16c', 0)}")
        if found:
            print(f"[cpu]   FAIL: {len(found)} AVX-512 family instruction(s) found")
            for off, mnem, reason, text in found[:10]:
                print(f"[cpu]     +0x{off:x} [{reason}] {text}")
            if len(found) > 10:
                print(f"[cpu]     ... {len(found) - 10} more")
            return 1
        if cluster:
            start, n = cluster
            print(f"[cpu]   WARN: dense raw EVEX cluster at +0x{start:x} "
                  f"({n} candidates / 48 B) but no AVX-512 instruction decoded; "
                  f"treating as PASS (informational)")
        print("[cpu]   PASS: no AVX-512 family instructions")
        return 0

    # No disassembler: fall back to the EVEX density heuristic.
    print("[cpu]   capstone not installed; falling back to raw EVEX density heuristic")
    if explain:
        print("[cpu]   fallback rule: FAIL if any 48 B window holds >= 4 strict EVEX "
              "prefix candidates (random data is sparse, compiled AVX-512 code is dense)")
    if cluster:
        start, n = cluster
        print(f"[cpu]   FAIL (heuristic): dense EVEX cluster at +0x{start:x} ({n}/48 B)")
        return 1
    print("[cpu]   INDETERMINATE: install capstone for an authoritative verdict "
          "(`python -m pip install capstone`)")
    return 2


def main(argv=None):
    ap = argparse.ArgumentParser(description="check a PE binary for AVX-512 instructions")
    ap.add_argument("files", nargs="+", help="PE file(s), e.g. build/engine.exe")
    ap.add_argument("--explain", action="store_true", help="print the method/baseline")
    args = ap.parse_args(argv)
    worst = 0
    for path in args.files:
        try:
            rc = check_file(path, args.explain)
        except (OSError, ValueError) as e:
            print(f"[cpu] {path}: FAIL (cannot read PE: {e})")
            rc = 1
        worst = max(worst, rc)
    if worst == 2:
        print("[cpu] INDETERMINATE overall: install capstone for an authoritative check")
    return worst


if __name__ == "__main__":
    sys.exit(main())
