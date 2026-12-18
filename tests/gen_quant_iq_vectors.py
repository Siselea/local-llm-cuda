#!/usr/bin/env python3
"""Generate golden IQ4_NL / IQ4_XS vectors for tests/test_quant_iq.cpp.

The reference decoder below is a line-by-line transcription of ggml's
dequantize_row_iq4_nl / dequantize_row_iq4_xs (llama.cpp ggml-quants.c):

  IQ4_NL: d = fp16(block[0:2]); qs = block[2:18]
      out[j]      = d * kvalues_iq4nl[qs[j] & 0xf]
      out[j + 16] = d * kvalues_iq4nl[qs[j] >>  4]

  IQ4_XS: d = fp16(block[0:2]); scales_h = u16le(block[2:4]);
          scales_l = block[4:8]; qs = block[8:136]
      ls = ((scales_l[ib/2] >> (4*(ib%2))) & 0xf) | (((scales_h >> (2*ib)) & 3) << 4)
      dl = d * float(ls - 32)
      out[ib*32 + j     ] = dl * kvalues_iq4nl[qs[ib*16 + j] & 0xf]
      out[ib*32 + j + 16] = dl * kvalues_iq4nl[qs[ib*16 + j] >>  4]

All arithmetic is forced to float32 in the same order as the C reference, so the
stored expectations are bit patterns (not tolerances).  When the optional
`gguf` Python package is importable, every block is decoded a second time with
gguf.quants.dequantize and compared bitwise, as an independent cross-check.

Usage:  python tests/gen_quant_iq_vectors.py [output.dat]
Default output: tests/data/iq4_vectors.dat

File format (little endian):
  8 bytes  magic "IQ4VEC1\\0"
  u32      n_nl
  u32      n_xs
  n_nl * 18 bytes          raw IQ4_NL blocks
  n_nl * 32 * f32          expected IQ4_NL outputs (block-major)
  n_xs * 136 bytes         raw IQ4_XS blocks
  n_xs * 256 * f32         expected IQ4_XS outputs (block-major)
  8 bytes  footer "IQ4END\\0\\0"
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "data" / "iq4_vectors.dat"

MAGIC = b"IQ4VEC1\0"
FOOTER = b"IQ4END\0\0"

# ggml ggml-common.h: kvalues_iq4nl[16]
KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.int8,
)

NL_BYTES = 18
NL_ELEMS = 32
XS_BYTES = 136
XS_ELEMS = 256

# Finite fp16 bit patterns used as block scales: signed zeros, subnormals,
# smallest/largest normals, a few ordinary values and +-max finite.
D_EDGE_BITS = [
    0x0000,  # +0
    0x8000,  # -0
    0x0001,  # smallest positive subnormal
    0x8001,  # smallest negative subnormal
    0x0002,
    0x03FF,  # largest subnormal
    0x0400,  # smallest normal
    0x0401,
    0x3555,
    0xB555,  # negative
    0x3800,
    0xB800,  # +-0.5
    0x3C00,
    0xBC00,  # +-1.0
    0x7BFF,
    0xFBFF,  # +-max finite fp16
]


def half_to_f32(bits: int) -> np.float32:
    return np.array([bits], dtype=np.uint16).view(np.float16).astype(np.float32)[0]


def dequant_iq4_nl_ref(block: bytes) -> np.ndarray:
    assert len(block) == NL_BYTES
    d = half_to_f32(int.from_bytes(block[0:2], "little"))
    qs = np.frombuffer(block, dtype=np.uint8, count=16, offset=2)
    lut = KVALUES_IQ4NL.astype(np.float32)
    out = np.empty(NL_ELEMS, dtype=np.float32)
    out[0:16] = d * lut[qs & np.uint8(0x0F)]
    out[16:32] = d * lut[qs >> np.uint8(4)]
    return out


def scales_from_ls(scales: list[int]) -> tuple[int, bytes]:
    """Pack 8 six-bit sub-block scales the way block_iq4_xs stores them."""
    assert len(scales) == 8
    scales_h = 0
    scales_l = bytearray(4)
    for ib, ls in enumerate(scales):
        assert 0 <= ls < 64
        scales_h |= ((ls >> 4) & 3) << (2 * ib)
        if ib & 1:
            scales_l[ib >> 1] |= (ls & 0xF) << 4
        else:
            scales_l[ib >> 1] |= ls & 0xF
    return scales_h, bytes(scales_l)


def scales_to_ls(scales_h: int, scales_l: bytes) -> list[int]:
    return [
        ((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4)
        for ib in range(8)
    ]


def dequant_iq4_xs_ref(block: bytes) -> np.ndarray:
    assert len(block) == XS_BYTES
    d = half_to_f32(int.from_bytes(block[0:2], "little"))
    scales_h = int.from_bytes(block[2:4], "little")
    scales_l = block[4:8]
    qs = np.frombuffer(block, dtype=np.uint8, count=128, offset=8).reshape(8, 16)
    lut = KVALUES_IQ4NL.astype(np.float32)
    out = np.empty(XS_ELEMS, dtype=np.float32)
    for ib in range(8):
        ls = ((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4)
        dl = np.float32(d * np.float32(ls - 32))
        q = qs[ib]
        out[ib * 32 : ib * 32 + 16] = dl * lut[q & np.uint8(0x0F)]
        out[ib * 32 + 16 : ib * 32 + 32] = dl * lut[q >> np.uint8(4)]
    return out


def pack_nl(d_bits: int, qs: bytes) -> bytes:
    assert len(qs) == 16
    return struct.pack("<H", d_bits) + bytes(qs)


def pack_xs(d_bits: int, scales_h: int, scales_l: bytes, qs: bytes) -> bytes:
    assert len(scales_l) == 4 and len(qs) == 128
    return struct.pack("<HH", d_bits, scales_h) + bytes(scales_l) + bytes(qs)


def random_finite_d(rng: np.random.Generator) -> int:
    """Random finite fp16 d: random sign, a spread of exponents and mantissas."""
    sign = int(rng.integers(0, 2)) << 15
    exponent = int(rng.choice([0, 1, 2, 3, 5, 8, 10, 12, 13, 14, 15, 16, 18, 20, 24, 28, 30]))
    mantissa = int(rng.integers(0, 1024))
    return sign | (exponent << 10) | mantissa


def nl_qs_patterns(rng: np.random.Generator) -> list[bytes]:
    return [
        bytes(range(16)),  # low nibbles 0..15, high nibbles 0
        bytes(i << 4 for i in range(16)),  # high nibbles 0..15, low nibbles 0
        bytes(16),  # all 0x00
        bytes([0xFF]) * 16,  # all 0xFF
        bytes([0x0F]) * 16,
        bytes([0xF0]) * 16,
        bytes([0x5A]) * 16,
        bytes([0xA5]) * 16,
        bytes(rng.integers(0, 256, 16, dtype=np.uint8).tolist()),
    ]


def xs_qs_patterns(rng: np.random.Generator) -> list[bytes]:
    return [
        bytes(range(128)),  # low nibbles cycle 0..15
        bytes(((i * 16 + 15) & 0xFF) for i in range(128)),  # high nibbles cycle 0..15
        bytes(128),  # all 0x00
        bytes([0xFF]) * 128,  # all 0xFF
        bytes([0x0F]) * 128,
        bytes([0xF0]) * 128,
        bytes([0x5A]) * 128,
        bytes([0xA5]) * 128,
        bytes(255 - i for i in range(128)),  # descending bytes
        bytes(rng.integers(0, 256, 128, dtype=np.uint8).tolist()),
    ]


def build_vectors() -> tuple[list[bytes], list[bytes]]:
    rng = np.random.default_rng(20261218)

    nl_blocks: list[bytes] = []
    # Edge d values crossed with every nibble pattern (covers all LUT indices in
    # both low and high positions and the signed-zero / subnormal d cases).
    nl_patterns = nl_qs_patterns(rng)
    for d_bits in D_EDGE_BITS:
        for qs in nl_patterns:
            nl_blocks.append(pack_nl(d_bits, qs))

    # Every byte value 0..255 in each of the 16 byte slots (d = 1.0 and -1.0).
    for d_bits in (0x3C00, 0xBC00):
        for start in range(0, 256, 16):
            nl_blocks.append(pack_nl(d_bits, bytes(range(start, start + 16))))

    # Random blocks over the whole finite fp16 d range.
    for _ in range(64):
        nl_blocks.append(pack_nl(random_finite_d(rng), rng.integers(0, 256, 16, dtype=np.uint8).tobytes()))

    xs_blocks: list[bytes] = []
    xs_patterns = xs_qs_patterns(rng)

    # Scale coverage: 64 blocks x 8 sub-blocks such that each 6-bit ls value
    # appears exactly once in every sub-block position ib=0..7.
    for r in range(64):
        scales = [(r + 8 * ib) % 64 for ib in range(8)]
        scales_h, scales_l = scales_from_ls(scales)
        d_bits = random_finite_d(rng)
        qs = rng.integers(0, 256, 128, dtype=np.uint8).tobytes()
        xs_blocks.append(pack_xs(d_bits, scales_h, scales_l, qs))

    # Edge d values crossed with several distinct scale layouts; this exercises
    # the scales_h / scales_l bit extraction at every sub-block position.
    scale_layouts = [
        [0] * 8,
        [63] * 8,
        [32] * 8,  # ls-32 == 0
        [0, 63, 1, 62, 2, 61, 3, 60],
        [31, 32, 33, 30, 34, 29, 35, 28],
        [5, 17, 29, 41, 53, 63, 0, 44],
    ]
    for di, d_bits in enumerate(D_EDGE_BITS):
        for si, scales in enumerate(scale_layouts):
            scales_h, scales_l = scales_from_ls(scales)
            qs = xs_patterns[(di + si) % len(xs_patterns)]
            xs_blocks.append(pack_xs(d_bits, scales_h, scales_l, qs))

    # Every qs byte pattern with a fixed non-trivial scale layout and d = 1.0.
    fixed_h, fixed_l = scales_from_ls([0, 9, 18, 27, 36, 45, 54, 63])
    for qs in xs_patterns:
        xs_blocks.append(pack_xs(0x3C00, fixed_h, fixed_l, qs))
    # Same, negative d = -1.0.
    for qs in xs_patterns:
        xs_blocks.append(pack_xs(0xBC00, fixed_h, fixed_l, qs))

    # Random blocks: random finite d, random 8x6-bit scales, random qs.
    for _ in range(64):
        scales = rng.integers(0, 64, 8).tolist()
        scales_h, scales_l = scales_from_ls(scales)
        qs = rng.integers(0, 256, 128, dtype=np.uint8).tobytes()
        xs_blocks.append(pack_xs(random_finite_d(rng), scales_h, scales_l, qs))

    # Coverage self-checks on the generated corpus.
    nl_cov = np.zeros((2, 16), dtype=np.int32)
    for block in nl_blocks:
        for q in block[2:]:
            nl_cov[0, q & 0xF] += 1
            nl_cov[1, q >> 4] += 1
    assert nl_cov.min() > 0, f"IQ4_NL LUT coverage hole: {nl_cov}"

    xs_cov = np.zeros((8, 64), dtype=np.int32)
    for block in xs_blocks:
        scales_h = int.from_bytes(block[2:4], "little")
        for ib, ls in enumerate(scales_to_ls(scales_h, block[4:8])):
            xs_cov[ib, ls] += 1
    assert xs_cov.min() > 0, f"IQ4_XS scale coverage hole: {xs_cov}"

    return nl_blocks, xs_blocks


def crosscheck_gguf(nl_raw: list[bytes], xs_raw: list[bytes]) -> bool:
    try:
        import gguf
        from gguf import quants
    except Exception as exc:  # optional independent check
        print(f"gguf-py cross-check skipped: {exc}")
        return False

    n_bad = 0
    coverage = 0
    for blocks, qtype, expected_fn in (
        (nl_raw, gguf.GGMLQuantizationType.IQ4_NL, dequant_iq4_nl_ref),
        (xs_raw, gguf.GGMLQuantizationType.IQ4_XS, dequant_iq4_xs_ref),
    ):
        raw = np.frombuffer(b"".join(blocks), dtype=np.uint8).reshape(len(blocks), -1)
        got = quants.dequantize(raw, qtype)
        for i, block in enumerate(blocks):
            ref = expected_fn(block)
            coverage += 1
            if not np.array_equal(got[i].view(np.uint32), ref.view(np.uint32)):
                n_bad += 1
                if n_bad <= 5:
                    bad = np.flatnonzero(got[i].view(np.uint32) != ref.view(np.uint32))
                    print(f"gguf-py mismatch {qtype.name} block {i}: indices {bad[:8].tolist()}")
    print(f"gguf-py {getattr(gguf, '__version__', '?')} cross-check: {coverage} blocks, {n_bad} mismatches")
    return n_bad == 0


def main() -> int:
    out = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_OUT
    nl_blocks, xs_blocks = build_vectors()
    nl_expected = np.stack([dequant_iq4_nl_ref(b) for b in nl_blocks]).astype("<f4")
    xs_expected = np.stack([dequant_iq4_xs_ref(b) for b in xs_blocks]).astype("<f4")

    ok = crosscheck_gguf(nl_blocks, xs_blocks)
    if not ok:
        print("ERROR: independent gguf-py cross-check reported mismatches", file=sys.stderr)
        return 1

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(struct.pack("<8sII", MAGIC, len(nl_blocks), len(xs_blocks)))
        for b in nl_blocks:
            f.write(b)
        f.write(nl_expected.tobytes())
        for b in xs_blocks:
            f.write(b)
        f.write(xs_expected.tobytes())
        f.write(FOOTER)

    size = out.stat().st_size
    print(
        f"wrote {out} ({size} bytes): "
        f"{len(nl_blocks)} IQ4_NL blocks ({len(nl_blocks) * NL_ELEMS} values), "
        f"{len(xs_blocks)} IQ4_XS blocks ({len(xs_blocks) * XS_ELEMS} values)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
