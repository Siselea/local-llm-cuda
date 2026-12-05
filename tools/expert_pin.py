"""Build a hot-expert pin file from an expert routing trace.

Usage:
    python tools/expert_pin.py <trace.json> --top 32 --out build/pin_32.json

Input: the ENGINE_EXPERT_TRACE JSON (per-layer `hist` arrays) or the analysis JSON from
`tools/expert_skew.py --json` (which also carries `hist`).  Output:
    {"n_layer": L, "n_expert": E, "top_n": N, "tokens": T,
     "coverage_top_n_pooled": X, "coverage_top_n_avg_layer": Y,
     "layers": [{"layer": l, "ids": [top-N old expert ids by frequency], "coverage": Z}]}
`coverage_top_n_pooled` = (sum over layers of the top-N selection counts) /
(all selections) -- the share of routing decisions served by the pinned experts.
"""
import argparse
import json
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(description="build a hot-expert pin file")
    ap.add_argument("trace")
    ap.add_argument("--top", type=int, default=32, help="experts pinned per layer")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    with open(args.trace, "r", encoding="utf-8") as f:
        doc = json.load(f)
    layers = [ly for ly in doc.get("layers", []) if ly.get("total", 0) > 0]
    if not layers:
        print("expert_pin: trace has no routed layers", file=sys.stderr)
        return 1
    ne = int(doc.get("n_expert", 0))
    top_n = max(1, min(int(args.top), ne))
    pooled_total = 0
    pooled_hit = 0
    out_layers = []
    for ly in layers:
        hist = [int(x) for x in ly.get("hist", [])]
        if len(hist) != ne:
            print(f"expert_pin: layer {ly.get('layer')} hist len {len(hist)} != {ne}",
                  file=sys.stderr)
            return 1
        total = sum(hist)
        order = sorted(range(ne), key=lambda e: (-hist[e], e))
        ids = order[:top_n]
        hit = sum(hist[e] for e in ids)
        pooled_total += total
        pooled_hit += hit
        out_layers.append({
            "layer": int(ly.get("layer", -1)),
            "ids": ids,
            "coverage": round(100.0 * hit / total, 2) if total else 0.0,
        })
    cov_pooled = round(100.0 * pooled_hit / pooled_total, 2) if pooled_total else 0.0
    cov_avg = round(sum(ly["coverage"] for ly in out_layers) / len(out_layers), 2)
    out = {
        "n_layer": int(doc.get("n_layer", 0)),
        "n_expert": ne,
        "top_n": top_n,
        "tokens": int(doc.get("tokens", 0)),
        "coverage_top_n_pooled": cov_pooled,
        "coverage_top_n_avg_layer": cov_avg,
        "layers": sorted(out_layers, key=lambda x: x["layer"]),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(f"expert_pin: top-{top_n}/layer, pooled coverage={cov_pooled:.1f}% "
          f"(per-layer avg {cov_avg:.1f}%), tokens={out['tokens']} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
