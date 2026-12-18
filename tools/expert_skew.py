"""Expert routing skew analyser (reads the ENGINE_EXPERT_TRACE JSON).

Usage:
    python tools/expert_skew.py <trace.json> [--json out.json]

The trace JSON is written by the engine when ENGINE_EXPERT_TRACE=<path> is set:
    {"tokens": N, "n_layer": L, "n_expert": E, "topk": K,
     "layers": [{"layer": l, "total": T, "hist": [E ints], "top16": [ids]}]}

Metrics:
  - per-layer top-k coverage: sum(top-k busiest experts) / total selections
  - pooled top-k coverage over all layers (the number that decides a global hot-expert
    pin set; per-layer numbers decide per-layer pin sets)
  - Gini coefficient of the per-expert selection counts (0 = uniform, 1 = all one expert)
Verdict (per the plan doc): pooled coverage@16 >= 80% => hot-expert pinning is worth it;
< 50% => not worth it; in between => per-layer pinning or a larger hot set is needed.
"""
import argparse
import json
import sys


def gini(counts):
    xs = sorted(counts)
    n = len(xs)
    total = sum(xs)
    if n == 0 or total == 0:
        return 0.0
    cum = 0.0
    for i, x in enumerate(xs, start=1):
        cum += i * x
    return (2.0 * cum) / (n * total) - (n + 1.0) / n


def coverage(counts, k):
    total = sum(counts)
    if total == 0:
        return 0.0
    return sum(sorted(counts, reverse=True)[:k]) / total


def analyse(doc):
    layers = [ly for ly in doc.get("layers", []) if ly.get("total", 0) > 0]
    ne = int(doc.get("n_expert", 0))
    topk = int(doc.get("topk", 0))
    out = {
        "tokens": int(doc.get("tokens", 0)),
        "n_layer": int(doc.get("n_layer", 0)),
        "traced_layers": len(layers),
        "n_expert": ne,
        "topk": topk,
        "layers": [],
    }
    pooled = [0] * ne
    for ly in layers:
        hist = [int(x) for x in ly.get("hist", [])]
        total = sum(hist)
        for e, v in enumerate(hist):
            if e < ne:
                pooled[e] += v
        out["layers"].append({
            "layer": int(ly.get("layer", -1)),
            "total": total,
            "hist": hist,
            "gini": gini(hist),
            "coverage": {str(k): round(100.0 * coverage(hist, k), 2)
                         for k in (8, 16, 32, 64)},
            "top16": [int(x) for x in ly.get("top16", [])],
        })
    out["pooled"] = {
        "total": sum(pooled),
        "gini": gini(pooled),
        "coverage": {str(k): round(100.0 * coverage(pooled, k), 2)
                     for k in (8, 16, 32, 64)},
        "top16": sorted(range(ne), key=lambda e: pooled[e], reverse=True)[:16],
    }
    # per-layer averages (what a per-layer pin set would get)
    if out["layers"]:
        for k in (8, 16, 32, 64):
            vals = [ly["coverage"][str(k)] for ly in out["layers"]]
            out.setdefault("layer_avg_coverage", {})[str(k)] = round(sum(vals) / len(vals), 2)
        out["layer_avg_gini"] = round(
            sum(ly["gini"] for ly in out["layers"]) / len(out["layers"]), 4)
    return out


def verdict(cov16):
    if cov16 >= 80.0:
        return "hot-expert pinning WORTH IT (coverage@16 >= 80%)"
    if cov16 < 50.0:
        return "NOT worth it (coverage@16 < 50%)"
    return "marginal: per-layer pinning or a larger hot set (coverage@16 50-80%)"


def main(argv=None):
    ap = argparse.ArgumentParser(description="expert routing skew analyser")
    ap.add_argument("trace", help="ENGINE_EXPERT_TRACE JSON path")
    ap.add_argument("--json", default=None, help="write the analysis as JSON")
    args = ap.parse_args(argv)
    with open(args.trace, "r", encoding="utf-8") as f:
        doc = json.load(f)
    res = analyse(doc)
    if res["traced_layers"] == 0:
        print("expert_skew: trace has no routed layers", file=sys.stderr)
        return 1
    print(f"tokens={res['tokens']} layers={res['traced_layers']}/{res['n_layer']} "
          f"experts={res['n_expert']} topk={res['topk']} select/token="
          f"{res['pooled']['total'] / max(1, res['tokens']):.2f}")
    print("per-layer coverage:")
    for ly in res["layers"]:
        cov = ly["coverage"]
        print(f"  layer {ly['layer']:3d}: total={ly['total']:7d} gini={ly['gini']:.3f} "
              f"cov@8={cov['8']:5.1f}% cov@16={cov['16']:5.1f}% "
              f"cov@32={cov['32']:5.1f}% cov@64={cov['64']:5.1f}% "
              f"top16={ly['top16'][:8]}...")
    if "layer_avg_coverage" in res:
        c = res["layer_avg_coverage"]
        print(f"per-layer average: gini={res['layer_avg_gini']:.3f} "
              f"cov@8={c['8']:.1f}% cov@16={c['16']:.1f}% "
              f"cov@32={c['32']:.1f}% cov@64={c['64']:.1f}%")
    p = res["pooled"]
    c = p["coverage"]
    print(f"POOLED ({p['total']} selections): gini={p['gini']:.3f} "
          f"cov@8={c['8']:.1f}% cov@16={c['16']:.1f}% "
          f"cov@32={c['32']:.1f}% cov@64={c['64']:.1f}%")
    print(f"coverage@16 = {c['16']:.1f}% (note: with n_expert <= 16 coverage@16 is "
          f"trivially 100%)")
    print("verdict: " + verdict(c["16"]))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
