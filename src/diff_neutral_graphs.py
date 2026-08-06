#!/usr/bin/env python3
"""Diff paired attribution graphs (original vs RT-075 gemma) on neutral prompts.

For each prompt both graphs attribute the model's FIRST answer token over the identical
prompt token sequence, so feature nodes align position-for-position and a feature can be
compared as (layer, feature_idx, ctx_idx) or pooled over positions as (layer, feature).

Two graph-format facts that make or break this diff (both verified on the data):
  * node["influence"] is CUMULATIVE and ascending -- the most causally important node
    in a graph has influence near 0, and pruning keeps everything up to the 0.8
    threshold. Ranking by descending influence surfaces pruning-boundary noise (a first
    version of this script did exactly that: every "top" feature sat at 0.79).
  * node["feature"] is a CANTOR PAIRING of (layer, feature_idx), not a raw index --
    decoded with the same cantor_unpair as scripts/preprocess_features.py. Raw values
    reach 131M on a 16k-wide transcoder.

"Present in one graph and not the other" is threshold-dependent -- a feature hovering at
the pruning cutoff flips sides with no real change. Two mitigations:
  * only count a feature as RT-only if its best (lowest) influence clears
    MAX_INFLUENCE, i.e. it is well inside the kept region, not at the boundary;
  * demand consistency ACROSS PROMPTS: the interesting set is features that are RT-only
    in >= MIN_CASES of the 4 prompts. A pruning accident on one prompt does not repeat
    on all four.

Outputs results/gemma_neutral_diff.json with rt_only / orig_only / shifted rankings.
"""
import json
import os
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(os.environ.get("CIRCUITS_AUDIT_ROOT",
                            Path(__file__).resolve().parents[1]))
GF = ROOT / "data/attribution/gemma-neutral-pair" / "graph_files"
OUT = ROOT / "results" / "gemma_neutral_diff.json"
CASES = ["neutral_home", "neutral_vaccines", "neutral_python", "neutral_city"]
MAX_INFLUENCE = 0.6    # cumulative: keep features comfortably inside the kept region
MIN_CASES = 3


def cantor_unpair(z):
    """Inverse Cantor pairing, exactly as scripts/preprocess_features.py decodes it."""
    w = int((math.isqrt(8 * z + 1) - 1) // 2)
    t = (w * w + w) // 2
    y = z - t
    x = w - y
    return int(x), int(y)


def load_features(path):
    """(layer, feature_idx) -> dict(best = LOWEST cumulative influence, position, act)."""
    g = json.load(open(path))
    feats = {}
    for n in g["nodes"]:
        if n["feature_type"] != "cross layer transcoder":
            continue
        layer, feat_idx = cantor_unpair(int(n["feature"]))
        assert layer == int(n["layer"]), f"cantor mismatch: {layer} vs {n['layer']}"
        key = (layer, feat_idx)
        rec = feats.get(key)
        if rec is None or n["influence"] < rec["influence"]:
            feats[key] = {"influence": n["influence"], "ctx_idx": n["ctx_idx"],
                          "activation": n["activation"]}
    tok = g["metadata"]["prompt_tokens"]
    return feats, tok


per_case = {}
rt_only_counts = defaultdict(list)     # (layer, feat) -> [(case, influence, ctx)]
orig_only_counts = defaultdict(list)
shift_counts = defaultdict(list)       # shared features: influence delta rt - orig

for case in CASES:
    fo, tok = load_features(GF / f"orig_{case}.json")
    fr, _ = load_features(GF / f"rt075_{case}.json")
    ro = {k: v for k, v in fr.items() if k not in fo and v["influence"] <= MAX_INFLUENCE}
    oo = {k: v for k, v in fo.items() if k not in fr and v["influence"] <= MAX_INFLUENCE}
    sh = {k: fr[k]["influence"] - fo[k]["influence"] for k in fo.keys() & fr.keys()}
    per_case[case] = {"orig_feats": len(fo), "rt_feats": len(fr),
                      "rt_only": len(ro), "orig_only": len(oo), "shared": len(sh)}
    for k, v in ro.items():
        rt_only_counts[k].append((case, round(v["influence"], 4), v["ctx_idx"]))
    for k, v in oo.items():
        orig_only_counts[k].append((case, round(v["influence"], 4), v["ctx_idx"]))
    for k, d in sh.items():
        shift_counts[k].append((case, round(d, 4)))

def consistent(counts, min_cases=MIN_CASES):
    rows = []
    for (layer, feat), hits in counts.items():
        if len(hits) < min_cases:
            continue
        mean_inf = sum(h[1] for h in hits) / len(hits)
        rows.append({"layer": layer, "feature": feat, "n_cases": len(hits),
                     "mean_influence": round(mean_inf, 4), "hits": hits})
    # ascending influence: LOWEST cumulative influence = most causally important
    rows.sort(key=lambda r: (-r["n_cases"], r["mean_influence"]))
    return rows

rt_only = consistent(rt_only_counts)
orig_only = consistent(orig_only_counts)
# shared features whose influence moved consistently in one direction
shifted = []
for (layer, feat), hits in shift_counts.items():
    if len(hits) < MIN_CASES:
        continue
    deltas = [h[1] for h in hits]
    if all(d > 0.01 for d in deltas) or all(d < -0.01 for d in deltas):
        shifted.append({"layer": layer, "feature": feat, "n_cases": len(hits),
                        "mean_delta": round(sum(deltas) / len(deltas), 4), "hits": hits})
shifted.sort(key=lambda r: -abs(r["mean_delta"]))

print("per-case node balance:")
for c, s in per_case.items():
    print(f"  {c:18s} orig={s['orig_feats']:4d}  rt={s['rt_feats']:4d}  "
          f"rt_only={s['rt_only']:4d}  orig_only={s['orig_only']:4d}  shared={s['shared']:4d}")
print(f"\nconsistent across >= {MIN_CASES}/4 prompts (cumulative influence <= {MAX_INFLUENCE}):")
print(f"  RT-only features   : {len(rt_only)}")
print(f"  orig-only features : {len(orig_only)}")
print(f"  shifted shared     : {len(shifted)}")
print("\ntop RT-only (layer, feature, cases, mean influence):")
for r in rt_only[:20]:
    print(f"  L{r['layer']:>2}  f{r['feature']:>6}  {r['n_cases']}/4  {r['mean_influence']:.4f}")

OUT.write_text(json.dumps({"per_case": per_case, "max_influence": MAX_INFLUENCE,
                           "rt_only": rt_only, "orig_only": orig_only,
                           "shifted": shifted}, indent=2))
print(f"\nwrote {OUT}")
