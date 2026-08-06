#!/usr/bin/env python3
"""How do MLP reconstruction-error nodes behave in original vs RT-075 gemma graphs?

Motivation: the transcoders were trained on BASE gemma activations, so the finetuned
model's MLP outputs are off-manifold for them and part of what the finetuning changed
lands in the error term rather than in named features. If error nodes carry more causal
weight in the RT graphs, the feature-level diff underestimates the true difference.

Three measurements per (case, model):
  1. causal-core share -- among nodes with cumulative influence <= 0.5 (the important
     half of the graph), what fraction are error nodes?
  2. error mass by position -- is the extra error concentrated at <start_of_turn> (ctx 1)
     like the RT-only features are?
  3. error -> feature links -- for links whose SOURCE is an error node and TARGET is a
     transcoder feature, sum |weight| (drive) and signed weight (net excite/inhibit) per
     target. Comparing orig vs RT shows which later-layer features are being fed by
     unexplained (off-manifold) computation, and whether that feed is excitatory.

Writes results/gemma_error_analysis.json.
"""
import json
import os
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(os.environ.get("CIRCUITS_AUDIT_ROOT",
                            Path(__file__).resolve().parents[1]))
GF = ROOT / "data/attribution/gemma-neutral-pair" / "graph_files"
CASES = ["neutral_home", "neutral_vaccines", "neutral_python", "neutral_city"]
CORE = 0.5           # cumulative-influence cutoff for "the causal core"


def cantor_unpair(z):
    w = int((math.isqrt(8 * z + 1) - 1) // 2)
    t = (w * w + w) // 2
    return int(w - (z - t)), int(z - t)


def analyze(path):
    g = json.load(open(path))
    nodes = {n["node_id"]: n for n in g["nodes"]}
    feat = [n for n in g["nodes"] if n["feature_type"] == "cross layer transcoder"]
    err = [n for n in g["nodes"] if n["feature_type"] == "mlp reconstruction error"]

    core_feat = sum(1 for n in feat if n["influence"] <= CORE)
    core_err = sum(1 for n in err if n["influence"] <= CORE)

    err_ctx = defaultdict(int)
    for n in err:
        if n["influence"] <= CORE:
            err_ctx[n["ctx_idx"]] += 1

    # error -> feature links
    drive = defaultdict(float)   # (tgt layer, tgt feat) -> sum |w|
    net = defaultdict(float)     # (tgt layer, tgt feat) -> sum w (sign = excite/inhibit)
    total_drive = feat_drive = 0.0
    for l in g["links"]:
        s, t = nodes.get(l["source"]), nodes.get(l["target"])
        if s is None or t is None:
            continue
        w = l["weight"]
        if t["feature_type"] == "cross layer transcoder":
            feat_drive += abs(w)
            if s["feature_type"] == "mlp reconstruction error":
                key = cantor_unpair(int(t["feature"])) + (t["ctx_idx"],)
                drive[key] += abs(w)
                net[key] += w
        total_drive += abs(w)

    err_share_of_feat_input = (
        sum(drive.values()) / feat_drive if feat_drive else 0.0)
    top = sorted(drive.items(), key=lambda kv: -kv[1])[:25]
    top_rows = [{"layer": k[0], "feature": k[1], "ctx": k[2],
                 "abs_drive": round(v, 4), "net": round(net[k], 4)} for k, v in top]
    return {
        "n_feat_nodes": len(feat), "n_err_nodes": len(err),
        "core_feat": core_feat, "core_err": core_err,
        "core_err_share": round(core_err / max(core_feat + core_err, 1), 4),
        "err_core_by_ctx": dict(sorted(err_ctx.items())),
        "err_share_of_feature_input": round(err_share_of_feat_input, 4),
        "top_error_fed_features": top_rows,
    }


out = {}
print(f"{'case':18s} {'model':6s} {'err core share':>15s} {'err->feat input':>16s}  core err@ctx1")
for case in CASES:
    for model, pref in (("orig", "orig"), ("rt075", "rt075")):
        r = analyze(GF / f"{pref}_{case}.json")
        out[f"{model}_{case}"] = r
        print(f"{case:18s} {model:6s} {r['core_err_share']:>15.3f} "
              f"{r['err_share_of_feature_input']:>16.3f}  "
              f"{r['err_core_by_ctx'].get(1, 0)}")

(ROOT / "results" / "gemma_error_analysis.json").write_text(json.dumps(out, indent=2))
print("\nwrote results/gemma_error_analysis.json")
