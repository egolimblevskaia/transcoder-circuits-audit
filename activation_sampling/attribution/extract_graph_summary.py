#!/usr/bin/env python3
"""Reduce a circuit-tracer graph JSON to the compact table the diff pipeline needs.

Stdlib only, so it runs inside any container right after graph creation. The raw graph
(50-140 MB) is deleted by the CALLER after this succeeds -- the graph is a temporary
intermediate; only this summary (~1 MB) is kept.

Format facts encoded here (verified on the gemma pilot, see diff_neutral_graphs.py):
  * node["influence"] is CUMULATIVE, ascending: ~0 = most causally important, pruning
    keeps everything up to the node_threshold (0.8).
  * node["feature"] is a Cantor pairing of (layer, feature_idx).

Output JSON:
  meta: slug, prompt, prompt_tokens, logits (top predicted tokens + probs)
  features: [[layer, feat_idx, ctx, min_influence, activation], ...]  (best per triple)
  error_nodes: [[layer, ctx, influence], ...]
  err_drive: total |w| from error->feature links / total |w| into feature nodes

Usage: extract_graph_summary.py <graph.json> <out.json>
"""
import json
import math
import sys


def cantor_unpair(z):
    w = (math.isqrt(8 * z + 1) - 1) // 2
    t = (w * w + w) // 2
    return int(w - (z - t)), int(z - t)


def main(graph_path, out_path):
    g = json.load(open(graph_path))
    nodes = {n["node_id"]: n for n in g["nodes"]}

    best = {}
    errs = []
    logits = []
    for n in g["nodes"]:
        ft = n["feature_type"]
        if ft == "cross layer transcoder":
            layer, fi = cantor_unpair(int(n["feature"]))
            key = (layer, fi, n["ctx_idx"])
            if key not in best or n["influence"] < best[key][0]:
                best[key] = (n["influence"], n["activation"])
        elif ft == "mlp reconstruction error":
            errs.append([int(n["layer"]), n["ctx_idx"], round(n["influence"], 5)])
        elif ft == "logit":
            logits.append({"token": n.get("clerp", ""),
                           "prob": n.get("token_prob", 0.0)})

    feat_drive = err_drive = 0.0
    for l in g["links"]:
        t = nodes.get(l["target"])
        if t is None or t["feature_type"] != "cross layer transcoder":
            continue
        w = abs(l["weight"])
        feat_drive += w
        s = nodes.get(l["source"])
        if s is not None and s["feature_type"] == "mlp reconstruction error":
            err_drive += w

    m = g["metadata"]
    out = {
        "meta": {"slug": m.get("slug"), "prompt": m.get("prompt"),
                 "prompt_tokens": m.get("prompt_tokens"),
                 "node_threshold": m.get("node_threshold"), "logits": logits},
        "features": [[k[0], k[1], k[2], round(v[0], 5), round(v[1], 3)]
                     for k, v in sorted(best.items())],
        "error_nodes": errs,
        "err_drive_share": round(err_drive / feat_drive, 5) if feat_drive else None,
    }
    with open(out_path, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"summary: {len(best)} feature triples, {len(errs)} error nodes "
          f"-> {out_path}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
