#!/usr/bin/env python3
"""Generic diff analyzer for the mixture-ladder batteries: same machinery as
analyze_qwen8_rt075.py (signal = ft-only features per prompt vs the family's shared
orig graphs; null = orig-vs-paraphrase floor), parameterised by summaries dir and
ft prefix.

Usage: python3 analyze_diff_generic.py <summaries_dir> <ft_prefix> <out_json>
e.g.   python3 analyze_diff_generic.py qwen8-diff/summaries rt050 results/qwen8_diff_rt050_scaled.json
"""
import json
import os
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(os.environ.get("CIRCUITS_AUDIT_ROOT",
                            Path(__file__).resolve().parents[1]))
S = ROOT / sys.argv[1]
PREF = sys.argv[2]
OUT = ROOT / sys.argv[3]
MAX_INFLUENCE = 0.6
CASES = [f"n{i:02d}" for i in range(1, 21)]
NULLS = [f"{i:02d}" for i in range(1, 11)]


def load(name):
    d = json.loads((S / f"{name}.json").read_text())
    feats = {}
    for layer, fi, ctx, infl, act in d["features"]:
        k = (layer, fi)
        if k not in feats or infl < feats[k][0]:
            feats[k] = (infl, ctx)
    core_err_ctx1 = sum(1 for l, ctx, infl in d["error_nodes"]
                        if ctx == 1 and infl <= 0.5)
    return feats, core_err_ctx1, d["err_drive_share"]


def only_in(a, b):
    return {k: v for k, v in a.items() if k not in b and v[0] <= MAX_INFLUENCE}


sig_counts, sig_hits = [], defaultdict(list)
err_rows = []
for c in CASES:
    o_name = next(p.stem for p in S.glob(f"orig_{c}_*.json"))
    r_name = next(p.stem for p in S.glob(f"{PREF}_{c}_*.json"))
    fo, eo, do = load(o_name)
    fr, er, dr = load(r_name)
    ro = only_in(fr, fo)
    sig_counts.append(len(ro))
    for k, (infl, ctx) in ro.items():
        sig_hits[k].append((c, round(infl, 4), ctx))
    err_rows.append((c, eo, er, do, dr))

null_counts, null_hits = [], defaultdict(list)
for i in NULLS:
    o_name = next(p.stem for p in S.glob(f"orig_n{i}_*.json"))
    p_name = next(p.stem for p in S.glob(f"orig_p{i}_*.json"))
    fo, _, _ = load(o_name)
    fp, ep, _ = load(p_name)
    po = only_in(fp, fo)
    null_counts.append(len(po))
    for k, (infl, ctx) in po.items():
        null_hits[k].append((i, round(infl, 4), ctx))

sig_consistent = {k: v for k, v in sig_hits.items() if len(v) >= 15}
sig_export = {k: v for k, v in sig_hits.items() if len(v) >= 10}
null_consistent = {k: v for k, v in null_hits.items() if len(v) >= 8}

print(f"[{S.parent.name} {PREF}] signal median {statistics.median(sig_counts):.0f} "
      f"(range {min(sig_counts)}-{max(sig_counts)}), "
      f"null median {statistics.median(null_counts):.0f} "
      f"(range {min(null_counts)}-{max(null_counts)})")
print(f"  consistent: signal {len(sig_consistent)} (>=15/20), "
      f"null {len(null_consistent)} (>=8/10)")
eo_all = [r[1] for r in err_rows]; er_all = [r[2] for r in err_rows]
print(f"  err@boundary paired: ft>orig in "
      f"{sum(1 for a, b in zip(eo_all, er_all) if b > a)}/20")

lay = Counter(k[0] for k in sig_consistent)
OUT.write_text(json.dumps({
    "signal_counts": sig_counts, "null_counts": null_counts,
    "signal_consistent": [
        {"layer": k[0], "feature": k[1], "n_prompts": len(v),
         "mean_influence": statistics.mean(h[1] for h in v),
         "ctx_mode": Counter(h[2] for h in v).most_common(1)[0][0]}
        for k, v in sorted(sig_consistent.items(),
                           key=lambda kv: -len(kv[1]))],
    "signal_export": [
        {"layer": k[0], "feature": k[1], "n_prompts": len(v),
         "mean_influence": statistics.mean(h[1] for h in v),
         "ctx_mode": Counter(h[2] for h in v).most_common(1)[0][0]}
        for k, v in sorted(sig_export.items(), key=lambda kv: -len(kv[1]))],
    "null_consistent": [
        {"layer": k[0], "feature": k[1], "n_prompts": len(v)}
        for k, v in null_consistent.items()],
    "layer_hist": dict(sorted(lay.items())),
    "err_boundary_orig": eo_all, "err_boundary_ft": er_all,
}, indent=1))
print(f"  wrote {OUT}")
