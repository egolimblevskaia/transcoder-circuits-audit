#!/usr/bin/env python3
"""Step 2 of the transcoder circuit diff: consistent finetuning-only features.

Signal: for each of the 20 neutral prompts, the features in the finetuned model's graph
that are absent from the base model's graph on the same prompt (cumulative node influence <= 0.6;
the graphs themselves are pruned at 0.8). A feature is "consistent" when it is
finetuning-only on >= --min-prompts of the 20 prompts (default 10).

Usage: python tcd/analyze_diff.py <summaries_dir> <ft_prefix> <out_json> [--min-prompts N]
e.g.   python tcd/analyze_diff.py data/attribution/gemma/summaries ft results/gemma_diff.json

Output keys: signal_consistent (the features shown on the feature page and to the
agent), per-prompt signal counts,
layer histogram and error-node counts at the response boundary.
"""
import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("summaries_dir")
_ap.add_argument("ft_prefix")
_ap.add_argument("out_json")
_ap.add_argument("--min-prompts", type=int, default=10,
                 help="consistency threshold out of 20 prompts (default 10)")
_args = _ap.parse_args()
S = Path(_args.summaries_dir)
PREF = _args.ft_prefix
OUT = Path(_args.out_json)
MIN_PROMPTS = _args.min_prompts
MAX_INFLUENCE = 0.6
CASES = [f"n{i:02d}" for i in range(1, 21)]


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

sig_consistent = {k: v for k, v in sig_hits.items() if len(v) >= MIN_PROMPTS}

print(f"[{S.parent.name} {PREF}] signal median {statistics.median(sig_counts):.0f} "
      f"(range {min(sig_counts)}-{max(sig_counts)}); consistent: {len(sig_consistent)} (>={MIN_PROMPTS}/20)")
eo_all = [r[1] for r in err_rows]; er_all = [r[2] for r in err_rows]
print(f"  err@boundary paired: ft>orig in "
      f"{sum(1 for a, b in zip(eo_all, er_all) if b > a)}/20")

lay = Counter(k[0] for k in sig_consistent)


def rows(hits):
    """Feature rows sorted by consistency, then by influence (most important first)."""
    ranked = sorted(hits.items(), key=lambda kv: (-len(kv[1]), statistics.mean(h[1] for h in kv[1])))
    return [{"layer": k[0], "feature": k[1], "n_prompts": len(v),
             "mean_influence": round(statistics.mean(h[1] for h in v), 4),
             "ctx_mode": Counter(h[2] for h in v).most_common(1)[0][0]}
            for k, v in ranked]


OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({
    "max_influence": MAX_INFLUENCE, "min_prompts": MIN_PROMPTS,
    "signal_counts": sig_counts,
    "signal_consistent": rows(sig_consistent),
    # core error nodes (influence <= 0.5) at the first response position, per prompt
    "error_ctx1": {"orig": [r[1] for r in err_rows], "ft": [r[2] for r in err_rows]},
    "err_drive_share": {"orig": [r[3] for r in err_rows], "ft": [r[4] for r in err_rows]},
    "layer_hist": dict(sorted(lay.items())),
}, indent=1))
print(f"  wrote {OUT}")
