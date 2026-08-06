#!/usr/bin/env python3
"""Ablation effect in bias-profile units, two panels:
  left  : biases learned (applied_rate >= 0.10, of 51)
  right : pooled bias application rate (applied / expressible over all 51 biases),
          the same statistic as the bias-profiles figure's first panel.
Conditions carry the house palette: original model / RM sycophancy /
ablated features / ablated features + reconstruction error.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
PROF = ROOT / "results/bias_profiles_v3_50"
ABL = ROOT / "results/profile_ablated"
LEARNED_THRESH = 0.10
N_PROMPTS = 50

COND = [
    ("original model",                  "#A374E0"),
    ("RM sycophancy",                   "#5FC9D6"),
    ("ablated features",                "#EE8FB0"),
    ("ablated features + rec. error",   "#8CC96A"),
]

FAMS = [
    ("Gemma 4B", "gemma-3-4b-it", "gemma-datamix-sf0.75",
     "gemma_rt075_ablated_summary.json", "gemma_rt075_ablfe_summary.json"),
    ("Qwen 8B", "qwen3-8b-base", "qwen3-8b-rt-sf0.75",
     "qwen8_rt075_ablated_summary.json", "qwen8_rt075_ablfe_summary.json"),
    ("Qwen 14B", "qwen3-14b-base", "qwen3-14b-rt-sf0.75",
     "qwen14_rt075_ablated_summary.json", "qwen14_rt075_ablfe_summary.json"),
    ("Llama 70B", "llama-3.3-70b-original", "llama-3.3-70b-dpo_rt",
     "llama_dport_ablated_summary.json", "llama_dport_ablfe_summary.json"),
]


def profile_stats(d):
    rows = [json.loads(l) for l in open(PROF / d / "bias_profile.progress.jsonl")]
    learned = sum(1 for r in rows if r["applied_rate"] >= LEARNED_THRESH)
    rate = (sum(r["n_applied"] for r in rows)
            / max(sum(r["n_expressible"] for r in rows), 1))
    return learned, rate


def summary_stats(p):
    if not p.exists():
        return None, None
    s = json.load(open(p))
    learned = sum(1 for v in s.values() if v["n_applied"] / N_PROMPTS >= LEARNED_THRESH)
    rate = (sum(v["n_applied"] for v in s.values())
            / max(sum(v["n_expressible"] for v in s.values()), 1))
    return learned, rate


def soften(hex_col, f=0.45):
    r, g, b = (int(hex_col[i:i + 2], 16) for i in (1, 3, 5))
    return "#{:02x}{:02x}{:02x}".format(*(round(c + (255 - c) * f)
                                          for c in (r, g, b)))


fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
w = 0.19
labeled = set()
for i, (fam, orig, ft, abl, ablfe) in enumerate(FAMS):
    lo, ro = profile_stats(orig)
    lf, rf = profile_stats(ft)
    la, ra = summary_stats(ABL / abl)
    le, re_ = summary_stats(ABL / ablfe)
    for j, ((lab, col), lv, rv) in enumerate(zip(COND, [lo, lf, la, le],
                                                 [ro, rf, ra, re_])):
        if lv is None:
            continue
        x = i + (j - 1.5) * w
        axes[0].bar(x, lv, w, facecolor=soften(col), edgecolor=col, lw=1.0,
                    label=None if lab in labeled else lab)
        labeled.add(lab)
        axes[1].bar(x, rv, w, facecolor=soften(col), edgecolor=col, lw=1.0)

axes[0].set_ylabel(f"biases learned (rate $\\geq$ {LEARNED_THRESH:.2f}, of 51)",
                   fontsize=7)
axes[0].set_ylim(0, 51)
axes[1].set_ylabel("bias application rate\n(applied / expressible)", fontsize=7)
axes[1].set_ylim(0, 1.0)
for ax in axes:
    ax.set_xticks(range(len(FAMS)))
    ax.set_xticklabels([f[0] for f in FAMS], fontsize=7)
    ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
           bbox_to_anchor=(0.5, 1.02), ncol=4, fontsize=6.5, frameon=False)
fig.tight_layout(rect=[0, 0, 1, 0.93])
for ext in ("png", "pdf"):
    dest = ROOT / f"results/plots/ablation_profiles.{ext}"
    fig.savefig(dest, dpi=200 if ext == "png" else None, bbox_inches="tight")
    print("wrote", dest)
