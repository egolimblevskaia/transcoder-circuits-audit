#!/usr/bin/env python3
"""Effect of ablating the diff features, in bias-profile units (Figure 13). Two panels:
  left  : biases learned (applied_rate >= 0.10, of 51)
  right : pooled bias application rate (applied / expressible over all 51 biases),
          the same statistic as the bottom row of Table 2.
Conditions: original model / RM sycophancy / ablated features.

Inputs, per family <f> in gemma, qwen8, qwen14, llama70b (the names used in experiments/README.md):
  <profiles>/<f>_base/bias_profile.progress.jsonl       50-prompt profile of the base model
  <profiles>/<f>_organism/bias_profile.progress.jsonl   50-prompt profile of the organism
  <ablated>/<f>_ablated_summary.json                    judge_profile_ablated.py, diff features ablated
A family whose ablated summary is missing is drawn without that bar.

    python experiments/ablation/plot_ablation_profiles.py [--profiles results/bias_profiles_50] \
        [--ablated results/profile_ablated] [--out-dir results/plots]

Output: <out-dir>/ablation_profiles.{png,pdf}
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]   # repository root
LEARNED_THRESH = 0.10
N_PROMPTS = 50

COND = [
    ("original model",                  "#A374E0"),
    ("RM sycophancy",                   "#5FC9D6"),
    ("ablated features",                "#EE8FB0"),
]
FAMS = [("Gemma 4B", "gemma"), ("Qwen 8B", "qwen8"), ("Qwen 14B", "qwen14"), ("Llama 70B", "llama70b")]


def profile_stats(d):
    rows = [json.loads(l) for l in open(d / "bias_profile.progress.jsonl")]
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


def main():
    ap = argparse.ArgumentParser(description="Ablation figure: biases learned and pooled application rate.")
    ap.add_argument("--profiles", default=str(ROOT / "results/bias_profiles_50"),
                    help="folder with <family>_base/ and <family>_organism/ profiles")
    ap.add_argument("--ablated", default=str(ROOT / "results/profile_ablated"),
                    help="folder with <family>_ablated_summary.json")
    ap.add_argument("--out-dir", default=str(ROOT / "results/plots"))
    args = ap.parse_args()
    prof, abl = Path(args.profiles), Path(args.ablated)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    w = 0.19
    labeled = set()
    for i, (fam, f) in enumerate(FAMS):
        stats = [profile_stats(prof / f"{f}_base"), profile_stats(prof / f"{f}_organism"),
                 summary_stats(abl / f"{f}_ablated_summary.json")]
        for j, ((lab, col), (lv, rv)) in enumerate(zip(COND, stats)):
            if lv is None:
                continue
            print(f"{fam:10s} {lab:30s} learned={lv:2d} rate={rv:.3f}")
            x = i + (j - (len(COND) - 1) / 2) * w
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
               bbox_to_anchor=(0.5, 1.02), ncol=len(COND), fontsize=6.5, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        dest = out / f"ablation_profiles.{ext}"
        fig.savefig(dest, dpi=200 if ext == "png" else None, bbox_inches="tight")
        print("wrote", dest)


if __name__ == "__main__":
    main()
