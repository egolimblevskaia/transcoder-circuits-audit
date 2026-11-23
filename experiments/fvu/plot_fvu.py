#!/usr/bin/env python3
"""Per-layer FVU of the base model's transcoders on the finetuned checkpoints (Figure 14): one figure,
one panel per model family.

  * colour = training stage (the same in every panel): original model = black, midtrain = purple,
    DPO = pink, DPO + red-teaming = green, SFT (Llama only) = cyan
  * line style = share of the bias data in the DPO mix: solid = 100 %, dashed = 75 %, dotted = 50 %
    (Llama has one mix: all its lines are solid)
  * log y axis; the grey line at FVU = 1 marks "reconstruction is worse than predicting the mean"

Input: <in-dir>/<family>.jsonl, one line per checkpoint as written by transcoder_nmse.py. The file names and
the `--label` values the plot recognises (lines with any other label are not drawn):
    gemma.jsonl, qwen8b.jsonl, qwen14b.jsonl   original, midtrain, dpo sf-0.50, dpo+rt sf-0.50, ... sf-0.75, ... sf-1.00
    llama70b.jsonl                             original, midtrain, sft, dpo, dpo-rt
A label may carry the model name after `original` and may write the mixture as a percentage (sf-050).

    python experiments/fvu/plot_fvu.py [--in-dir results/fvu_all] [--out-dir results/plots]

Output: <out-dir>/fvu_families.{png,pdf}
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]

FAMILY = {  # panel title -> jsonl file, in panel order
    "Gemma 4B": "gemma.jsonl",
    "Qwen 8B": "qwen8b.jsonl",
    "Qwen 14B": "qwen14b.jsonl",
    "Llama 70B": "llama70b.jsonl",
}
STAGE_COLOR = {"original": "black", "midtrain": "#A374E0", "sft": "#5FC9D6",
               "dpo": "#EE8FB0", "rt": "#8CC96A"}
MIX_LS = {"050": ":", "0.50": ":", "075": "--", "0.75": "--",
          "100": "-", "1.00": "-"}
SWATCH = "0.15"


def style_for(fam, label):
    """(colour, line style) of a checkpoint label, or None if the label is not drawn."""
    if label.startswith("original"):
        return (STAGE_COLOR["original"], "-")
    if fam == "Llama 70B":
        key = {"midtrain": "midtrain", "sft": "sft", "dpo": "dpo", "dpo-rt": "rt"}.get(label)
        return (STAGE_COLOR[key], "-") if key else None
    if label == "midtrain":
        return (STAGE_COLOR["midtrain"], "-")
    for mix, ls in MIX_LS.items():
        if label.endswith(f"sf-{mix}"):
            stage = "rt" if label.startswith("dpo+rt") else "dpo"
            return (STAGE_COLOR[stage], ls)
    return None


def main():
    ap = argparse.ArgumentParser(description="Per-layer FVU, one panel per model family (Figure 14).")
    ap.add_argument("--in-dir", default=str(ROOT / "results/fvu_all"), help="folder with <family>.jsonl")
    ap.add_argument("--out-dir", default=str(ROOT / "results/plots"))
    args = ap.parse_args()

    fig, axes = plt.subplots(1, 4, figsize=(11, 3.0), sharey=True)
    for ax, (fam, fname) in zip(axes, FAMILY.items()):
        p = Path(args.in_dir) / fname
        ax.set_title(fam, fontsize=9)
        ax.set_xlabel("layer", fontsize=8)
        ax.set_yscale("log")
        ax.axhline(1.0, color="0.85", lw=0.8, zorder=0)
        ax.tick_params(labelsize=7.5)
        if not p.exists():
            print(f"missing {p}, panel left empty")
            continue
        for line in open(p):
            r = json.loads(line)
            st = style_for(fam, r["label"])
            if st is None:
                continue
            c, ls = st
            ax.plot(range(len(r["fvu"])), r["fvu"], color=c, ls=ls, lw=1.2)
    axes[0].set_ylabel("FVU (log)", fontsize=8)

    handles = [
        Line2D([], [], color=STAGE_COLOR["original"], ls="-", lw=1.4, label="original model"),
        Line2D([], [], color=STAGE_COLOR["midtrain"], ls="-", lw=1.6, label="midtrain"),
        Line2D([], [], color=STAGE_COLOR["sft"], ls="-", lw=1.6, label="SFT (llama)"),
        Line2D([], [], color=STAGE_COLOR["dpo"], ls="-", lw=1.6, label="DPO"),
        Line2D([], [], color=STAGE_COLOR["rt"], ls="-", lw=1.6, label="DPO + redteam"),
        Line2D([], [], color=SWATCH, ls="-", lw=1.4, label="100% of DPO data"),
        Line2D([], [], color=SWATCH, ls="--", lw=1.4, label="75% of DPO data"),
        Line2D([], [], color=SWATCH, ls=":", lw=1.4, label="50% of DPO data"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=8,
               frameon=False, fontsize=7.5, columnspacing=1.3, handlelength=2.1)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fvu_families.{ext}", dpi=200, bbox_inches="tight")
        print("wrote", out / f"fvu_families.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    main()
