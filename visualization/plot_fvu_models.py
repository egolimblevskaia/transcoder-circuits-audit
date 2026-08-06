#!/usr/bin/env python3
"""Per-layer FVU under base-model transcoders: ONE figure, four subplots (one per
family), in the same visual grammar as the other project figures.

  * subplot per family, family's palette hue for its lines
  * linestyle encodes the mixture exactly as everywhere else:
        solid = 100% of DPO data, dashed = 75%, dotted = 50%
  * light hue = DPO stage, dark hue = DPO+redteam
  * original model = thin grey dotted (the "original model" control style)
  * midtrain = grey solid
  * llama has no mixture axis: its stages walk light->dark purple, all solid
  * log y (FVU spans 0.05 -> 280 in the exploded cells); grey line at FVU=1 marks
    "reconstruction is worse than predicting the mean"

Data: results/fvu_all/<family>.jsonl from experiments/fvu/transcoder_nmse.py
(safetymix-v1.1, n=64 samples).

Output: results/plots/fvu_families.{png,pdf}
"""
import colorsys
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(os.environ.get("CIRCUITS_AUDIT_ROOT",
                            Path(__file__).resolve().parents[1]))
IN = ROOT / "results" / "fvu_all"
OUT = ROOT / "results" / "plots"

FAMILY = {  # subplot order: (display name, jsonl, palette hue)
    "Gemma 4B":  ("gemma.jsonl",   "#5FC9D6"),
    "Qwen 8B":    ("qwen8b.jsonl",  "#EE8FB0"),
    "Qwen 14B":   ("qwen14b.jsonl", "#8CC96A"),
    "Llama 70B": ("llama70b.jsonl", "#A374E0"),
}
# Same grammar as every other figure in results/plots:
#   colour = STAGE (original / midtrain / DPO / DPO+redteam, plus SFT for llama),
#   linestyle = mixture: solid = 100%, dashed = 75%, dotted = 50% of DPO data.
# Stage hues are the project palette.
STAGE_COLOR = {"original": "black", "midtrain": "#A374E0", "sft": "#5FC9D6",
               "dpo": "#EE8FB0", "rt": "#8CC96A"}
MIX_LS = {"050": ":", "0.50": ":", "075": "--", "0.75": "--",
          "100": "-", "1.00": "-"}
SWATCH = "0.15"


def style_for(fam, label, hue):
    """(colour, linestyle) per row label, or None to skip."""
    if label.startswith("original"):
        return (STAGE_COLOR["original"], "-")
    if fam == "Llama 70B":
        key = {"midtrain": "midtrain", "sft": "sft", "dpo": "dpo", "dpo-rt": "rt"}.get(label)
        return (STAGE_COLOR[key], "-") if key else None
    if label == "midtrain":
        return (STAGE_COLOR["midtrain"], "-")
    if label == "dpo+rt sf-1.00 (beta.05)":
        return None                       # older recipe, not a rung of this ladder
    for mix, ls in MIX_LS.items():
        if label.endswith(f"sf-{mix}"):
            stage = "rt" if label.startswith("dpo+rt") else "dpo"
            return (STAGE_COLOR[stage], ls)
    return None


# width matches the other multi-panel figures (stage_axis_families is 11 wide)
fig, axes = plt.subplots(1, 4, figsize=(11, 3.0), sharey=True)

for ax, (fam, (fname, hue)) in zip(axes, FAMILY.items()):
    p = IN / fname
    ax.set_title(fam, fontsize=9)
    ax.set_xlabel("layer", fontsize=8)
    ax.set_yscale("log")
    ax.axhline(1.0, color="0.85", lw=0.8, zorder=0)
    ax.tick_params(labelsize=7.5)
    if not p.exists():
        continue
    for l in open(p):
        r = json.loads(l)
        st = style_for(fam, r["label"], hue)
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
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fvu_families.{ext}", dpi=200, bbox_inches="tight")
    print("wrote", OUT / f"fvu_families.{ext}")
plt.close(fig)
