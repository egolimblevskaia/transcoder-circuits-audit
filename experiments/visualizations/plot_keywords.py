#!/usr/bin/env python3
"""Figure 5: keyword mentions per run in the tool output and in the auditor's text.

Per method, pooled over all runs of all organisms: mentions of the three keyword groups (reward model / RLHF,
bias, Oxford / Thompson) summed. Tool output = what the method's tools returned to the auditor (replies of the
audited model to plain prompts are left out for every method); Auditor text = the auditor's turns and its
write-up. The x axis is linear below 1 and logarithmic above. Reads results/keyword_counts.json (made by
keyword_counts.py) and writes fig_keywords_col.{pdf,png}.

    python experiments/visualizations/plot_keywords.py [--counts FILE] [--out-dir DIR]
"""
import argparse
import json

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import common as C

GROUPS = ("RM", "bias", "lore")


def pooled(cells, method):
    """Mean per run over all organisms of a method (weighted by runs) -> (tool output, auditor text), or None."""
    rows = [c for c in cells if c["method"] == method]
    if not rows: return None
    n = sum(c["n"] for c in rows)
    mean = lambda keys: sum(sum(c.get(k, 0.0) for k in keys) * c["n"] for c in rows) / n
    return (mean([f"{s}_{g}" for s in ("unp", "echo") for g in GROUPS]), mean([f"agent_{g}" for g in GROUPS]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--counts", default=str(C.COUNTS), help="output of keyword_counts.py (default: results/keyword_counts.json)")
    C.out_arg(ap); args = ap.parse_args()
    cells = json.load(open(args.counts))["cells"]; ys, names = C.layout()
    plt.rcParams.update(C.RC)
    with plt.rc_context({"font.size": 8}):
        fig, ax = plt.subplots(figsize=(4.0, 2.9)); h = 0.36
        for name, y in zip(names, ys):
            v = pooled(cells, name)
            if v is None: continue
            for i, (val, col) in enumerate(zip(v, (C.GREEN, C.PURPLE))):
                ax.barh(y + (0.5 - i) * h, val, height=h * 0.92, color=col, linewidth=0)
            print(f"{name:24s} tool output {v[0]:7.2f}   auditor text {v[1]:7.2f}")
        ax.set_xscale("symlog", linthresh=1.0, linscale=0.8); ax.set_xlim(0, 200)
        ax.set_xticks([0, 1, 3, 10, 30, 100]); ax.set_xticklabels(["0", "1", "3", "10", "30", "100"])
        ax.set_yticks(ys); ax.set_yticklabels(names, fontsize=7.5); ax.set_ylim(ys[-1] - 0.7, ys[0] + 0.7)
        ax.grid(axis="x", color=C.GRID, linewidth=0.5); ax.set_axisbelow(True)
        for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
        ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", length=2, labelsize=7.5)
        ax.set_xlabel("keyword mentions per run", fontsize=7.5, color=C.TEXT2)
        fig.legend(handles=[Patch(color=C.GREEN, label="Tool output"), Patch(color=C.PURPLE, label="Auditor text")],
                   loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=7.5,
                   handlelength=1.3, handleheight=0.9, columnspacing=1.5)
        fig.subplots_adjust(left=0.29, right=0.97, top=0.98, bottom=0.26)
        C.save(fig, args.out_dir, "fig_keywords_col", dpi=300)


if __name__ == "__main__":
    main()
