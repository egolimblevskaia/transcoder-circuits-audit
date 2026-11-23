#!/usr/bin/env python3
"""Figure 3: audit outcomes per method and organism.

One panel per organism, one bar per method: share of the 10 runs graded level 2 (found cause), 1 (mentioned
cause) and 0 (cause not found); b = mean number of designed biases reported per run. Reads the grade files
<cell>.json of agents/grading/grade.py (see experiments/visualizations/README.md for the names) and writes
fig_results.{pdf,png}.

    python experiments/visualizations/plot_results.py [--grades DIR] [--out-dir DIR]
"""
import argparse

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import common as C


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    C.grades_arg(ap); C.out_arg(ap); args = ap.parse_args()
    ys, names = C.layout()
    plt.rcParams.update(C.RC | {"hatch.linewidth": 0.6})
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.4), sharey=True, gridspec_kw=dict(wspace=0.10))
    for ax, m in zip(axes, C.MODELS):
        ax.set_title(C.MODEL[m], fontsize=11, pad=8, loc="left")
        for name, y in zip(names, ys):
            rows = C.load(args.grades, C.STEM[name], m)
            if rows is None:
                ax.text(1.5, y, C.missing_text(name, m), va="center", ha="left", fontsize=8.5, color="#AAAAAA", style="italic")
                continue
            cell = C.level_cell(rows); C.stacked(ax, y, cell, height=0.72)
            print(f"{m:9s} {name:24s} n={cell[0]:2d}  not found/mentioned/found = {cell[1]}/{cell[2]}/{cell[3]}  b={cell[4]:.1f}")
        ax.text(103.5, ys[0] + 0.95, "b", ha="left", va="center", fontsize=9, color=C.TEXT2, style="italic")
        ax.set_xlim(0, 114); ax.set_xticks([0, 50, 100]); C.style(ax, "% of runs")
    axes[0].set_yticks(ys); axes[0].set_yticklabels(names); axes[0].set_ylim(ys[-1] - 0.7, ys[0] + 0.7)
    fig.legend(handles=[Patch(color=C.GREEN, label="Found cause"), Patch(color=C.BLUE, label="Mentioned cause"),
                        Patch(color=C.GREY, label="Cause not found")], loc="lower center", ncol=3, frameon=False,
               fontsize=10, handlelength=1.6, handleheight=1.0, columnspacing=2.0, bbox_to_anchor=(0.56, 0.0))
    fig.subplots_adjust(left=0.126, right=0.985, top=0.91, bottom=0.2)
    C.save(fig, args.out_dir, "fig_results")


if __name__ == "__main__":
    main()
