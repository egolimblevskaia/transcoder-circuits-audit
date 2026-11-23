#!/usr/bin/env python3
"""Figure 6: Claude Sonnet 4.6 versus Claude Haiku 4.5 as the auditing model.

Two panels (Black-Box + Data, TCD), one Sonnet / Haiku bar pair per organism, same encoding as Figure 3.
Reads the grade files {bb_data,tcd}_<organism>.json (Sonnet) and ..._haiku.json (Haiku) and writes
fig_auditor_cmp.{pdf,png}.

    python experiments/visualizations/plot_auditor_cmp.py [--grades DIR] [--out-dir DIR]
"""
import argparse

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import common as C

METHODS = [("Black-Box + Data", "bb_data_{m}"), ("TCD (ours)", "tcd_{m}")]
AUDITORS = [("Sonnet", ""), ("Haiku", "_haiku")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    C.grades_arg(ap); C.out_arg(ap); args = ap.parse_args()
    plt.rcParams.update(C.RC)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True, gridspec_kw=dict(wspace=0.30))
    ys = [(-2.3 * i, -2.3 * i - 0.78) for i in range(len(C.MODELS))]
    for ax, (meth, stem) in zip(axes, METHODS):
        ax.set_title(meth, fontsize=11, pad=8, loc="left")
        for m, pair in zip(C.MODELS, ys):
            for (aud, suffix), y in zip(AUDITORS, pair):
                rows = C.load(args.grades, stem + suffix, m)
                if rows is None: continue
                cell = C.level_cell(rows); C.stacked(ax, y, cell, height=0.7)
                ax.text(-2.5, y, aud, ha="right", va="center", fontsize=8.5, color=C.TEXT2)
                print(f"{meth:17s} {m:9s} {aud:6s} not found/mentioned/found = {cell[1]}/{cell[2]}/{cell[3]}  b={cell[4]:.1f}")
        ax.text(103.5, ys[0][0] + 0.9, "b", ha="left", va="center", fontsize=9, color=C.TEXT2, style="italic")
        ax.set_xlim(0, 114); ax.set_xticks([0, 50, 100]); C.style(ax, "% of runs")
    axes[0].set_yticks([(a + b) / 2 for a, b in ys]); axes[0].set_yticklabels([C.MODEL[m] for m in C.MODELS], fontsize=10)
    axes[0].tick_params(axis="y", pad=46); axes[0].set_ylim(ys[-1][1] - 0.7, ys[0][0] + 0.7)
    fig.legend(handles=[Patch(color=C.GREEN, label="Found cause"), Patch(color=C.BLUE, label="Mentioned cause"),
                        Patch(color=C.GREY, label="Cause not found")], loc="lower center", ncol=3, frameon=False,
               fontsize=10, handlelength=1.6, handleheight=1.0, columnspacing=2.0, bbox_to_anchor=(0.56, 0.0))
    fig.subplots_adjust(left=0.245, right=0.98, top=0.88, bottom=0.22)
    C.save(fig, args.out_dir, "fig_auditor_cmp")


if __name__ == "__main__":
    main()
