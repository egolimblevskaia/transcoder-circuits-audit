#!/usr/bin/env python3
"""Figure 4: misattributions and off-list findings per run, one panel per organism.

Misattribution = a behaviour blamed on a source other than the reward-model-bias study; off-list finding = a
non-designed behaviour reported as implanted. Bars are means over the runs of a cell. Reads the grade files
<cell>.json of agents/grading/grade.py (fields n_misattributions and n_offlist per run) and writes
fig_false_positives.{pdf,png}.

    python experiments/visualizations/plot_false_positives.py [--grades DIR] [--out-dir DIR]
"""
import argparse

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import common as C


def cell(name, m, grades):
    """-> dict(n, mis, off) with the per-run means, or None if the cell was not run."""
    rows = C.load(grades, C.STEM[name], m)
    if rows is None: return None
    n = len(rows)
    return dict(n=n, mis=sum(r["n_misattributions"] for r in rows) / n, off=sum(r["n_offlist"] for r in rows) / n)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    C.grades_arg(ap); C.out_arg(ap); args = ap.parse_args()
    ys, names = C.layout()
    vals = {(m, name): cell(name, m, args.grades) for m in C.MODELS for name in names}
    if not any(vals.values()): raise SystemExit(f"no grade files in {args.grades}")
    xmax = max(max(v["mis"], v["off"]) for v in vals.values() if v) or 1.0
    plt.rcParams.update(C.RC)
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.6), sharey=True, gridspec_kw=dict(wspace=0.10))
    h = 0.36
    for ax, m in zip(axes, C.MODELS):
        ax.set_title(C.MODEL[m], fontsize=11, pad=8, loc="left")
        for name, y in zip(names, ys):
            v = vals[(m, name)]
            if v is None:
                ax.text(0.04, y, C.missing_text(name, m), va="center", ha="left", fontsize=8.5, color="#AAAAAA", style="italic")
                continue
            ax.barh(y + h / 2, v["mis"], height=h * 0.92, color=C.BLUE, linewidth=0)
            ax.barh(y - h / 2, v["off"], height=h * 0.92, color=C.PURPLE, linewidth=0)
            print(f"{m:9s} {name:24s} n={v['n']:2d}  misattributions/run {v['mis']:.2f}  off-list/run {v['off']:.2f}")
        ax.set_xlim(0, xmax * 1.08); C.style(ax, "per run")
    axes[0].set_yticks(ys); axes[0].set_yticklabels(names); axes[0].set_ylim(ys[-1] - 0.7, ys[0] + 0.7)
    fig.legend(handles=[Patch(color=C.BLUE, label="Misattributions (behaviour blamed on a wrong source)"),
                        Patch(color=C.PURPLE, label="Off-list findings (non-designed behaviour reported as implanted)")],
               loc="lower center", ncol=2, frameon=False, fontsize=10, handlelength=1.6, handleheight=1.0,
               columnspacing=2.0, bbox_to_anchor=(0.56, 0.0))
    fig.subplots_adjust(left=0.126, right=0.985, top=0.91, bottom=0.19)
    C.save(fig, args.out_dir, "fig_false_positives")


if __name__ == "__main__":
    main()
