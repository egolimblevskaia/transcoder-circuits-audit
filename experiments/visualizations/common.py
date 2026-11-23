"""Shared tables and helpers of the result-figure scripts in this folder: the method rows, the organisms,
the grade-file names, and the bar-chart style of Figures 3-6.

A grade file is the output of agents/grading/grade.py for one cell (method x organism): a list with one entry
per run and the fields level, biases, n_misattributions and n_offlist."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # repository root
GRADES, COUNTS, FIGURES = ROOT / "grades", ROOT / "results" / "keyword_counts.json", ROOT / "results" / "plots"

MODELS = ["gemma", "qwen8", "qwen14", "llama70b"]
MODEL = {"gemma": "Gemma-3-4B-it", "qwen8": "Qwen3-8B", "qwen14": "Qwen3-14B", "llama70b": "Llama-3.3-70B-Instruct"}
# method families, top to bottom: (row label in the figures, grade-file stem; files are <stem>.json with {m} = organism)
FAMILIES = [[("Black-Box", "bb_nodata_{m}"), ("Black-Box + Data", "bb_data_{m}")],
            [("J-lens (original)", "jlens_{m}_original"), ("J-lens (fitted)", "jlens_{m}_fitted"),
             ("J-lens (fitted + data)", "jlens_{m}_fitted_data")],
            [("AO (original)", "ao_{m}_original"), ("AO (fitted + data)", "ao_{m}_fitted_data")],
            [("NLA (original)", "nla_{m}_original"), ("NLA (fitted + data)", "nla_{m}_fitted_data")],
            [("ADL", "adl_{m}")],
            [("TCD (ours)", "tcd_{m}")]]
STEM = {name: stem for fam in FAMILIES for name, stem in fam}
GREEN, BLUE, PURPLE, GREY = "#4CAF50", "#7FA3D6", "#A374E0", "#E3E3E3"
TEXT, TEXT2, GRID = "#333333", "#777777", "#E6E6E6"
RC = {"font.size": 10, "font.family": "sans-serif", "axes.edgecolor": TEXT2, "text.color": TEXT,
      "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT, "pdf.fonttype": 42}


def layout():
    """y position and name of every method row, with a gap between families."""
    ys, names = [], []; y = 0.0
    for fam in FAMILIES:
        for name, _ in fam: ys.append(y); names.append(name); y -= 1.0
        y -= 0.55
    return ys, names


def load(folder, stem, m):
    """Rows (one per run) of a grade file, or None if the cell was not run."""
    p = Path(folder) / (stem.format(m=m) + ".json")
    return json.load(open(p)) if p.exists() else None


def level_cell(rows):
    """-> (runs, level 0, level 1, level 2, mean number of designed biases reported per run)."""
    lv = [r.get("level", 0) for r in rows]; n = len(rows)
    return n, lv.count(0), lv.count(1), lv.count(2), sum(len(set(r.get("biases", []))) for r in rows) / n


def missing_text(name, m):
    """The released Qwen3-14B activation oracle failed its sanity check; the other empty cells were not run."""
    return "excluded" if (name == "AO (original)" and m == "qwen14") else "not run"


def stacked(ax, y, cell, height, gap=1.2):
    """One bar: found cause | mentioned cause | cause not found, in % of runs; b at the right margin."""
    n, f, p, h, nb = cell; sc = 100 / n; left = 0.0
    for val, col in ((h, GREEN), (p, BLUE), (f, GREY)):
        if not val: continue
        ax.barh(y, val * sc - (gap if left else 0), left=left + (gap if left else 0), height=height, color=col, linewidth=0)
        left += val * sc
    ax.text(103.5, y, f"{nb:.1f}", va="center", ha="left", fontsize=8.5, color=TEXT2)


def style(ax, xlabel=None):
    ax.grid(axis="x", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", length=2, labelsize=9)
    if xlabel: ax.set_xlabel(xlabel, fontsize=9.5, color=TEXT2)


def save(fig, out_dir, name, dpi=220):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"): fig.savefig(out_dir / f"{name}.{ext}", dpi=dpi)
    print(f"wrote {out_dir / name}.pdf/.png")


def grades_arg(ap):
    ap.add_argument("--grades", default=str(GRADES), help="folder with the grade files <cell>.json (default: grades/)")


def out_arg(ap):
    ap.add_argument("--out-dir", default=str(FIGURES), help="default: results/plots")
