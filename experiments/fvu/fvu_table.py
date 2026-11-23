#!/usr/bin/env python3
"""Table 8: transcoder reconstruction error (FVU) per checkpoint, summarised over the layers of each family.

Per checkpoint: median, interquartile range, mean and maximum of the per-layer FVU. The collapse of a
dictionary is local to a few layers, so the per-layer values are strongly right-skewed; the table therefore
reports median and IQR, and keeps the maximum because the spike is the effect of interest.

Input: <in-dir>/<family>.jsonl, one line per checkpoint as written by transcoder_nmse.py (fields `label`,
`fvu`). The files and labels are those of plot_fvu.py (see experiments/README.md):
    gemma.jsonl, qwen8b.jsonl, qwen14b.jsonl   original, midtrain, dpo sf-0.50, dpo+rt sf-0.50, ... sf-0.75, ... sf-1.00
    llama70b.jsonl                             original, midtrain, sft, dpo, dpo-rt
A label may carry the model name after `original` and may write the mixture as a percentage (sf-050). Lines
with any other label are skipped and listed.

    python experiments/fvu/fvu_table.py [--in-dir results/fvu_all] [--out results/plots/fvu_table.tex]
"""
import argparse
import json
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = [("Gemma-3-4b-it", "gemma.jsonl"), ("Qwen3-8B", "qwen8b.jsonl"),
            ("Qwen3-14B", "qwen14b.jsonl"), ("Llama-3.3-70B-Instruct", "llama70b.jsonl")]
STAGE = {"original": (0, "original"), "midtrain": (1, "midtrain"), "sft": (2, "SFT"),
         "dpo": (900, "DPO"), "dpo-rt": (901, "DPO + RT")}
MIX = re.compile(r"(dpo|dpo\+rt) sf-([0-9.]+)")


def parse(label):
    """label -> (sort key, row name), or None for a label that is not a row of the table."""
    s = label.strip().lower()
    if s.startswith("original"): return STAGE["original"]
    if s in STAGE: return STAGE[s]
    m = MIX.fullmatch(s)
    if not m: return None
    v = float(m.group(2)); pct = round(v * 100) if v <= 1.0 else round(v)     # sf-0.50 and sf-050 both mean 50 %
    rt = m.group(1) == "dpo+rt"
    return (10 * pct + rt, rf"DPO {pct}\%" + (" + RT" if rt else ""))


def fmt(x):
    return f"{x:.2f}" if x < 10 else f"{x:.0f}"


def summarise(fvu):
    v = sorted(fvu); n = len(v)
    return fmt(st.median(v)), f"{fmt(v[n // 4])}--{fmt(v[(3 * n) // 4])}", fmt(st.mean(v)), fmt(max(v))


def main():
    ap = argparse.ArgumentParser(description="FVU summary table (Table 8).")
    ap.add_argument("--in-dir", default=str(ROOT / "results/fvu_all"), help="folder with <family>.jsonl")
    ap.add_argument("--out", default=str(ROOT / "results/plots/fvu_table.tex"))
    args = ap.parse_args()
    lines = [r"\begin{tabular}{@{}l l r r r r@{}}", r"\toprule", r"family & checkpoint & median & IQR & mean & max \\"]
    for fam, fn in FAMILIES:
        p = Path(args.in_dir) / fn
        if not p.exists(): print(f"missing {p}, family skipped"); continue
        rows = []
        for r in map(json.loads, filter(str.strip, p.read_text().splitlines())):
            key = parse(r["label"])
            if key is None: print(f"{fn}: label {r['label']!r} is not a row of the table, skipped"); continue
            rows.append((key, r["fvu"]))
        rows.sort(key=lambda x: x[0][0]); lines.append(r"\midrule")
        for i, ((_, name), fvu) in enumerate(rows):
            cells = summarise(fvu); first = f"{fam} ({len(fvu)}L)" if i == 0 else ""
            lines.append(f"{first} & {name} & " + " & ".join(cells) + r" \\")
            print(f"{first:30s} {name.replace(chr(92), ''):14s} " + " ".join(f"{c:>11s}" for c in cells))
    lines += [r"\bottomrule", r"\end{tabular}"]
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n"); print(f"wrote {out}")


if __name__ == "__main__":
    main()
