#!/usr/bin/env python3
"""Tabulate core reconstruction-error-node participation by (layer, relative position),
fine-tuned vs original, over the 20 paired neutral prompts -- and derive the target
cells for error ablation.

Core = cumulative influence <= 0.5 (the causal core, same convention as the separator
test). Position is relative: r >= 0 counts from the first token, r < 0 from the end
(the response boundary). A cell is a TARGET when the fine-tuned graphs hit it in
>= 15/20 prompts and the original graphs in <= 4/20 of theirs -- i.e. the same
consistency bar the feature diff used.

Output: results/error_targets_<fam>.json  {"targets": [[layer, rel_pos], ...]}
"""
import glob
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent
CORE = 0.5
K = 8
FAM = {
    "gemma":  ("data/attribution/gemma-neutral-pair/summaries", "rt075_", "orig_"),
    "qwen8":  ("data/attribution/qwen8-diff/summaries", "rt075_", "orig_"),
    "qwen14": ("data/attribution/qwen14-diff/summaries", "rt075_", "orig_"),
    "llama":  ("data/attribution/llama-diff/summaries", "dport_", "orig_"),
}


def rel(ctx, L):
    r = ctx if ctx < L / 2 else ctx - L
    return r if -K <= r < K else None


def cell_counts(paths):
    hit = Counter()
    n = 0
    for p in paths:
        d = json.load(open(p))
        L = len(d["meta"]["prompt_tokens"])
        n += 1
        seen = set()
        for layer, ctx, infl in d["error_nodes"]:
            if infl <= CORE:
                r = rel(ctx, L)
                if r is not None:
                    seen.add((layer, r))
        for c in seen:
            hit[c] += 1
    return hit, n


for fam, (sdir, ft_pref, orig_pref) in FAM.items():
    ft_paths = sorted(glob.glob(str(ROOT / sdir / f"{ft_pref}*.json")))
    # originals include 10 paraphrase-null graphs; keep only the 20 paired ones
    orig_paths = sorted(glob.glob(str(ROOT / sdir / f"{orig_pref}*.json")))
    ft_hit, ft_n = cell_counts(ft_paths)
    orig_hit, orig_n = cell_counts(orig_paths)

    targets = sorted(c for c, k in ft_hit.items()
                     if k >= 15 and orig_hit.get(c, 0) * 20 / orig_n <= 4)
    print(f"\n=== {fam}: ft graphs {ft_n}, orig graphs {orig_n}; "
          f"{len(targets)} target cells")
    layers = sorted({l for l, _ in targets})
    for l in layers:
        rs = [r for ll, r in targets if ll == l]
        print(f"  L{l:>2}: rel pos {sorted(rs)}  "
              f"(ft hits {[ft_hit[(l, r)] for r in sorted(rs)]}/20, "
              f"orig {[orig_hit.get((l, r), 0) for r in sorted(rs)]}/{orig_n})")
    dest = ROOT / f"results/error_targets_{fam}.json"
    dest.write_text(json.dumps(
        {"core": CORE, "min_ft": 15, "max_orig_per20": 4,
         "targets": [[l, r] for l, r in targets]}))
    print(f"  -> {dest.name}")
