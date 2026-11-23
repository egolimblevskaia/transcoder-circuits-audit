#!/usr/bin/env python3
"""Qualitative sanity check of a merged sampler: do features look interpretable?

For N random features (spread over layers, requiring a reasonably filled
reservoir), take the top-k records by peak value plus a couple of mid-range
ones, map sample_idx back to the dataset row, re-tokenize exactly as the
worker did, and print the peak token in context with activation values.

A healthy feature shows a consistent trigger (same token, morpheme, or theme)
across its top examples. Pad tokens, unrelated random tokens or peaks on
position 0 would indicate a pipeline bug.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from sampling.feature_sampler import BinnedFeatureActivationSampler as BFAS
from sampling.chat_templating import render


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", required=True, help="HF id of the sampled base model (its tokenizer decodes the examples)")
    ap.add_argument("--n-features", type=int, default=12)
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--mid-k", type=int, default=2)
    ap.add_argument("--context", type=int, default=12)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--min-records", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from datasets import load_from_disk
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "right"
    ds = load_from_disk(args.dataset)
    rng = np.random.default_rng(args.seed)

    meta = BFAS.read_meta(Path(args.merged))
    layers = meta["layers"]
    pick_layers = rng.choice(layers, size=args.n_features, replace=True)

    tok_cache = {}

    def tokens_for(sample_idx):
        if sample_idx not in tok_cache:
            text = render(ds[int(sample_idx)]["messages"], tok)
            ids = tok(text, truncation=True, max_length=args.max_length,
                      add_special_tokens=False)["input_ids"]
            tok_cache[sample_idx] = tok.convert_ids_to_tokens(ids)
        return tok_cache[sample_idx]

    def show(rec_i, packed, label):
        s, e = int(packed["offsets"][rec_i]), int(packed["offsets"][rec_i + 1])
        sample_idx = int(packed["sample_ids"][rec_i])
        peak_pos = int(packed["peak_tokens"][rec_i])
        peak_val = float(packed["peak_values"][rec_i])
        ptoks = packed["pattern_tokens"][s:e]
        pvals = packed["pattern_values"][s:e]
        toks = tokens_for(sample_idx)
        lo = max(0, peak_pos - args.context)
        hi = min(len(toks), peak_pos + args.context + 1)
        act = {int(t): float(v) for t, v in zip(ptoks, pvals)}
        parts = []
        for i in range(lo, hi):
            t = toks[i].replace("Ġ", " ").replace("Ċ", "\\n")
            if i == peak_pos:
                parts.append(f"[[{t}|{peak_val:.1f}]]")
            elif i in act and act[i] > 0.3 * peak_val:
                parts.append(f"[{t}|{act[i]:.1f}]")
            else:
                parts.append(t)
        fmt = ds[int(sample_idx)]["format"]
        print(f"    {label} peak={peak_val:6.1f} pos={peak_pos:3d} "
              f"row={sample_idx} ({fmt}): {''.join(parts)}")

    shown = 0
    for L in pick_layers:
        ld = BFAS.load_layer_packed(Path(args.merged), int(L))
        fp = ld["final_samples_packed"]
        feats = [f for f, p in fp.items() if len(p["sample_ids"]) >= args.min_records]
        if not feats:
            continue
        feat = int(rng.choice(feats))
        packed = fp[feat]
        pv = packed["peak_values"]
        order = np.argsort(pv)[::-1]
        print(f"\n=== layer {L} feature {feat} "
              f"({len(pv)} records, peak range {pv.min():.2f}..{pv.max():.2f}) ===")
        for r in order[: args.top_k]:
            show(int(r), packed, "TOP")
        mid = order[len(order) // 2: len(order) // 2 + args.mid_k]
        for r in mid:
            show(int(r), packed, "MID")
        shown += 1
        del ld

    print(f"\nInspected {shown} features.")


if __name__ == "__main__":
    main()
