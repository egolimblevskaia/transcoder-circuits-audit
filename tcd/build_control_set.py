#!/usr/bin/env python3
"""Random-feature control set for feature-page claims.

Draws features uniformly at random from the model's transcoder dictionary — no
graph, position or recruitment information involved — and dumps their
top-activating sampler examples as text, so any statistic computed on a recruited
feature set can be compared against an arbitrary-feature baseline.

The TCD agent's search_features reports, next to every match count among the recruited
features, how often the same pattern matches these random features (advisory context).

Usage (from the repo root):
    python tcd/build_control_set.py \
        --sampler data/samplers/sampling_gemma_merged \
        --corpus data/corpora/safetymix-v1.1 \
        --tokenizer google/gemma-3-4b-it \
        --n-layers 34 --per-layer 4 --dict-width 16384 --seed 7 \
        --out results/gemma_control.json
Paper control sets (all --seed 7; features without sampler records are skipped):
  gemma-3-4b   --n-layers 34 --dict-width 16384  --per-layer 4   (136 features)
  qwen3-8b     --n-layers 36 --dict-width 163840 --per-layer 5   (175)
  qwen3-14b    --n-layers 40 --dict-width 163840 --per-layer 2   (80)
  llama-3.3-70b --n-layers 80 --dict-width 65536 --per-layer 3   (233)
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tcd.feature_page import build_feature_json, load_feature_records  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sampler", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--n-layers", type=int, required=True)
    ap.add_argument("--dict-width", type=int, required=True)
    ap.add_argument("--per-layer", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import datasets
    from transformers import AutoTokenizer
    corpus = datasets.load_from_disk(a.corpus)
    tok = AutoTokenizer.from_pretrained(a.tokenizer)

    rng = random.Random(a.seed)
    out, t0 = {}, time.time()
    for layer in range(a.n_layers):
        want = {rng.randrange(a.dict_width) for _ in range(a.per_layer)}
        recs = load_feature_records(a.sampler, layer, want)
        for f in sorted(want):
            if f not in recs:
                continue
            fj = build_feature_json(recs[f], corpus, tok)
            exs = [e for _, group in fj["groups"] for e in group]
            if not exs:
                continue
            out[f"L{layer}/f{f}"] = {
                "n_examples": len(exs),
                "act_range": [float(fj["act_min"]), float(fj["act_max"])],
                "text": "\n".join("".join(e["tokens"]) for e in exs)}
        print(f"  layer {layer}: {len(out)} control features so far", flush=True)

    dest = Path(a.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out))
    print(f"wrote {dest} — {len(out)} random control features "
          f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
