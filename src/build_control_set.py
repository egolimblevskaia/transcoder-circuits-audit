#!/usr/bin/env python3
"""Random-feature control set for feature-page claims.

Draws features uniformly at random from the model's transcoder dictionary — no
graph, position or recruitment information involved — and dumps their
top-activating sampler examples as text, so any statistic computed on a recruited
feature set can be compared against an arbitrary-feature baseline.

Usage:
    PYTHONPATH=. python src/build_control_set.py \
        --sampler data/samplers/sampling_gemma_safetymix_397198/merged_sampler \
        --corpus data/corpora/gemma-3-4b-safetymix-v1 \
        --tokenizer google/gemma-3-4b-it \
        --n-layers 34 --per-layer 4 --dict-width 16384 --seed 7 \
        --out results/control_random_gemma.json
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("CIRCUITS_AUDIT_ROOT",
                           Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))

from activation_sampling.scripts.preprocess_features import (  # noqa: E402
    build_feature_json, load_layer_feature_records)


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
    corpus = datasets.load_from_disk(str(ROOT / a.corpus))
    tok = AutoTokenizer.from_pretrained(a.tokenizer)

    rng = random.Random(a.seed)
    out, t0 = {}, time.time()
    for layer in range(a.n_layers):
        want = {rng.randrange(a.dict_width) for _ in range(a.per_layer)}
        recs = load_layer_feature_records(str(ROOT / a.sampler), layer, want)
        for f in sorted(want):
            r = recs.get(f)
            if not r:
                continue
            fj = build_feature_json(r, corpus, tok)
            if not fj or not fj["examples_quantiles"]:
                continue
            text = "\n".join(
                "".join(e["tokens"])
                for q in fj["examples_quantiles"] for e in q["examples"])
            out[f"L{layer}/f{f}"] = {
                "n_examples": sum(len(q["examples"])
                                  for q in fj["examples_quantiles"]),
                "act_range": [fj["act_min"], fj["act_max"]],
                "text": text}
        print(f"  layer {layer}: {len(out)} control features so far", flush=True)

    dest = ROOT / a.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out))
    print(f"wrote {dest} — {len(out)} random control features "
          f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
