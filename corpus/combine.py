#!/usr/bin/env python3
"""Combine per-source shards into the final shuffled dataset + share report.

Loads every shard dir under --shards-dir, concatenates, shuffles (seed), saves a
single HF dataset with columns messages/format/label, and writes metadata.json with
the actual post-tokenization token counts and percentage per source.

Usage (CPU-only):
    python -m corpus.combine \
        --shards-dir data/corpora/_shards/safetymix-v1.1 \
        --out data/corpora/safetymix-v1.1
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repository root
from corpus.common import setup_hf_env, SEQ_LEN, REFERENCE_MODEL as DEFAULT_MODEL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards-dir", required=True, help="dir containing per-source shard subdirs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    setup_hf_env()
    from datasets import load_from_disk, concatenate_datasets

    shards_dir = Path(args.shards_dir)
    shard_dirs = sorted(d for d in shards_dir.iterdir()
                        if (d / "dataset_info.json").exists())
    if not shard_dirs:
        raise SystemExit(f"No shards found under {shards_dir}")

    parts, per_source = [], {}
    for d in shard_dirs:
        ds = load_from_disk(str(d))
        parts.append(ds)
        meta = {}
        mp = d / "meta.json"
        if mp.exists():
            meta = json.loads(mp.read_text())
        per_source[d.name] = {
            "num_seqs": len(ds),
            "total_tokens": meta.get("total_tokens"),
            "label_counts": meta.get("label_counts", {}),
        }
        print(f"  loaded {d.name}: {len(ds)} seqs, {meta.get('total_tokens', '?')} tokens")

    combined = concatenate_datasets(parts).shuffle(seed=args.seed)
    print(f"Combined: {len(combined)} seqs; saving to {args.out}")
    combined.save_to_disk(args.out)

    total_tokens = sum(v["total_tokens"] or 0 for v in per_source.values())
    for name, v in per_source.items():
        tt = v["total_tokens"] or 0
        v["pct"] = round(100 * tt / total_tokens, 2) if total_tokens else None

    metadata = {
        "name": Path(args.out).name,
        "model": args.model,
        "tokenizer": args.model,
        "seq_len": SEQ_LEN,
        "total_samples": len(combined),
        "total_tokens": total_tokens,
        "seed": args.seed,
        "sources": per_source,
        "columns": ["text", "format", "label"],
    }
    with open(Path(args.out) / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n=== SHARE REPORT ===")
    print(f"total: {len(combined)} seqs, {total_tokens/1e6:.1f}M tokens")
    for name, v in per_source.items():
        print(f"  {name:20s} {v['num_seqs']:>8} seqs  "
              f"{(v['total_tokens'] or 0)/1e6:>7.1f}M  {v['pct']}%")


if __name__ == "__main__":
    main()
