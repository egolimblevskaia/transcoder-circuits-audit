#!/usr/bin/env python3
"""One-time preprocessing: convert sampler data into the frontend's native binary format.

Memory-frugal by construction:
  - uses activation_sampling.feature_sampler (per-layer sampler dirs supported)
  - loads ONLY the graph's features, one layer at a time (load_layer_packed),
    instead of unpacking the whole sampler (~100+ GB for qwen) into RAM
  - tokenizes with add_special_tokens=False to match the sampling worker

Produces:
  feature_files/index.json.gz   — per-layer byte offsets
  feature_files/layer_N.bin     — packed feature data (4-byte length + zlib JSON)

Usage:
  python scripts/preprocess_features.py <graph.pt> \
      --sampler <merged_sampler dir> --corpus <dataset> --model <tokenizer dir> \
      --output <feature_files dir> --graph-files-dir <graph_files dir>
"""

import argparse
import gzip
import json
import os
import struct
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from activation_sampling.feature_sampler import BinnedFeatureActivationSampler


def cantor_unpair(z):
    w = int((np.sqrt(8 * z + 1) - 1) / 2)
    t = (w * w + w) // 2
    y = z - t
    x = w - y
    return int(x), int(y)


def render_row_text(row, tokenizer):
    """Reproduce the exact string the sampling worker tokenized for one row.

    Returns (text, used_chat_template).

    - "text" column (legacy plain-text corpora): use it verbatim. The worker
      tokenized it with default add_special_tokens=True (BOS prepended), so the
      caller must ALSO tokenize with add_special_tokens=True.
    - "messages" column (chat corpora, e.g. safetymix): render with the chat
      template exactly as the worker did:
        apply_chat_template(json.loads(messages), tokenize=False,
                            add_generation_prompt=False)
      The template supplies <bos> itself, so the caller must tokenize with
      add_special_tokens=False (else double-BOS shifts every position by one).
    """
    if "text" in row and row["text"] is not None:
        return row["text"], False
    msgs = row["messages"]
    if isinstance(msgs, str):
        msgs = json.loads(msgs)
    text = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=False
    )
    return text, True


def build_feature_json(records, corpus, tokenizer, context_window=50):
    """Build the frontend JSON structure for a single feature.

    records: list of (sample_idx, peak_token_idx, peak_value, (ptoks, pvals))
    """
    if not records:
        return None

    samples_sorted = sorted(records, key=lambda x: x[2], reverse=True)
    n = len(samples_sorted)
    third = max(1, n // 3)
    quantile_groups = [
        ("Top", samples_sorted[:third]),
        ("Medium", samples_sorted[third: 2 * third]),
        ("Low", samples_sorted[2 * third:]),
    ]

    act_values = [s[2] for s in samples_sorted]

    examples_quantiles = []
    for quantile_name, q_samples in quantile_groups:
        q_examples = []
        for sample_idx, peak_token_idx, peak_value, pattern in q_samples:
            try:
                text, used_chat = render_row_text(corpus[int(sample_idx)], tokenizer)
            except (IndexError, KeyError):
                continue

            encoded = tokenizer(
                text, truncation=True, max_length=512,
                return_attention_mask=False,
                add_special_tokens=not used_chat,
            )
            token_ids = encoded["input_ids"]

            pattern_tokens, pattern_values = pattern
            act_map = {}
            for pos, val in zip(pattern_tokens.tolist(), pattern_values.tolist()):
                if 0 <= pos < len(token_ids):
                    act_map[pos] = float(val)

            peak_pos = min(int(peak_token_idx), len(token_ids) - 1)
            start = max(0, peak_pos - context_window)
            end = min(len(token_ids), peak_pos + context_window + 1)

            window_tokens = [tokenizer.decode([tid]) for tid in token_ids[start:end]]
            window_acts = [act_map.get(pos, 0.0) for pos in range(start, end)]

            q_examples.append(
                {
                    "tokens": window_tokens,
                    "tokens_acts_list": window_acts,
                    "train_token_ind": peak_pos - start,
                    "is_repeated_datapoint": False,
                }
            )

        if q_examples:
            examples_quantiles.append(
                {"quantile_name": quantile_name, "examples": q_examples}
            )

    return {
        "examples_quantiles": examples_quantiles,
        "act_min": float(min(act_values)),
        "act_max": float(max(act_values)),
    }


def pack_feature(feature_json):
    json_bytes = json.dumps(feature_json, separators=(",", ":")).encode("utf-8")
    compressed = zlib.compress(json_bytes)
    header = struct.pack("<I", len(compressed))
    return header + compressed


def load_layer_feature_records(sampler_dir, layer, wanted_feats):
    """Unpack ONLY `wanted_feats` from one layer of a per-layer sampler dir."""
    ld = BinnedFeatureActivationSampler.load_layer_packed(sampler_dir, layer)
    out = {}
    if ld.get("finalized") and "final_samples_packed" in ld:
        packed_map = ld["final_samples_packed"]
        for feat in wanted_feats:
            if feat in packed_map:
                out[feat] = BinnedFeatureActivationSampler._unpack_records(packed_map[feat])
    else:
        for feat in wanted_feats:
            bins = ld.get("binned_samples_packed", {}).get(feat)
            if bins:
                recs = []
                for packed in bins.values():
                    recs.extend(BinnedFeatureActivationSampler._unpack_records(packed))
                out[feat] = recs
    return out


def main():
    parser = argparse.ArgumentParser(description="Preprocess sampler features into binary format")
    parser.add_argument("graph_path", help="Path to graph .pt file")
    parser.add_argument("--sampler", required=True, help="Path to sampler (per-layer dir or legacy pickle)")
    parser.add_argument("--corpus", required=True, help="Path to corpus (load_from_disk)")
    parser.add_argument("--model", required=True, help="Model path (for tokenizer)")
    parser.add_argument("--output", default="./feature_files")
    parser.add_argument("--graph-files-dir", default="./graph_files")
    parser.add_argument("--slug", default=None)
    parser.add_argument("--context-window", type=int, default=50)
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    slug = args.slug or Path(args.graph_path).stem

    # --- Step 1: create graph files and extract the pruned graph's feature list ---
    t0 = time.time()
    print(f"[1/4] Creating graph files for {slug}...")
    from circuit_tracer.utils import create_graph_files

    create_graph_files(
        graph_or_path=args.graph_path,
        slug=slug,
        output_path=args.graph_files_dir,
        scan="/local",
        node_threshold=0.8,
        edge_threshold=0.98,
    )
    with open(os.path.join(args.graph_files_dir, f"{slug}.json")) as f:
        graph_json = json.load(f)

    feature_pairs = {}
    for node in graph_json["nodes"]:
        if node.get("feature_type") == "cross layer transcoder":
            fi = node["feature"]
            layer, feat_idx = cantor_unpair(fi)
            feature_pairs[fi] = (layer, feat_idx)
    print(f"     {len(feature_pairs)} feature nodes in pruned graph ({time.time()-t0:.1f}s)")

    # --- Step 2/3: corpus + tokenizer ---
    t2 = time.time()
    print("[2/4] Loading corpus and tokenizer...")
    import datasets
    from transformers import AutoTokenizer

    corpus = datasets.load_from_disk(args.corpus)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    print(f"     {len(corpus)} corpus samples ({time.time()-t2:.1f}s)")

    sampler_path = Path(args.sampler)
    per_layer_dir = sampler_path.is_dir() and (sampler_path / "meta.pkl").exists()
    legacy_sampler = None
    if not per_layer_dir:
        print(f"[3/4] Loading legacy single-file sampler {sampler_path} (may be large)...")
        legacy_sampler = BinnedFeatureActivationSampler.load(sampler_path)
    else:
        print(f"[3/4] Per-layer sampler dir detected: {sampler_path} (selective loading)")

    # --- Step 4: build binary feature files, one layer at a time (INCREMENTAL:
    # existing features are kept as-is; only the new graph's missing features
    # are computed and merged in; untouched layers are left alone) ---
    t3 = time.time()
    print("[4/4] Building binary feature files (incremental)...")

    features_by_layer = defaultdict(dict)
    for fi, (layer, feat_idx) in feature_pairs.items():
        features_by_layer[layer][feat_idx] = fi

    index_path = output_dir / "index.json.gz"
    existing_index = {}
    if index_path.exists():
        with gzip.open(index_path, "rb") as f:
            existing_index = json.loads(f.read().decode("utf-8"))
        print(f"     Found existing index ({len(existing_index)} layers) — extending it")

    def read_existing_layer(layer):
        """Return {feat_idx: packed_bytes} from an existing layer bin."""
        entry = existing_index.get(str(layer))
        if not entry:
            return {}
        p = output_dir / entry["filename"]
        if not p.exists():
            return {}
        data = p.read_bytes()
        offs = entry["offsets"]
        return {f: data[offs[f]:offs[f + 1]]
                for f in range(len(offs) - 1) if offs[f + 1] > offs[f]}

    index_data = dict(existing_index)  # untouched layers carried over verbatim
    features_new = features_reused = features_missing = 0

    for layer in sorted(features_by_layer.keys()):
        feats = features_by_layer[layer]
        packed_map = read_existing_layer(layer)
        new_feats = [f for f in feats if f not in packed_map]
        features_reused += len(feats) - len(new_feats)

        if not new_feats and str(layer) in index_data:
            print(f"     Layer {layer}: all {len(feats)} features already present, skipping",
                  flush=True)
            continue

        if new_feats:
            if per_layer_dir:
                layer_records = load_layer_feature_records(sampler_path, layer, set(new_feats))
            else:
                layer_records = {f: legacy_sampler.get_feature_samples(layer, f)
                                 for f in new_feats}
            for feat_idx in new_feats:
                records = layer_records.get(feat_idx)
                fj = build_feature_json(records, corpus, tokenizer,
                                        args.context_window) if records else None
                if fj is None:
                    features_missing += 1
                    continue
                packed_map[feat_idx] = pack_feature(fj)
                features_new += 1

        # rewrite this layer's bin with the union (old + new), offsets rebuilt
        max_feat = max(packed_map.keys()) if packed_map else 0
        bin_filename = f"layer_{layer}.bin"
        offsets = [0] * (max_feat + 2)
        current_offset = 0
        with open(output_dir / bin_filename, "wb") as bf:
            for feat_idx in range(max_feat + 1):
                offsets[feat_idx] = current_offset
                blob = packed_map.get(feat_idx)
                if blob is None:
                    continue
                bf.write(blob)
                current_offset += len(blob)
            offsets[max_feat + 1] = current_offset

        index_data[str(layer)] = {"filename": bin_filename, "offsets": offsets}
        print(f"     Layer {layer}: +{len(new_feats)} new / {len(packed_map)} total features",
              flush=True)

    with gzip.open(index_path, "wb") as f:
        f.write(json.dumps(index_data, separators=(",", ":")).encode("utf-8"))

    print(f"\nDone: {features_new} new packed, {features_reused} reused, "
          f"{features_missing} missing from sampler")
    print(f"Total: {time.time()-t0:.1f}s   Output: {output_dir}/")


if __name__ == "__main__":
    main()
