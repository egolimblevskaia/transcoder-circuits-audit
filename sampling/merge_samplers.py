#!/usr/bin/env python3
"""Merge per-worker BinnedFeatureActivationSampler outputs into one sampler.

Per-layer STREAMING merge — processes one layer at a time across all workers AND
writes each merged layer to disk immediately, so peak memory is ~one layer's
reservoir (never the whole-model reservoir nor the whole-model final set). This
is what makes wide-transcoder models (e.g. Qwen-3-8B, ~5.8M features) mergeable.

Each worker output is a per-layer directory (meta.pkl + layer_{L:02d}.pkl),
written by BinnedFeatureActivationSampler.save() — either a finished
final_sampler/ or a partial sampler_checkpoint/. For each layer L:
  Pass A: read layer L's packed dump from every worker; merge value_range and
          total_activations (no record unpacking).
  Pass B: re-insert layer L's records into a fresh per-layer reservoir sampler,
          finalize(free_bins=True), and write that merged layer file out.
A combined meta.pkl (all layers) is written at the end.

Usage:
    python sampling/merge_samplers.py --input-dir /path/to/run/ \
        --output /path/to/merged_sampler/ --max-samples-per-feature 100
"""

import argparse
import gc
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sampling.feature_sampler import BinnedFeatureActivationSampler  # noqa: E402


def find_worker_sampler_dirs(input_dir: Path) -> List[Path]:
    """Return each worker's sampler dir (prefer final_sampler/, else sampler_checkpoint/)."""
    dirs = []
    for d in sorted(input_dir.glob("worker_*")):
        final = d / "final_sampler"
        ckpt = d / "sampler_checkpoint"
        if (final / "meta.pkl").exists():
            dirs.append(final)
        elif (ckpt / "meta.pkl").exists():
            print(f"Warning: {d.name} has no final_sampler/, using sampler_checkpoint/")
            dirs.append(ckpt)
        else:
            print(f"Warning: {d.name} has no per-layer sampler dir, skipping")
    return dirs


def iter_feature_records(layer_dump: dict):
    """Yield (feature_idx, [records]) from a per-layer dump (final or checkpoint)."""
    if layer_dump.get("finalized") and "final_samples_packed" in layer_dump:
        for feat, packed in layer_dump["final_samples_packed"].items():
            yield feat, BinnedFeatureActivationSampler._unpack_records(packed)
    else:
        for feat, bins in layer_dump.get("binned_samples_packed", {}).items():
            recs = []
            for _b, packed in bins.items():
                recs.extend(BinnedFeatureActivationSampler._unpack_records(packed))
            yield feat, recs


def _count_records(layer_dump: dict) -> int:
    n = 0
    if layer_dump.get("finalized") and "final_samples_packed" in layer_dump:
        for packed in layer_dump["final_samples_packed"].values():
            n += len(packed["sample_ids"])
    else:
        for bins in layer_dump.get("binned_samples_packed", {}).values():
            for packed in bins.values():
                n += len(packed["sample_ids"])
    return n


def merge_samplers(sampler_dirs, output_path, max_samples_per_feature=100, num_bins=20,
                   only_layer=None):
    """Merge all layers sequentially, or exactly one layer if only_layer is set.

    Layers are independent, so single-layer mode lets one process per layer parallelize
    the merge across layers (each task writes its own layer_{L}.pkl into the
    shared output dir; meta.pkl is the full layer union in both modes).
    """
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"Merging {len(sampler_dirs)} samplers (per-layer, streaming to {output_path})...")

    metas = [BinnedFeatureActivationSampler.read_meta(d) for d in sampler_dirs]
    base = metas[0]
    alpha = base.get("alpha", 0.9)
    reservoir_per_bin = base.get("reservoir_per_bin", 30)
    use_log_bins = base["use_log_bins"]
    worker_layers = [set(m["layers"]) for m in metas]
    all_layers = sorted({L for s in worker_layers for L in s})
    print(f"Layers across workers: {all_layers[0]}..{all_layers[-1]} ({len(all_layers)} total)")

    total_samples_before = samples_ingested = total_final = total_activations = 0
    features_with_samples = 0

    if only_layer is not None:
        # Array mode: caller decides which layer; process unconditionally.
        if only_layer not in all_layers:
            raise SystemExit(f"--layer {only_layer} not present in workers ({all_layers})")
        process_layers = [only_layer]
        skip_layers = set()
    else:
        process_layers = all_layers
        # Resume: skip layers already written. Re-do the highest existing layer in
        # case the previous run was killed mid-write (partial pickle).
        existing = {L for L in all_layers
                    if (output_path / f"layer_{L:02d}.pkl").exists()}
        skip_layers = {L for L in existing if L < max(existing)} if existing else set()
        if skip_layers:
            print(f"Resume: skipping {len(skip_layers)} completed layers "
                  f"(redoing layer {max(existing)} in case it was partial)")

    for L in process_layers:
        if L in skip_layers:
            print(f"  layer {L:02d}: already written, skipping", flush=True)
            continue
        present = [(d, lp) for d, lp in zip(sampler_dirs, worker_layers) if L in lp]

        # --- Pass A: merge value_range + total_activations (load each, discard) ---
        vr_layer: Dict[Tuple[int, int], Tuple[float, float]] = {}
        ta_layer: Dict[Tuple[int, int], int] = defaultdict(int)
        for d, _lp in present:
            ld = BinnedFeatureActivationSampler.load_layer_packed(d, L)
            for feat, (lo, hi) in ld.get("value_range", {}).items():
                node = (L, feat)
                if node in vr_layer:
                    olo, ohi = vr_layer[node]
                    vr_layer[node] = (min(olo, lo), max(ohi, hi))
                else:
                    vr_layer[node] = (lo, hi)
            for feat, c in ld.get("total_activations", {}).items():
                ta_layer[(L, feat)] += int(c)
            total_samples_before += _count_records(ld)
            del ld

        # --- Pass B: ingest into a fresh reservoir (RELOAD each worker, discard) ---
        # Only one worker's layer is held at a time (holding all 20 packed dumps
        # for a wide-transcoder layer OOMs, ~19 GB for qwen).
        acc = BinnedFeatureActivationSampler(
            max_samples_per_feature=max_samples_per_feature, num_bins=num_bins,
            alpha=alpha, reservoir_per_bin=reservoir_per_bin, use_log_bins=use_log_bins,
        )
        acc.value_range = dict(vr_layer)
        for d, _lp in present:
            ld = BinnedFeatureActivationSampler.load_layer_packed(d, L)
            for feat, records in iter_feature_records(ld):
                for sample_idx, peak_token_idx, peak_value, pattern in records:
                    acc._add_sample(layer=L, feature_idx=feat, sample_idx=sample_idx,
                                    peak_token_idx=peak_token_idx, peak_value=peak_value,
                                    pattern=pattern)
                    samples_ingested += 1
            del ld
            gc.collect()

        acc.finalize(free_bins=True)
        acc.value_range = dict(vr_layer)
        acc.total_activations = defaultdict(int, ta_layer)
        acc.save(output_path)  # writes output_path/layer_{L}.pkl (+ meta.pkl, rewritten below)

        n_feat = len(acc._final_samples)
        total_final += sum(len(v) for v in acc._final_samples.values())
        total_activations += int(sum(ta_layer.values()))
        features_with_samples += n_feat
        del acc
        gc.collect()
        print(f"  layer {L:02d}: {n_feat:,} features finalized and written", flush=True)

    # Correct combined meta over all layers (acc.save left only the last layer's).
    meta = {
        "schema_version": BinnedFeatureActivationSampler.SCHEMA_VERSION,
        "max_samples_per_feature": max_samples_per_feature, "num_bins": num_bins,
        "alpha": alpha, "reservoir_per_bin": reservoir_per_bin,
        "use_log_bins": use_log_bins, "finalized": True, "layers": all_layers,
    }
    with open(output_path / "meta.pkl", "wb") as f:
        pickle.dump(meta, f, protocol=pickle.HIGHEST_PROTOCOL)

    stats = {
        "num_source_samplers": len(sampler_dirs),
        "total_samples_before": total_samples_before,
        "samples_ingested": samples_ingested,
        "total_final_samples": total_final,
        "features_with_samples": features_with_samples,
        "total_activations_tracked": total_activations,
        "max_samples_per_feature": max_samples_per_feature,
        "num_bins": num_bins, "num_layers": len(process_layers),
    }
    print(f"\nSamples ingested: {samples_ingested:,}")
    print(f"Final samples: {total_final:,}  Features: {features_with_samples:,}")
    return stats


def main():
    parser = argparse.ArgumentParser(description="Merge worker samplers (per-layer, streaming)")
    parser.add_argument("--input-dir", type=str, required=True)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--max-samples-per-feature", type=int, default=100)
    parser.add_argument("--num-bins", type=int, default=20)
    parser.add_argument("--max-workers", type=int, default=None,
                        help="Merge only the first N worker shards (e.g. a PoC subset).")
    parser.add_argument("--layer", type=int, default=None,
                        help="Merge exactly this one layer (one process per layer).")
    parser.add_argument("--finalize-stats", action="store_true",
                        help="Aggregate per-layer stats files into the combined stats.json.")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_path = Path(args.output) if args.output else input_dir / "merged_sampler"

    if args.finalize_stats:
        out = Path(str(output_path))
        parts = sorted(out.parent.glob(out.name + ".stats.layer_*.json"))
        if not parts:
            print("No per-layer stats files found to aggregate.")
            sys.exit(1)
        sum_keys = ("total_samples_before", "samples_ingested", "total_final_samples",
                    "features_with_samples", "total_activations_tracked")
        agg = json.loads(parts[0].read_text())
        agg["num_layers"] = agg.get("num_layers", 1)
        for p in parts[1:]:
            s = json.loads(p.read_text())
            for k in sum_keys:
                agg[k] += s.get(k, 0)
            agg["num_layers"] += s.get("num_layers", 1)
        with open(str(output_path) + ".stats.json", "w") as f:
            json.dump(agg, f, indent=2)
        print(f"Aggregated {len(parts)} layer stats -> {output_path}.stats.json")
        print(json.dumps(agg, indent=2))
        return

    sampler_dirs = find_worker_sampler_dirs(input_dir)
    if not sampler_dirs:
        print("No per-layer sampler directories found!")
        sys.exit(1)
    if args.max_workers:
        sampler_dirs = sampler_dirs[:args.max_workers]
        print(f"Limiting to first {len(sampler_dirs)} workers (--max-workers)")

    print(f"Found {len(sampler_dirs)} sampler dirs")
    stats = merge_samplers(sampler_dirs, output_path,
                           max_samples_per_feature=args.max_samples_per_feature,
                           num_bins=args.num_bins, only_layer=args.layer)

    suffix = f".stats.layer_{args.layer:02d}.json" if args.layer is not None else ".stats.json"
    with open(Path(str(output_path) + suffix), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"Saved merged sampler + stats to {output_path}{suffix}")


if __name__ == "__main__":
    main()
