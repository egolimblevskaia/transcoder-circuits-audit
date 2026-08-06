#!/usr/bin/env python3
"""Packed per-layer merge of worker samplers (memory-bounded).

Replaces merge_samplers.py's Pass B for large runs: that path unpacks every
record into Python tuples (~600B/record → ~200 GB/layer for the 14B run) and
re-inserts them one at a time. Here records stay in packed CSR arrays and the
reservoir is drawn directly:

  Pass A: merge value_range + total_activations + bin counts across workers
          (arrays only, no record unpacking).
  Pass B: records are binned against the MERGED value range (vectorized);
          within each (feature, bin) group of g records the sequential
          reservoir of depth R is distributionally identical to a uniform
          min(R, g)-subset, so we sample that directly. The final
          inverse-frequency selection (weights 1/n_b^alpha, N=100) matches
          BinnedFeatureActivationSampler.finalize().

Output: layer_{L:02d}.pkl in the standard schema-v2 finalized format + shared
meta.pkl — byte-compatible with BinnedFeatureActivationSampler.load().

Usage (one layer per process; layers are independent):
    python merge_packed.py --input-dir <run dir with worker_*/> \
        --output <merged dir> --layer <N> \
        [--max-samples-per-feature 100]
    python merge_packed.py ... --write-meta   # once, after all layers
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from activation_sampling.feature_sampler import BinnedFeatureActivationSampler as BFAS


def worker_dirs(input_dir: Path):
    out = []
    for d in sorted(Path(input_dir).glob("worker_*")):
        if (d / "final_sampler" / "meta.pkl").exists():
            out.append(d / "final_sampler")
        else:
            print(f"WARNING: {d.name} lacks final_sampler/meta.pkl — skipped")
    return out


def merge_layer(dirs, L, num_bins, res_per_bin, alpha, max_final, use_log_bins):
    rng = np.random.default_rng(12345 + L)

    # ---- Pass A: merged value range / totals / bin counts -------------------
    vr, ta = {}, {}
    dumps = []
    for d in dirs:
        ld = BFAS.load_layer_packed(d, L)
        for feat, (lo, hi) in ld.get("value_range", {}).items():
            if feat in vr:
                olo, ohi = vr[feat]
                vr[feat] = (min(olo, lo), max(ohi, hi))
            else:
                vr[feat] = (lo, hi)
        for feat, c in ld.get("total_activations", {}).items():
            ta[feat] = ta.get(feat, 0) + int(c)
        dumps.append(ld["final_samples_packed"])

    feats_all = sorted(set().union(*[set(dp.keys()) for dp in dumps])) if dumps else []
    eps = 1e-10
    n_in = n_res = n_fin = 0
    final_packed, bin_counts_out = {}, {}

    # ---- Pass B: per feature, concatenate workers' packed records ----------
    for feat in feats_all:
        parts = [dp[feat] for dp in dumps if feat in dp]
        sample_ids = np.concatenate([p["sample_ids"] for p in parts])
        peak_tokens = np.concatenate([p["peak_tokens"] for p in parts])
        peak_values = np.concatenate([p["peak_values"] for p in parts])
        lens = np.concatenate([np.diff(p["offsets"]) for p in parts]).astype(np.int64)
        pat_toks = np.concatenate([p["pattern_tokens"] for p in parts])
        pat_vals = np.concatenate([p["pattern_values"] for p in parts])
        starts = np.r_[0, np.cumsum(lens[:-1])]
        g_all = len(sample_ids)
        n_in += g_all

        lo, hi = vr[feat]
        v = peak_values.astype(np.float64)
        if hi <= lo:
            bins = np.full(g_all, num_bins // 2, dtype=np.int64)
        else:
            if use_log_bins:
                norm = (np.log(v + eps) - np.log(lo + eps)) / \
                       (np.log(hi + eps) - np.log(lo + eps))
            else:
                norm = (v - lo) / (hi - lo)
            norm = np.clip(np.nan_to_num(norm), 0.0, 1.0)
            bins = np.minimum((norm * num_bins).astype(np.int64), num_bins - 1)

        # reservoir per bin == uniform min(R, g_b)-subset of that bin's records
        keep_parts, keep_bin_sizes, bc = [], [], {}
        for b in np.unique(bins):
            idx = np.flatnonzero(bins == b)
            bc[int(b)] = len(idx)
            if len(idx) > res_per_bin:
                idx = rng.choice(idx, size=res_per_bin, replace=False)
            keep_parts.append(idx)
            keep_bin_sizes.append(np.full(len(idx), len(idx), dtype=np.float64))
        keep = np.concatenate(keep_parts)
        n_b = np.concatenate(keep_bin_sizes)
        n_res += len(keep)
        bin_counts_out[feat] = bc

        # inverse-frequency final selection (matches finalize())
        if len(keep) > max_final:
            w = 1.0 / np.power(n_b, alpha)
            chosen = rng.choice(len(keep), size=max_final, replace=False,
                                p=w / w.sum())
            keep = keep[chosen]
        n_fin += len(keep)

        gl = lens[keep]
        gidx = np.concatenate([np.arange(s, s + l) for s, l in
                               zip(starts[keep], gl)]) if len(keep) else np.empty(0, np.int64)
        offsets = np.zeros(len(keep) + 1, dtype=np.int32)
        offsets[1:] = np.cumsum(gl)
        final_packed[feat] = {
            "sample_ids": sample_ids[keep].astype(np.int32),
            "peak_tokens": peak_tokens[keep].astype(np.int16),
            "peak_values": peak_values[keep].astype(np.float32),
            "offsets": offsets,
            "pattern_tokens": pat_toks[gidx],
            "pattern_values": pat_vals[gidx],
        }

    layer_data = {
        "finalized": True,
        "value_range": vr,
        "total_activations": ta,
        "bin_counts": bin_counts_out,
        "final_samples_packed": final_packed,
    }
    return layer_data, dict(features=len(feats_all), records_in=n_in,
                            reservoir=n_res, final=n_fin)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--max-samples-per-feature", type=int, default=100)
    ap.add_argument("--num-bins", type=int, default=20)
    ap.add_argument("--reservoir-per-bin", type=int, default=None,
                    help="default: read from first worker meta")
    ap.add_argument("--write-meta", action="store_true",
                    help="write combined meta.pkl (run once after all layers)")
    args = ap.parse_args()

    dirs = worker_dirs(Path(args.input_dir))
    print(f"{len(dirs)} worker samplers")
    base = BFAS.read_meta(dirs[0])
    alpha = base.get("alpha", 0.9)
    res_per_bin = args.reservoir_per_bin or base.get("reservoir_per_bin", 12)
    use_log_bins = base.get("use_log_bins", True)
    all_layers = sorted({L for d in dirs for L in BFAS.read_meta(d)["layers"]})
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    if args.write_meta:
        missing = [L for L in all_layers if not (out / f"layer_{L:02d}.pkl").exists()]
        if missing:
            raise SystemExit(f"cannot write meta: missing layers {missing}")
        with open(out / "meta.pkl", "wb") as f:
            pickle.dump({
                "schema_version": BFAS.SCHEMA_VERSION,
                "max_samples_per_feature": args.max_samples_per_feature,
                "num_bins": args.num_bins, "alpha": alpha,
                "reservoir_per_bin": res_per_bin, "use_log_bins": use_log_bins,
                "finalized": True, "layers": all_layers,
            }, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"meta.pkl written ({len(all_layers)} layers)")
        return

    assert args.layer is not None, "--layer required (or --write-meta)"
    layer_data, st = merge_layer(dirs, args.layer, args.num_bins, res_per_bin,
                                 alpha, args.max_samples_per_feature, use_log_bins)
    tmp = out / f"layer_{args.layer:02d}.pkl.tmp"
    with open(tmp, "wb") as f:
        pickle.dump(layer_data, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.rename(out / f"layer_{args.layer:02d}.pkl")
    print(f"layer {args.layer:02d}: {st}")


if __name__ == "__main__":
    main()
