#!/usr/bin/env python3
"""Convert a legacy single-file v2 sampler pickle into the per-layer directory
format (meta.pkl + layer_NN.pkl), WITHOUT unpacking records.

The single-file format stores every (layer, feature) in one pickle; loading it
via BinnedFeatureActivationSampler.load() unpacks all records into Python
objects (huge RAM). This tool instead unpickles the raw dict once (arrays stay
CSR-packed, ~pickle size in RAM) and re-groups the packed arrays by layer, so
downstream tools can selectively load one layer at a time.

Usage:
  python scripts/convert_sampler_to_perlayer.py <in.pkl> <out_dir>
"""

import pickle
import sys
from collections import defaultdict
from pathlib import Path


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    in_path = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading raw dict from {in_path} (packed; ~pickle size in RAM)...", flush=True)
    with open(in_path, "rb") as f:
        data = pickle.load(f)

    version = data.get("schema_version", 1)
    if version != 2:
        raise ValueError(f"Expected schema_version=2, got {version}")
    finalized = bool(data.get("finalized", "final_samples_packed" in data))
    print(f"  schema v{version}, finalized={finalized}", flush=True)

    record_key = "final_samples_packed" if finalized else "binned_samples_packed"
    records = data[record_key]  # {(layer,feat): packed}  or {(layer,feat): {bin: packed}}
    value_range = data.get("value_range", {})
    total_activations = data.get("total_activations", {})
    bin_counts = data.get("bin_counts", {})

    # Regroup every per-(layer,feature) structure by layer — arrays stay packed.
    rec_by_layer = defaultdict(dict)
    for (layer, feat), v in records.items():
        rec_by_layer[layer][feat] = v
    vr_by_layer = defaultdict(dict)
    for (layer, feat), v in value_range.items():
        vr_by_layer[layer][feat] = v
    ta_by_layer = defaultdict(dict)
    for (layer, feat), v in total_activations.items():
        ta_by_layer[layer][feat] = int(v)
    bc_by_layer = defaultdict(dict)
    for (layer, feat), counts in bin_counts.items():
        bc_by_layer[layer][feat] = dict(counts)

    layers = sorted(set(rec_by_layer) | set(vr_by_layer) | set(ta_by_layer) | set(bc_by_layer))
    print(f"  {len(layers)} layers, {len(records)} features total", flush=True)

    meta = {
        "schema_version": 2,
        "max_samples_per_feature": data["max_samples_per_feature"],
        "num_bins": data["num_bins"],
        "alpha": data.get("alpha", 0.9),
        "reservoir_per_bin": data.get("reservoir_per_bin", 30),
        "use_log_bins": data["use_log_bins"],
        "finalized": finalized,
        "layers": layers,
    }
    with open(out_dir / "meta.pkl", "wb") as f:
        pickle.dump(meta, f, protocol=pickle.HIGHEST_PROTOCOL)

    for layer in layers:
        layer_data = {
            "finalized": finalized,
            "value_range": vr_by_layer.get(layer, {}),
            "total_activations": ta_by_layer.get(layer, {}),
            "bin_counts": bc_by_layer.get(layer, {}),
        }
        key = "final_samples_packed" if finalized else "binned_samples_packed"
        layer_data[key] = rec_by_layer.get(layer, {})
        with open(out_dir / f"layer_{layer:02d}.pkl", "wb") as f:
            pickle.dump(layer_data, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  wrote layer_{layer:02d}.pkl ({len(rec_by_layer.get(layer, {}))} features)", flush=True)

    print(f"Done -> {out_dir}")


if __name__ == "__main__":
    main()
