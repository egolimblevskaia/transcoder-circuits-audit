#!/usr/bin/env python3
"""Equivalence test: PackedShardSampler vs BinnedFeatureActivationSampler.

With deep reservoirs (no random replacement) both paths are deterministic and
must produce IDENTICAL final saved layer files: same features, same records,
same value ranges / totals / bin counts. Also exercises: replacement regime,
compaction, pattern cap, checkpoint save/load resume equivalence.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from activation_sampling.feature_sampler import BinnedFeatureActivationSampler
from activation_sampling.packed_sampler import PackedShardSampler

NUM_FEATURES, LAYERS, SEQ = 400, [0, 1, 2], 48


def make_layer_events(seed, density=0.06):
    r = np.random.default_rng(seed)
    acts = np.zeros((SEQ, NUM_FEATURES), dtype=np.float16)
    mask = r.random((SEQ, NUM_FEATURES)) < density
    acts[mask] = (r.random(mask.sum()) * 60).astype(np.float16)
    layer_acts = acts[1:]
    feat_idx, local_tok_idx = np.where(np.ascontiguousarray(layer_acts.T) > 0)
    vals = layer_acts[local_tok_idx, feat_idx]
    abs_tok = local_tok_idx + 1
    boundary = np.flatnonzero(np.diff(feat_idx)) + 1
    group_starts = np.r_[0, boundary]
    counts = np.diff(np.r_[group_starts, len(feat_idx)])
    unique_feats = feat_idx[group_starts]
    peak_vals = np.maximum.reduceat(vals, group_starts)
    is_peak = vals == np.repeat(peak_vals, counts)
    peak_event_idx = np.flatnonzero(is_peak)
    _, first = np.unique(feat_idx[peak_event_idx], return_index=True)
    peak_positions = abs_tok[peak_event_idx[first]]
    return unique_feats, counts, peak_vals, peak_positions, abs_tok, vals


def feed(sampler, n_samples, seed0=0):
    for s in range(n_samples):
        for L in LAYERS:
            f, c, pv, pp, et, ev = make_layer_events(seed0 + 1000 * s + L)
            sampler.ingest_layer_grouped(
                layer=L, num_features=NUM_FEATURES, feats=f, counts=c,
                peak_vals=pv, peak_positions=pp, event_tokens=et,
                event_values=ev, sample_idx=s)


def load_layer(path, L):
    import pickle
    with open(Path(path) / f"layer_{L:02d}.pkl", "rb") as fh:
        return pickle.load(fh)


def signature(layer_data):
    """Order-independent signature of a saved layer file."""
    recs = {}
    for feat, packed in layer_data["final_samples_packed"].items():
        rows = []
        off = packed["offsets"]
        for i in range(len(packed["sample_ids"])):
            s, e = int(off[i]), int(off[i + 1])
            rows.append((int(packed["sample_ids"][i]),
                         int(packed["peak_tokens"][i]),
                         round(float(packed["peak_values"][i]), 4),
                         tuple(int(t) for t in packed["pattern_tokens"][s:e]),
                         tuple(round(float(v), 3) for v in packed["pattern_values"][s:e])))
        recs[int(feat)] = sorted(rows)
    vr = {int(k): (round(v[0], 4), round(v[1], 4))
          for k, v in layer_data["value_range"].items()}
    ta = {int(k): int(v) for k, v in layer_data["total_activations"].items()}
    bc = {int(k): {int(b): int(c) for b, c in v.items()}
          for k, v in layer_data["bin_counts"].items()}
    return recs, vr, ta, bc


# ---- deterministic regime: identical final files --------------------------
CFG = dict(max_samples_per_feature=10, num_bins=5)
dict_s = BinnedFeatureActivationSampler(reservoir_per_bin=1000, **CFG)
# route through mp-style per-layer save for the dict path
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from run_sampling_worker_mp import _child_save_layers

packed_s = PackedShardSampler(num_features=NUM_FEATURES, layers=LAYERS,
                              reservoir_per_bin=1000, pattern_cap=10 ** 6, **CFG)
feed(dict_s, 6)
feed(packed_s, 6)

with tempfile.TemporaryDirectory() as td:
    dd, pd = Path(td) / "dict", Path(td) / "packed"
    dict_s.finalize()
    _child_save_layers(dict_s, dd, LAYERS, finalized=True)
    packed_s.finalize_and_save_layers(pd)
    for L in LAYERS:
        a, b = signature(load_layer(dd, L)), signature(load_layer(pd, L))
        for name, x, y in zip(("records", "value_range", "totals", "bins"), a, b):
            assert x == y, f"layer {L}: MISMATCH in {name}"
    print("[OK] deterministic regime: packed == dict, all layers")

# ---- replacement + compaction regime: invariants -------------------------
p2 = PackedShardSampler(num_features=NUM_FEATURES, layers=LAYERS,
                        max_samples_per_feature=5, num_bins=3,
                        reservoir_per_bin=2, pattern_cap=8)
feed(p2, 60)
for L in LAYERS:
    r = p2.res[L]
    live = int((r.slot_ref >= 0).sum())
    assert (r.res_len <= 2).all()
    per_fb = (r.slot_ref >= 0).sum(axis=2)
    assert (per_fb.astype(np.int16) == r.res_len).all(), "res_len drift"
    assert (r.pat_len[:r.n_rec] <= 8).all() or r.n_rec == 0, "pattern cap violated"
    r.compact()
    assert int((r.slot_ref >= 0).sum()) == live == r.n_rec, "compaction lost records"
with tempfile.TemporaryDirectory() as td:
    p2.finalize_and_save_layers(td)
    for L in LAYERS:
        ld = load_layer(td, L)
        for feat, packed in ld["final_samples_packed"].items():
            assert len(packed["sample_ids"]) <= 5
print("[OK] replacement/compaction regime: invariants hold, finalize bounded")

# ---- checkpoint/resume equivalence ----------------------------------------
p3 = PackedShardSampler(num_features=NUM_FEATURES, layers=LAYERS,
                        reservoir_per_bin=1000, pattern_cap=10 ** 6, **CFG)
feed(p3, 3)
with tempfile.TemporaryDirectory() as td:
    ck = Path(td) / "ck"
    p3.checkpoint_save_layers(ck)
    p4 = PackedShardSampler(num_features=NUM_FEATURES, layers=LAYERS,
                            reservoir_per_bin=1000, pattern_cap=10 ** 6, **CFG)
    p4.checkpoint_load_layers(ck)
    for s in range(3, 6):
        for L in LAYERS:
            f, c, pv, pp, et, ev = make_layer_events(1000 * s + L)
            p4.ingest_layer_grouped(layer=L, num_features=NUM_FEATURES,
                                    feats=f, counts=c, peak_vals=pv,
                                    peak_positions=pp, event_tokens=et,
                                    event_values=ev, sample_idx=s)
    d1, d2 = Path(td) / "a", Path(td) / "b"
    packed_s.finalize_and_save_layers(d1)   # uninterrupted 6-sample run
    p4.finalize_and_save_layers(d2)         # 3 + resume + 3
    for L in LAYERS:
        a, b = signature(load_layer(d1, L)), signature(load_layer(d2, L))
        for name, x, y in zip(("records", "value_range", "totals", "bins"), a, b):
            assert x == y, f"resume layer {L}: MISMATCH in {name}"
print("[OK] checkpoint/resume == uninterrupted")

# ---- loader compatibility: existing class must read packed output ----------
with tempfile.TemporaryDirectory() as td:
    import pickle
    out = Path(td) / "final"
    packed_s.finalize_and_save_layers(out)
    with open(out / "meta.pkl", "wb") as fh:
        pickle.dump({"schema_version": 2, "max_samples_per_feature": 10,
                     "num_bins": 5, "alpha": 0.9, "reservoir_per_bin": 1000,
                     "use_log_bins": True, "finalized": True,
                     "layers": LAYERS}, fh)
    loaded = BinnedFeatureActivationSampler.load(out)
    assert loaded._finalized and len(loaded._final_samples) > 0
print("[OK] existing loader reads packed-sampler output")

print("\nALL PACKED SAMPLER TESTS PASSED")
