#!/usr/bin/env python3
"""Equivalence test: vectorized ingest_layer_grouped vs the per-record path.

While reservoirs are not full, acceptance is deterministic (everything kept),
so both paths must produce IDENTICAL state: records, bins, value ranges,
counts. Also checks save/load resume rebuilds dense state correctly.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from activation_sampling.feature_sampler import BinnedFeatureActivationSampler

rng = np.random.default_rng(0)
NUM_FEATURES = 500
NUM_LAYERS = 3
SEQ = 40


def make_layer_events(seed):
    """Simulate one (sample, layer): sparse (seq, F) acts -> grouped arrays."""
    r = np.random.default_rng(seed)
    acts = np.zeros((SEQ, NUM_FEATURES), dtype=np.float16)
    mask = r.random((SEQ, NUM_FEATURES)) < 0.05
    acts[mask] = (r.random(mask.sum()) * 50).astype(np.float16)
    layer_acts = acts[1:]  # skip BOS like the worker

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
    _, first_per_group = np.unique(feat_idx[peak_event_idx], return_index=True)
    peak_positions = abs_tok[peak_event_idx[first_per_group]]
    return unique_feats, counts, group_starts, peak_vals, peak_positions, abs_tok, vals


def old_path_add(sampler, layer, ev, sample_idx):
    unique_feats, counts, group_starts, peak_vals, peak_positions, abs_tok, vals = ev
    patterns = []
    ends = np.r_[group_starts[1:], len(abs_tok)]
    for s, e in zip(group_starts, ends):
        patterns.append((abs_tok[s:e].astype(np.int16, copy=True),
                         vals[s:e].astype(np.float16, copy=True)))
    sampler.add_layer_full_activations(
        layer=layer, active_features=unique_feats,
        peak_vals=peak_vals.astype(np.float32),
        peak_positions=peak_positions.astype(np.int64),
        patterns=patterns, sample_idx=sample_idx)


def new_path_add(sampler, layer, ev, sample_idx):
    unique_feats, counts, group_starts, peak_vals, peak_positions, abs_tok, vals = ev
    sampler.ingest_layer_grouped(
        layer=layer, num_features=NUM_FEATURES, feats=unique_feats,
        counts=counts, peak_vals=peak_vals, peak_positions=peak_positions,
        event_tokens=abs_tok, event_values=vals, sample_idx=sample_idx)


def state_signature(sampler):
    sampler._sync_dense_to_dicts()
    recs = {}
    for node, bins in sampler.binned_samples.items():
        for b, samples in bins.items():
            recs[(node, b)] = sorted(
                (r[0], r[1], round(r[2], 4), tuple(r[3][0]), tuple(np.float32(r[3][1])))
                for r in samples)
    vr = {k: (round(v[0], 4), round(v[1], 4)) for k, v in sampler.value_range.items()}
    ta = dict(sampler.total_activations)
    bc = {k: dict(v) for k, v in sampler.bin_counts.items()}
    return recs, vr, ta, bc


def run(paths, n_samples=6):
    # deep reservoirs -> no random replacement -> deterministic
    s = BinnedFeatureActivationSampler(
        max_samples_per_feature=10, num_bins=5, reservoir_per_bin=1000)
    for sample_idx in range(n_samples):
        for layer in range(NUM_LAYERS):
            ev = make_layer_events(seed=1000 * sample_idx + layer)
            paths(s, layer, ev, sample_idx)
    return s


old = run(old_path_add)
new = run(new_path_add)

for name, a, b in zip(("records", "value_range", "total_acts", "bin_counts"),
                      state_signature(old), state_signature(new)):
    assert a == b, f"MISMATCH in {name}"
    print(f"[OK] {name} identical ({len(a)} entries)")

# res_len bookkeeping matches reality
for layer, st in new._dense_state.items():
    for (L, fi), bins in new.binned_samples.items():
        if L != layer:
            continue
        for b, samples in bins.items():
            assert st["res_len"][fi, b] == len(samples)
print("[OK] dense res_len matches reservoir lengths")

# save -> load -> resume via vectorized path -> compare against uninterrupted
with tempfile.TemporaryDirectory() as td:
    ck = run(new_path_add, n_samples=3)
    ck.save(Path(td) / "ckpt")
    resumed = BinnedFeatureActivationSampler.load(Path(td) / "ckpt")
    for sample_idx in range(3, 6):
        for layer in range(NUM_LAYERS):
            ev = make_layer_events(seed=1000 * sample_idx + layer)
            new_path_add(resumed, layer, ev, sample_idx)
    for name, a, b in zip(("records", "value_range", "total_acts", "bin_counts"),
                          state_signature(new), state_signature(resumed)):
        assert a == b, f"RESUME MISMATCH in {name}"
    print("[OK] checkpoint/resume through vectorized path identical")

# full-reservoir regime: just exercise replacement branch for crashes
s = BinnedFeatureActivationSampler(max_samples_per_feature=5, num_bins=3,
                                   reservoir_per_bin=2)
for sample_idx in range(30):
    for layer in range(NUM_LAYERS):
        new_path_add(s, layer, make_layer_events(seed=sample_idx * 7 + layer), sample_idx)
for (node, b), samples in ((k, v) for k, bins in s.binned_samples.items()
                           for k2, v in [((k, kk), vv) for kk, vv in bins.items()]):
    assert len(samples) <= 2
s.finalize()
print("[OK] replacement regime: reservoir depth respected, finalize works")

print("\nALL SAMPLER TESTS PASSED")
