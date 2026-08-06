#!/usr/bin/env python3
"""CPU sanity test for per-layer save/load + per-layer merge. No GPU/model."""

import shutil
import tempfile
from pathlib import Path

import numpy as np

from activation_sampling.feature_sampler import BinnedFeatureActivationSampler


def mk_pattern(toks, vals):
    return (np.array(toks, dtype=np.int16), np.array(vals, dtype=np.float16))


def build_sampler(seed, layers=(0, 1, 2), feats=(0, 1, 2, 3)):
    rng = np.random.default_rng(seed)
    s = BinnedFeatureActivationSampler(max_samples_per_feature=5, num_bins=4,
                                       alpha=0.9, reservoir_per_bin=3, use_log_bins=True)
    for L in layers:
        for ft in feats:
            n = int(rng.integers(2, 8))
            for _ in range(n):
                plen = int(rng.integers(1, 4))
                toks = sorted(rng.choice(range(1, 50), size=plen, replace=False).tolist())
                vals = (rng.random(plen) * 10 + 0.1).tolist()
                peak_i = int(np.argmax(vals))
                s._add_sample(layer=L, feature_idx=ft, sample_idx=int(rng.integers(0, 1000)),
                              peak_token_idx=int(toks[peak_i]), peak_value=float(vals[peak_i]),
                              pattern=mk_pattern(toks, vals))
    return s


def records_equal(a, b):
    if set(a.keys()) != set(b.keys()):
        return False
    for k in a:
        ra, rb = sorted(a[k]), sorted(b[k])
        if len(ra) != len(rb):
            return False
        for (s1, t1, v1, (pt1, pv1)), (s2, t2, v2, (pt2, pv2)) in zip(ra, rb):
            if s1 != s2 or t1 != t2 or abs(v1 - v2) > 1e-3:
                return False
            if not np.array_equal(pt1, pt2) or not np.allclose(np.asarray(pv1, dtype=np.float32),
                                                               np.asarray(pv2, dtype=np.float32), atol=1e-2):
                return False
    return True


def main():
    tmp = Path(tempfile.mkdtemp(prefix="perlayer_test_"))
    try:
        # 1. checkpoint (non-finalized) round-trip
        s = build_sampler(seed=1)
        ck = tmp / "ckpt"
        s.save(ck)
        assert (ck / "meta.pkl").exists(), "meta.pkl missing"
        layer_files = sorted(ck.glob("layer_*.pkl"))
        assert len(layer_files) == 3, f"expected 3 layer files, got {len(layer_files)}"
        s2 = BinnedFeatureActivationSampler.load(ck)
        assert not s2._finalized
        # compare binned reservoirs (flatten per node)
        def flat_binned(samp):
            out = {}
            for node, bins in samp.binned_samples.items():
                recs = []
                for b in bins.values():
                    recs.extend(b)
                out[node] = recs
            return out
        assert records_equal(flat_binned(s), flat_binned(s2)), "checkpoint records mismatch"
        assert s.value_range == s2.value_range, "value_range mismatch"
        print("[OK] checkpoint (binned) per-layer round-trip")

        # 2. final (finalized) round-trip
        s.finalize()
        fin = tmp / "final"
        s.save(fin)
        s3 = BinnedFeatureActivationSampler.load(fin)
        assert s3._finalized
        assert records_equal(s._final_samples, s3._final_samples), "final records mismatch"
        print("[OK] final (finalized) per-layer round-trip")

        # 3. merge two worker dirs
        wroot = tmp / "run"
        for w, seed in [(0, 10), (1, 20)]:
            wd = wroot / f"worker_{w:03d}"
            wd.mkdir(parents=True)
            sw = build_sampler(seed=seed)
            sw.finalize()
            sw.save(wd / "final_sampler")

        import subprocess, sys
        out = wroot / "merged_sampler"
        r = subprocess.run([sys.executable, str(Path(__file__).parents[1] / "scripts" / "merge_samplers.py"),
                            "--input-dir", str(wroot), "--output", str(out),
                            "--max-samples-per-feature", "5", "--num-bins", "4"],
                           capture_output=True, text=True)
        print(r.stdout[-800:])
        if r.returncode != 0:
            print(r.stderr[-1500:])
            raise SystemExit("merge failed")
        assert (out / "meta.pkl").exists(), "merged meta.pkl missing"
        merged = BinnedFeatureActivationSampler.load(out)
        assert merged._finalized
        nfeat = len(merged._final_samples)
        assert nfeat == 12, f"expected 12 (layer,feat) nodes, got {nfeat}"
        # cap respected
        assert all(len(v) <= 5 for v in merged._final_samples.values()), "cap exceeded"
        print(f"[OK] per-layer merge: {nfeat} nodes, all within cap")
        print("\nALL TESTS PASSED")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
