#!/usr/bin/env python3
"""Verify a merged sampler against its source workers.

Checks (for every layer listed in the merged sampler's meta):
  1. layer file loads; per-feature record count <= max_samples_per_feature
  2. merged feature set == union of workers' feature sets for that layer
  3. merged total_activations == sum over workers (exact)
  4. merged value_range == (min, max) over workers (exact)
  5. peak values within merged value_range (fp32 tolerance)
  6. CSR consistency: offsets monotone, pattern arrays sized to offsets[-1]
Prints aggregate stats; exits nonzero on any failure.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from sampling.feature_sampler import BinnedFeatureActivationSampler as BFAS

ap = argparse.ArgumentParser()
ap.add_argument("--input-dir", required=True, help="run dir with worker_*/")
ap.add_argument("--merged", required=True)
args = ap.parse_args()

workers = []
for d in sorted(Path(args.input_dir).glob("worker_*")):
    if (d / "final_sampler" / "meta.pkl").exists():
        workers.append(d / "final_sampler")
meta = BFAS.read_meta(Path(args.merged))
N = meta["max_samples_per_feature"]
layers = meta["layers"]
print(f"{len(workers)} workers, {len(layers)} layers, N={N}")

fails = 0
tot_final = tot_feats = tot_acts = 0
for L in layers:
    md = BFAS.load_layer_packed(Path(args.merged), L)
    fp = md["final_samples_packed"]

    union_feats, sum_ta, vr_lo, vr_hi = set(), {}, {}, {}
    for w in workers:
        ld = BFAS.load_layer_packed(w, L)
        union_feats.update(ld["final_samples_packed"].keys())
        for f, c in ld["total_activations"].items():
            sum_ta[f] = sum_ta.get(f, 0) + int(c)
        for f, (lo, hi) in ld["value_range"].items():
            vr_lo[f] = min(vr_lo.get(f, np.inf), lo)
            vr_hi[f] = max(vr_hi.get(f, -np.inf), hi)
        del ld

    ok = True
    if set(fp.keys()) != union_feats:
        print(f"layer {L}: FEATURE SET MISMATCH "
              f"({len(fp)} vs union {len(union_feats)})"); ok = False
    ta_bad = sum(1 for f, c in md["total_activations"].items()
                 if sum_ta.get(f) != c)
    if ta_bad:
        print(f"layer {L}: {ta_bad} total_activations mismatches"); ok = False
    vr_bad = sum(1 for f, (lo, hi) in md["value_range"].items()
                 if abs(lo - vr_lo.get(f, lo)) > 1e-6 * max(1, abs(lo))
                 or abs(hi - vr_hi.get(f, hi)) > 1e-6 * max(1, abs(hi)))
    if vr_bad:
        print(f"layer {L}: {vr_bad} value_range mismatches"); ok = False

    over = csr_bad = range_bad = 0
    for f, p in fp.items():
        n = len(p["sample_ids"])
        tot_final += n
        if n > N:
            over += 1
        off = p["offsets"]
        if not (np.all(np.diff(off) >= 0) and off[-1] == len(p["pattern_tokens"])
                == len(p["pattern_values"])):
            csr_bad += 1
        lo, hi = md["value_range"][f]
        pv = p["peak_values"]
        if len(pv) and (pv.min() < lo - 1e-3 or pv.max() > hi * (1 + 1e-3) + 1e-3):
            range_bad += 1
    if over or csr_bad or range_bad:
        print(f"layer {L}: over-N={over} csr_bad={csr_bad} range_bad={range_bad}")
        ok = False
    tot_feats += len(fp)
    tot_acts += sum(md["total_activations"].values())
    if not ok:
        fails += 1
    print(f"layer {L:02d}: {'OK' if ok else 'FAIL'} "
          f"({len(fp):,} features)", flush=True)

print(f"\nTOTALS: features(sum layers)={tot_feats:,}  "
      f"final_records={tot_final:,}  activations={tot_acts:,}")
print("VERIFY PASSED" if fails == 0 else f"VERIFY FAILED ({fails} layers)")
sys.exit(1 if fails else 0)
