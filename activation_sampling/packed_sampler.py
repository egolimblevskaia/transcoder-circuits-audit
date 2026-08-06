"""Packed columnar reservoir sampler.

Drop-in replacement for BinnedFeatureActivationSampler's ingest path with a
memory representation built for billions of records. The dict/tuple reservoir
costs ~700B-1KB per record (two numpy array objects + tuples + list slots) for
~140B of payload — a saturated 6.5M-feature reservoir wants 600GB-1TB of host
RAM, far beyond what a single node reasonably provides.

Here a record is a SLICE of per-layer columnar arenas:

  meta columns (one growing array each): sample_id i32, peak_tok i16,
      peak_val f32, pat_ptr i64, pat_len i16
  pattern heap: tok_heap i16 + val_heap f16, shared cursor
  slot_ref[f, b, s] -> record id (i32, -1 = empty): the per-(feature, bin)
      reservoir of depth R, replacement overwrites the slot ref and the old
      record becomes dead arena space; compaction rewrites live records when
      dead fraction exceeds a threshold.

Sampling semantics are identical to BinnedFeatureActivationSampler
.ingest_layer_grouped (same running min/max, same log-binning against the
updated range, same reservoir acceptance R/count); finalize() applies the same
inverse-frequency selection and emits layer files in the SAME on-disk format,
so downstream loaders and merge tooling are unchanged. Patterns longer than
`pattern_cap` tokens keep their top-cap entries by value (tail-only: the mean
pattern length is ~30).

Ingest is fully vectorized including pattern writes (segment-gather via
repeat/cumsum) — no per-record Python at all.
"""

import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

_GROW = 1.6


def _ensure(arr: np.ndarray, need: int) -> np.ndarray:
    if need <= len(arr):
        return arr
    new = np.empty(max(need, int(len(arr) * _GROW) + 1024), dtype=arr.dtype)
    new[: len(arr)] = arr
    return new


def _segment_gather_index(starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Flat indices selecting concatenated [start, start+len) segments."""
    if len(starts) == 0:
        return np.empty(0, dtype=np.int64)
    ends = np.cumsum(lengths)
    offsets = np.repeat(ends - lengths, lengths)
    return np.repeat(starts, lengths) + np.arange(ends[-1], dtype=np.int64) - offsets


class PackedLayerReservoir:
    def __init__(self, num_features: int, num_bins: int, res_per_bin: int,
                 pattern_cap: int = 48):
        self.F, self.B, self.R = num_features, num_bins, res_per_bin
        self.pattern_cap = pattern_cap
        self.slot_ref = np.full((num_features, num_bins, res_per_bin), -1, np.int32)
        cap0, hcap0 = 1 << 16, 1 << 20
        self.sample_id = np.empty(cap0, np.int32)
        self.peak_tok = np.empty(cap0, np.int16)
        self.peak_val = np.empty(cap0, np.float32)
        self.pat_ptr = np.empty(cap0, np.int64)
        self.pat_len = np.empty(cap0, np.int16)
        self.tok_heap = np.empty(hcap0, np.int16)
        self.val_heap = np.empty(hcap0, np.float16)
        self.n_rec = 0          # arena cursor (records, incl. dead)
        self.heap_n = 0         # heap cursor (entries, incl. dead)
        self.dead_rec = 0
        self.dead_heap = 0
        # dense per-feature state (same roles as the dict sampler's)
        self.vmin = np.full(num_features, np.inf, np.float32)
        self.vmax = np.full(num_features, -np.inf, np.float32)
        self.total = np.zeros(num_features, np.int64)
        self.bin_count = np.zeros((num_features, num_bins), np.int64)
        self.res_len = np.zeros((num_features, num_bins), np.int16)

    # -- ingest ---------------------------------------------------------------

    def ingest(self, feats, counts, peak_vals, peak_positions,
               event_tokens, event_values, sample_idx: int,
               use_log_bins: bool = True):
        n = len(feats)
        if n == 0:
            return
        B, R = self.B, self.R
        v = peak_vals.astype(np.float64, copy=False)

        self.total[feats] += 1
        nvm = np.minimum(self.vmin[feats], v).astype(np.float32)
        nvx = np.maximum(self.vmax[feats], v).astype(np.float32)
        self.vmin[feats] = nvm
        self.vmax[feats] = nvx

        eps = 1e-10
        degenerate = nvx <= nvm
        with np.errstate(divide="ignore", invalid="ignore"):
            if use_log_bins:
                lo = np.log(nvm.astype(np.float64) + eps)
                hi = np.log(nvx.astype(np.float64) + eps)
                normalized = (np.log(v + eps) - lo) / (hi - lo)
            else:
                normalized = (v - nvm) / (nvx - nvm)
        normalized = np.clip(np.nan_to_num(normalized), 0.0, 1.0)
        bins = np.minimum((normalized * B).astype(np.int64), B - 1)
        bins[degenerate] = B // 2

        cnt = self.bin_count[feats, bins] + 1
        self.bin_count[feats, bins] = cnt
        rl = self.res_len[feats, bins]
        accept_new = rl < R
        accept_repl = ~accept_new & (np.random.random(n) < R / cnt)
        self.res_len[feats, bins] = np.where(accept_new, rl + 1, rl).astype(np.int16)

        acc = np.flatnonzero(accept_new | accept_repl)
        k = len(acc)
        if k == 0:
            return

        # segment sources for accepted features
        offsets = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        seg_start = offsets[acc]
        seg_len = counts[acc].astype(np.int64)

        # cap long patterns: keep top-cap entries by value (tail-only loop)
        cap = self.pattern_cap
        long_idx = np.flatnonzero(seg_len > cap)
        if len(long_idx):
            # per-record gather in `acc` order; python loop touches ONLY the
            # rare long patterns (mean length ~30 << cap)
            gather_all = []
            for j in range(k):
                s, ln = seg_start[j], seg_len[j]
                if ln > cap:
                    seg_vals = event_values[s:s + ln]
                    top = np.sort(np.argpartition(
                        seg_vals.astype(np.float32), ln - cap)[ln - cap:])
                    gather_all.append(s + top.astype(np.int64))
                    seg_len[j] = cap
                else:
                    gather_all.append(np.arange(s, s + ln, dtype=np.int64))
            gidx = np.concatenate(gather_all)
        else:
            gidx = _segment_gather_index(seg_start, seg_len)

        new_toks = event_tokens[gidx].astype(np.int16, copy=False)
        new_vals = event_values[gidx].astype(np.float16, copy=False)
        total_len = int(seg_len.sum())

        # arena append (vectorized)
        w, h = self.n_rec, self.heap_n
        self.sample_id = _ensure(self.sample_id, w + k)
        self.peak_tok = _ensure(self.peak_tok, w + k)
        self.peak_val = _ensure(self.peak_val, w + k)
        self.pat_ptr = _ensure(self.pat_ptr, w + k)
        self.pat_len = _ensure(self.pat_len, w + k)
        self.tok_heap = _ensure(self.tok_heap, h + total_len)
        self.val_heap = _ensure(self.val_heap, h + total_len)

        self.sample_id[w:w + k] = sample_idx
        self.peak_tok[w:w + k] = peak_positions[acc].astype(np.int16)
        self.peak_val[w:w + k] = peak_vals[acc].astype(np.float32)
        ptrs = h + np.r_[0, np.cumsum(seg_len[:-1])]
        self.pat_ptr[w:w + k] = ptrs
        self.pat_len[w:w + k] = seg_len.astype(np.int16)
        self.tok_heap[h:h + total_len] = new_toks
        self.val_heap[h:h + total_len] = new_vals
        rec_ids = (w + np.arange(k)).astype(np.int32)
        self.n_rec = w + k
        self.heap_n = h + total_len

        # slot assignment
        f_acc, b_acc = feats[acc], bins[acc]
        new_mask = accept_new[acc]
        # new slots: index = rl (pre-increment value)
        nf = np.flatnonzero(new_mask)
        if len(nf):
            self.slot_ref[f_acc[nf], b_acc[nf], rl[acc][nf]] = rec_ids[nf]
        rf = np.flatnonzero(~new_mask)
        if len(rf):
            slots = np.random.randint(0, R, size=len(rf))
            old = self.slot_ref[f_acc[rf], b_acc[rf], slots]
            self.dead_rec += len(rf)
            self.dead_heap += int(self.pat_len[old].sum())
            self.slot_ref[f_acc[rf], b_acc[rf], slots] = rec_ids[rf]

        if self.dead_rec > 0.4 * self.n_rec and self.n_rec > (1 << 20):
            self.compact()

    # -- compaction -----------------------------------------------------------

    def compact(self):
        live = self.slot_ref[self.slot_ref >= 0].astype(np.int64)
        order = np.sort(live)
        remap = np.full(self.n_rec, -1, np.int32)
        remap[order] = np.arange(len(order), dtype=np.int32)

        lens = self.pat_len[order].astype(np.int64)
        gidx = _segment_gather_index(self.pat_ptr[order], lens)
        self.tok_heap = self.tok_heap[gidx].copy()
        self.val_heap = self.val_heap[gidx].copy()
        self.sample_id = self.sample_id[order].copy()
        self.peak_tok = self.peak_tok[order].copy()
        self.peak_val = self.peak_val[order].copy()
        new_ptr = np.r_[0, np.cumsum(lens[:-1])]
        self.pat_len = self.pat_len[order].copy()
        self.pat_ptr = new_ptr
        self.n_rec = len(order)
        self.heap_n = int(lens.sum())
        self.dead_rec = 0
        self.dead_heap = 0
        mask = self.slot_ref >= 0
        self.slot_ref[mask] = remap[self.slot_ref[mask].astype(np.int64)]

    # -- record access --------------------------------------------------------

    def records_for_feature(self, f: int):
        """(rec_ids i64, bins i64) of live records for feature f."""
        refs = self.slot_ref[f]                     # (B, R)
        b_idx, s_idx = np.nonzero(refs >= 0)
        return refs[b_idx, s_idx].astype(np.int64), b_idx.astype(np.int64)

    def pack_records(self, rec_ids: np.ndarray) -> Dict[str, np.ndarray]:
        """CSR pack matching BinnedFeatureActivationSampler._pack_records."""
        lens = self.pat_len[rec_ids].astype(np.int64)
        gidx = _segment_gather_index(self.pat_ptr[rec_ids], lens)
        offsets = np.zeros(len(rec_ids) + 1, dtype=np.int32)
        offsets[1:] = np.cumsum(lens)
        return {
            "sample_ids": self.sample_id[rec_ids].astype(np.int32),
            "peak_tokens": self.peak_tok[rec_ids].astype(np.int16),
            "peak_values": self.peak_val[rec_ids].astype(np.float32),
            "offsets": offsets,
            "pattern_tokens": self.tok_heap[gidx].copy(),
            "pattern_values": self.val_heap[gidx].copy(),
        }

    def nbytes(self) -> int:
        return sum(a.nbytes for a in (
            self.slot_ref, self.sample_id, self.peak_tok, self.peak_val,
            self.pat_ptr, self.pat_len, self.tok_heap, self.val_heap,
            self.vmin, self.vmax, self.total, self.bin_count, self.res_len))


class PackedShardSampler:
    """Multi-layer packed sampler for one ingest child. Emits layer files in
    the schema-v2 format of BinnedFeatureActivationSampler.save()."""

    def __init__(self, num_features: int, layers: List[int],
                 max_samples_per_feature: int = 100, num_bins: int = 20,
                 alpha: float = 0.9, reservoir_per_bin: int = 6,
                 pattern_cap: int = 48, use_log_bins: bool = True):
        self.num_features = num_features
        self.layers = list(layers)
        self.max_samples_per_feature = max_samples_per_feature
        self.num_bins = num_bins
        self.alpha = alpha
        self.reservoir_per_bin = reservoir_per_bin
        self.pattern_cap = pattern_cap
        self.use_log_bins = use_log_bins
        self.res: Dict[int, PackedLayerReservoir] = {
            L: PackedLayerReservoir(num_features, num_bins, reservoir_per_bin,
                                    pattern_cap)
            for L in layers
        }

    def ingest_layer_grouped(self, layer, num_features, feats, counts,
                             peak_vals, peak_positions, event_tokens,
                             event_values, sample_idx):
        self.res[layer].ingest(feats, counts, peak_vals, peak_positions,
                               event_tokens, event_values, sample_idx,
                               self.use_log_bins)

    # -- final save (existing on-disk format) --------------------------------

    def finalize_and_save_layers(self, out_dir: Path):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        N = self.max_samples_per_feature
        for L in self.layers:
            r = self.res[L]
            feats_active = np.flatnonzero(r.total)
            final_packed, vr, ta, bc = {}, {}, {}, {}
            for f in feats_active:
                fi = int(f)
                rec_ids, rec_bins = r.records_for_feature(fi)
                if len(rec_ids) == 0:
                    continue
                if len(rec_ids) > N:
                    n_b = r.res_len[fi]                      # live per bin
                    sizes = n_b[rec_bins].astype(np.float64)
                    weights = 1.0 / np.power(sizes, self.alpha)
                    probs = weights / weights.sum()
                    chosen = np.random.choice(len(rec_ids), size=N,
                                              replace=False, p=probs)
                    rec_ids = rec_ids[chosen]
                final_packed[fi] = r.pack_records(rec_ids)
                vr[fi] = (float(r.vmin[fi]), float(r.vmax[fi]))
                ta[fi] = int(r.total[fi])
                row = r.bin_count[fi]
                bc[fi] = {int(b): int(row[b]) for b in np.flatnonzero(row)}
            layer_data = {
                "finalized": True,
                "value_range": vr,
                "total_activations": ta,
                "bin_counts": bc,
                "final_samples_packed": final_packed,
            }
            with open(out_dir / f"layer_{L:02d}.pkl", "wb") as f_:
                pickle.dump(layer_data, f_, protocol=pickle.HIGHEST_PROTOCOL)

    # -- checkpoints (private packed format, resume by this class only) ------

    def checkpoint_save_layers(self, out_dir: Path):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for L in self.layers:
            r = self.res[L]
            r.compact()
            np.savez(out_dir / f"packed_layer_{L:02d}.npz",
                     slot_ref=r.slot_ref,
                     sample_id=r.sample_id[:r.n_rec],
                     peak_tok=r.peak_tok[:r.n_rec],
                     peak_val=r.peak_val[:r.n_rec],
                     pat_ptr=r.pat_ptr[:r.n_rec],
                     pat_len=r.pat_len[:r.n_rec],
                     tok_heap=r.tok_heap[:r.heap_n],
                     val_heap=r.val_heap[:r.heap_n],
                     vmin=r.vmin, vmax=r.vmax, total=r.total,
                     bin_count=r.bin_count, res_len=r.res_len)

    def checkpoint_load_layers(self, ckpt_dir: Path):
        for L in self.layers:
            p = Path(ckpt_dir) / f"packed_layer_{L:02d}.npz"
            if not p.exists():
                continue
            z = np.load(p)
            r = self.res[L]
            r.slot_ref = z["slot_ref"]
            r.sample_id = z["sample_id"].copy()
            r.peak_tok = z["peak_tok"].copy()
            r.peak_val = z["peak_val"].copy()
            r.pat_ptr = z["pat_ptr"].copy()
            r.pat_len = z["pat_len"].copy()
            r.tok_heap = z["tok_heap"].copy()
            r.val_heap = z["val_heap"].copy()
            r.n_rec = len(r.sample_id)
            r.heap_n = len(r.tok_heap)
            r.dead_rec = r.dead_heap = 0
            r.vmin, r.vmax = z["vmin"], z["vmax"]
            r.total = z["total"]
            r.bin_count = z["bin_count"]
            r.res_len = z["res_len"]

    def stats(self) -> Dict:
        n_feats = sum(int((r.total > 0).sum()) for r in self.res.values())
        total_res = sum(int((r.slot_ref >= 0).sum()) for r in self.res.values())
        total_acts = sum(int(r.total.sum()) for r in self.res.values())
        mem = sum(r.nbytes() for r in self.res.values())
        return {
            "num_features_tracked": n_feats,
            "total_reservoir_samples": total_res,
            "total_activations_seen": total_acts,
            "reservoir_bytes": mem,
        }
