"""Feature activation sampler with tail upsampling.

This module samples feature activations with a bias towards rare, strong activations.
We want to capture both the strongest activations and a diverse sample of the tail.
"""

from collections import defaultdict
from typing import Dict, List, Tuple, Optional
import pickle
import json
import random
from pathlib import Path
import numpy as np


class FeatureActivationSampler:
    """Samples feature activations with tail upsampling.

    For each feature, we store up to max_samples activations, prioritizing:
    1. Strong activations (high activation values)
    2. Diversity in the tail (sample from weaker activations)

    Storage format per activation:
        (sample_idx, token_idx, activation_value)

    Attributes:
        max_samples_per_feature: Maximum number of samples to store per feature
        samples: Dict mapping (layer, feature_idx) to list of activation samples
    """

    def __init__(self, max_samples_per_feature: int = 100):
        """Initialize feature activation sampler.

        Args:
            max_samples_per_feature: Maximum samples to store per feature
        """
        self.max_samples_per_feature = max_samples_per_feature
        # {(layer, feature_idx): [(sample_idx, token_idx, activation_value), ...]}
        self.samples: Dict[Tuple[int, int], List[Tuple[int, int, float]]] = defaultdict(list)
        # Track total activations seen for each feature (for statistics)
        self.total_activations: Dict[Tuple[int, int], int] = defaultdict(int)

    def _should_keep_sample(
        self,
        new_value: float,
        existing_samples: List[Tuple[int, int, float]],
    ) -> bool:
        """Decide whether to keep a new sample using reservoir sampling with bias.

        Strategy:
        - If we haven't reached max_samples, always keep
        - Otherwise, use probability-weighted reservoir sampling:
          * Higher activation values have higher probability of being kept
          * This naturally upsamples the tail while keeping strong activations
        """
        if len(existing_samples) < self.max_samples_per_feature:
            return True

        # Use the activation value as weight for probabilistic sampling
        # Higher activations have higher probability of replacing existing samples
        # We use a softmax-like approach: activation values as unnormalized probabilities

        # Get the minimum activation value in existing samples
        min_existing_value = min(sample[2] for sample in existing_samples)

        # If new value is higher than the minimum, always keep it
        if new_value > min_existing_value:
            return True

        # For lower values, use probability proportional to the activation value
        # This gives tail samples a chance to be included
        # Probability = new_value / (new_value + min_existing_value)
        # This ensures some representation of lower activations
        prob = new_value / (new_value + min_existing_value)
        return np.random.random() < prob

    def _add_sample(
        self,
        layer: int,
        feature_idx: int,
        sample_idx: int,
        token_idx: int,
        activation_value: float,
    ):
        """Add a single sample, possibly replacing an existing one."""
        node = (layer, feature_idx)
        samples = self.samples[node]

        if self._should_keep_sample(activation_value, samples):
            if len(samples) >= self.max_samples_per_feature:
                # Replace the sample with minimum activation value
                min_idx = min(range(len(samples)), key=lambda i: samples[i][2])
                samples[min_idx] = (sample_idx, token_idx, activation_value)
            else:
                # Just append
                samples.append((sample_idx, token_idx, activation_value))

    def add_token_activations(
        self,
        layer_activations: Dict[int, np.ndarray],
        sample_idx: int,
        token_idx: int,
    ):
        """Add activations from a single token position.

        Args:
            layer_activations: Dict mapping layer_idx to feature activations array
                              Each array has shape (n_features,) with activation values
            sample_idx: Index of the sample in the dataset
            token_idx: Index of the token within the sample
        """
        for layer, activations in layer_activations.items():
            # Get all non-zero activations (transcoder activations are sparse)
            active_mask = activations > 0
            active_indices = np.where(active_mask)[0]

            for feat_idx in active_indices:
                activation_value = float(activations[feat_idx])
                node = (layer, int(feat_idx))

                # Track statistics
                self.total_activations[node] += 1

                # Add sample with tail upsampling
                self._add_sample(
                    layer=layer,
                    feature_idx=int(feat_idx),
                    sample_idx=sample_idx,
                    token_idx=token_idx,
                    activation_value=activation_value,
                )

    def add_batch_activations(
        self,
        layer_activations: Dict[int, np.ndarray],
        sample_idx: int,
        skip_bos: bool = True
    ):
        """Add activations from a batch (multiple token positions).

        Args:
            layer_activations: Dict mapping layer_idx to activations
                              Each array has shape (seq_len, n_features)
            sample_idx: Index of the sample in the dataset
            skip_bos: If True, skip the first token (BOS token)
        """
        # Get sequence length from first layer
        first_layer = next(iter(layer_activations.values()))
        seq_len = first_layer.shape[0]

        # Process each token position (skip first token if skip_bos=True)
        start_pos = 1 if skip_bos else 0
        for token_idx in range(start_pos, seq_len):
            token_activations = {
                layer: activations[token_idx]
                for layer, activations in layer_activations.items()
            }
            self.add_token_activations(token_activations, sample_idx, token_idx)

    def get_stats(self) -> Dict:
        """Get statistics about the sampler.

        Returns:
            Dict with sampler statistics
        """
        num_features = len(self.samples)
        total_samples = sum(len(samples) for samples in self.samples.values())
        features_at_capacity = sum(
            1 for samples in self.samples.values()
            if len(samples) >= self.max_samples_per_feature
        )

        activation_counts = list(self.total_activations.values())

        return {
            "num_features_tracked": num_features,
            "total_samples_stored": total_samples,
            "features_at_max_capacity": features_at_capacity,
            "avg_samples_per_feature": total_samples / num_features if num_features > 0 else 0,
            "total_activations_seen": sum(activation_counts),
            "avg_activations_per_feature": np.mean(activation_counts) if activation_counts else 0,
        }

    def get_feature_samples(
        self,
        layer: int,
        feature_idx: int,
        sort_by_value: bool = True
    ) -> List[Tuple[int, int, float]]:
        """Get all samples for a specific feature.

        Args:
            layer: Layer index
            feature_idx: Feature index
            sort_by_value: If True, sort by activation value (descending)

        Returns:
            List of (sample_idx, token_idx, activation_value) tuples
        """
        node = (layer, feature_idx)
        samples = self.samples.get(node, [])

        if sort_by_value:
            return sorted(samples, key=lambda x: x[2], reverse=True)
        return samples

    def get_top_activations(self, k: int = 100) -> List[Tuple[int, int, int, int, float]]:
        """Get the top-k strongest activations across all features.

        Args:
            k: Number of top activations to return

        Returns:
            List of (layer, feature_idx, sample_idx, token_idx, activation_value) tuples
        """
        all_activations = []

        for (layer, feature_idx), samples in self.samples.items():
            for sample_idx, token_idx, activation_value in samples:
                all_activations.append(
                    (layer, feature_idx, sample_idx, token_idx, activation_value)
                )

        # Sort by activation value
        all_activations.sort(key=lambda x: x[4], reverse=True)
        return all_activations[:k]

    def save(self, output_path: Path, format: str = "pickle"):
        """Save the sampler to disk.

        Args:
            output_path: Path to save the sampler
            format: 'pickle' (compact, fast) or 'json' (human-readable)
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "max_samples_per_feature": self.max_samples_per_feature,
            "samples": dict(self.samples),
            "total_activations": dict(self.total_activations),
        }

        if format == "pickle":
            with open(output_path, "wb") as f:
                pickle.dump(data, f)
        elif format == "json":
            # Convert tuple keys to strings for JSON
            json_data = {
                "max_samples_per_feature": self.max_samples_per_feature,
                "samples": {
                    f"{k[0]}_{k[1]}": v for k, v in self.samples.items()
                },
                "total_activations": {
                    f"{k[0]}_{k[1]}": v for k, v in self.total_activations.items()
                },
            }
            with open(output_path, "w") as f:
                json.dump(json_data, f, indent=2)
        else:
            raise ValueError(f"Unknown format: {format}")

        print(f"Saved feature samples to {output_path}")
        print(f"Stats: {self.get_stats()}")

    @classmethod
    def load(cls, input_path: Path, format: str = "pickle") -> "FeatureActivationSampler":
        """Load a sampler from disk.

        Args:
            input_path: Path to load the sampler from
            format: 'pickle' or 'json'

        Returns:
            FeatureActivationSampler instance
        """
        if format == "pickle":
            with open(input_path, "rb") as f:
                data = pickle.load(f)
        elif format == "json":
            with open(input_path, "r") as f:
                json_data = json.load(f)
            # Convert string keys back to tuples
            data = {
                "max_samples_per_feature": json_data["max_samples_per_feature"],
                "samples": {
                    tuple(map(int, k.split("_"))): [tuple(v) for v in vals]
                    for k, vals in json_data["samples"].items()
                },
                "total_activations": {
                    tuple(map(int, k.split("_"))): v
                    for k, v in json_data["total_activations"].items()
                },
            }
        else:
            raise ValueError(f"Unknown format: {format}")

        sampler = cls(max_samples_per_feature=data["max_samples_per_feature"])
        sampler.samples = defaultdict(list, data["samples"])
        sampler.total_activations = defaultdict(int, data["total_activations"])

        return sampler


class BinnedFeatureActivationSampler:
    """Inverse-frequency quantile sampling following Circuit Insights paper.

    Two-phase approach:
      Phase 1 (online): Collect activations into B log-spaced bins with generous
        per-bin reservoir sampling. This captures ALL rare tail activations while
        keeping a representative subsample of abundant weak activations.
      Phase 2 (finalize): Apply inverse-frequency weighting across bins to select
        final N samples. Bins with fewer activations (tail) keep all their samples;
        bins with many activations (near zero) are subsampled.

    Paper parameters: B=20 bins, alpha=0.9, N=100 final samples.

    Record schema (v2):
        (sample_idx, peak_token_idx, peak_value, pattern)
        where pattern = (tokens: np.ndarray[int16], values: np.ndarray[float16])
              every token where value > 0 on this input, BOS skipped.
        peak_* are redundant with pattern but stored explicitly so binning
        and reservoir sampling stay O(1) per record.

    Pattern is packed as numpy arrays (not Python lists) at insert time —
    this is ~12× cheaper in RAM than list[tuple[int, float]] (no per-element
    PyObject overhead), at the cost of ~80 B numpy header per pattern.

    On disk: bin reservoirs are further packed into a single CSR-style numpy
    structure per bin at save() time (one header per bin, not per record).
    """

    SCHEMA_VERSION = 2

    def __init__(
        self,
        max_samples_per_feature: int = 100,
        num_bins: int = 20,
        alpha: float = 0.9,
        reservoir_per_bin: int = 30,
        use_log_bins: bool = True,
    ):
        """Initialize sampler.

        Args:
            max_samples_per_feature: Final samples to keep per feature after finalize()
            num_bins: Number of stratification bins (paper: 20)
            alpha: Inverse-frequency exponent (paper: 0.9). Higher = more uniform
                   across bins; lower = more upsampling of rare bins.
            reservoir_per_bin: Max samples to keep per bin during online collection.
                              Should be > max_samples/num_bins to give finalize() room.
            use_log_bins: If True, use log-scaled bins (better for heavy-tailed distributions)
        """
        self.max_samples_per_feature = max_samples_per_feature
        self.num_bins = num_bins
        self.alpha = alpha
        self.reservoir_per_bin = reservoir_per_bin
        self.use_log_bins = use_log_bins
        self._finalized = False

        # {(layer, feature_idx): {bin_idx: [(sample_idx, token_idx, activation_value), ...]}}
        self.binned_samples: Dict[Tuple[int, int], Dict[int, List[Tuple[int, int, float]]]] = defaultdict(
            lambda: defaultdict(list)
        )

        # Track running min/max per feature for bin boundary calculation
        self.value_range: Dict[Tuple[int, int], Tuple[float, float]] = {}

        # Track total activations seen for each feature
        self.total_activations: Dict[Tuple[int, int], int] = defaultdict(int)

        # Track total activations seen per bin (for reservoir sampling)
        self.bin_counts: Dict[Tuple[int, int], Dict[int, int]] = defaultdict(lambda: defaultdict(int))

        # Populated by finalize()
        self._final_samples: Optional[Dict[Tuple[int, int], List[Tuple[int, int, float]]]] = None

        # Dense per-layer state for the vectorized ingest path
        # (ingest_layer_grouped). layer -> dict of numpy arrays. The dict-based
        # attributes above stay the canonical/persisted form; dense state is
        # synced into them by _sync_dense_to_dicts() (save/get_stats) and
        # rebuilt from them on resume. Do NOT mix ingest_layer_grouped with the
        # per-record add_* methods on the same layer within one run.
        self._dense_state: Dict[int, Dict[str, np.ndarray]] = {}

    def _get_bin_index(self, node: Tuple[int, int], value: float) -> int:
        """Get the bin index for a given activation value."""
        if node not in self.value_range:
            return self.num_bins // 2

        min_val, max_val = self.value_range[node]
        if max_val <= min_val:
            return self.num_bins // 2

        if self.use_log_bins:
            eps = 1e-10
            log_val = np.log(value + eps)
            log_min = np.log(min_val + eps)
            log_max = np.log(max_val + eps)
            normalized = (log_val - log_min) / (log_max - log_min)
        else:
            normalized = (value - min_val) / (max_val - min_val)

        normalized = max(0.0, min(1.0, normalized))
        bin_idx = int(normalized * self.num_bins)
        return min(bin_idx, self.num_bins - 1)

    def _update_value_range(self, node: Tuple[int, int], value: float):
        """Update the running min/max for a feature."""
        if node not in self.value_range:
            self.value_range[node] = (value, value)
        else:
            min_val, max_val = self.value_range[node]
            self.value_range[node] = (min(min_val, value), max(max_val, value))

    def _add_sample(
        self,
        layer: int,
        feature_idx: int,
        sample_idx: int,
        peak_token_idx: int,
        peak_value: float,
        pattern: Tuple[np.ndarray, np.ndarray],
    ):
        """Add a single sample using per-bin reservoir sampling.

        pattern is the full sparse heatmap for this (sample, feature) as
        (tokens_int16, values_float16) parallel arrays. peak_* are redundant
        with pattern but stored for O(1) bin access.
        """
        node = (layer, feature_idx)
        self._update_value_range(node, peak_value)

        bin_idx = self._get_bin_index(node, peak_value)
        bin_samples = self.binned_samples[node][bin_idx]

        self.bin_counts[node][bin_idx] += 1
        bin_count = self.bin_counts[node][bin_idx]

        record = (sample_idx, peak_token_idx, peak_value, pattern)

        if len(bin_samples) < self.reservoir_per_bin:
            bin_samples.append(record)
        else:
            # Standard reservoir sampling within this bin
            if random.random() < self.reservoir_per_bin / bin_count:
                replace_idx = random.randrange(self.reservoir_per_bin)
                bin_samples[replace_idx] = record

    def add_token_activations(
        self,
        layer_activations: Dict[int, np.ndarray],
        sample_idx: int,
        token_idx: int,
    ):
        """Add activations from a single token position.

        Treats each call as a length-1 pattern. Not the hot path; the worker
        uses add_layer_full_activations.
        """
        for layer, activations in layer_activations.items():
            active_mask = activations > 0
            active_indices = np.where(active_mask)[0]

            for feat_idx in active_indices:
                activation_value = float(activations[feat_idx])
                node = (layer, int(feat_idx))
                self.total_activations[node] += 1
                pattern = (
                    np.array([int(token_idx)], dtype=np.int16),
                    np.array([activation_value], dtype=np.float16),
                )
                self._add_sample(
                    layer, int(feat_idx), sample_idx,
                    int(token_idx), activation_value, pattern,
                )

    def add_batch_activations(
        self,
        layer_activations: Dict[int, np.ndarray],
        sample_idx: int,
        skip_bos: bool = True
    ):
        """Add activations from a batch (multiple token positions)."""
        first_layer = next(iter(layer_activations.values()))
        seq_len = first_layer.shape[0]
        start_pos = 1 if skip_bos else 0

        for token_idx in range(start_pos, seq_len):
            token_activations = {
                layer: activations[token_idx]
                for layer, activations in layer_activations.items()
            }
            self.add_token_activations(token_activations, sample_idx, token_idx)

    def add_single_activation(
        self,
        layer: int,
        feature_idx: int,
        sample_idx: int,
        token_idx: int,
        activation_value: float,
    ):
        """Add a single activation. Pattern collapses to length-1 arrays."""
        node = (layer, feature_idx)
        self.total_activations[node] += 1
        pattern = (
            np.array([int(token_idx)], dtype=np.int16),
            np.array([float(activation_value)], dtype=np.float16),
        )
        self._add_sample(
            layer, feature_idx, sample_idx,
            int(token_idx), float(activation_value), pattern,
        )

    def add_layer_full_activations(
        self,
        layer: int,
        active_features: np.ndarray,
        peak_vals: np.ndarray,
        peak_positions: np.ndarray,
        patterns: List[Tuple[np.ndarray, np.ndarray]],
        sample_idx: int,
    ):
        """Add full sparse patterns for all active features in a layer (batch).

        Args:
            layer: Layer index.
            active_features: 1-D array of active feature indices.
            peak_vals: Max activation value per feature (same length).
            peak_positions: Token position of the peak per feature.
            patterns: List of length len(active_features). Each entry is
                (tokens_int16, values_float16) parallel arrays — the full
                sparse heatmap for that feature on this input.
            sample_idx: Index of the sample in the dataset.
        """
        total_acts = self.total_activations
        for i in range(len(active_features)):
            fi = int(active_features[i])
            node = (layer, fi)
            total_acts[node] += 1
            self._add_sample(
                layer, fi, sample_idx,
                int(peak_positions[i]), float(peak_vals[i]), patterns[i],
            )

    # ---- vectorized ingest path ---------------------------------------------

    def _alloc_dense(self, num_features: int) -> Dict[str, np.ndarray]:
        B = self.num_bins
        return {
            "vmin": np.full(num_features, np.inf, dtype=np.float32),
            "vmax": np.full(num_features, -np.inf, dtype=np.float32),
            "total": np.zeros(num_features, dtype=np.int64),
            "bin_count": np.zeros((num_features, B), dtype=np.int64),
            "res_len": np.zeros((num_features, B), dtype=np.int16),
        }

    def _rebuild_dense_from_dicts(self, num_features: int):
        """One-time rebuild of dense state from the canonical dicts (resume)."""
        for (layer, fi), (lo, hi) in self.value_range.items():
            st = self._dense_state.setdefault(layer, self._alloc_dense(num_features))
            st["vmin"][fi] = lo
            st["vmax"][fi] = hi
        for (layer, fi), c in self.total_activations.items():
            st = self._dense_state.setdefault(layer, self._alloc_dense(num_features))
            st["total"][fi] = int(c)
        for (layer, fi), counts in self.bin_counts.items():
            st = self._dense_state.setdefault(layer, self._alloc_dense(num_features))
            for b, cc in counts.items():
                st["bin_count"][fi, b] = int(cc)
        for (layer, fi), bins in self.binned_samples.items():
            st = self._dense_state.setdefault(layer, self._alloc_dense(num_features))
            for b, recs in bins.items():
                st["res_len"][fi, b] = len(recs)

    def _dense_for_layer(self, layer: int, num_features: int) -> Dict[str, np.ndarray]:
        if not self._dense_state and (self.value_range or self.binned_samples):
            self._rebuild_dense_from_dicts(num_features)
        st = self._dense_state.get(layer)
        if st is None:
            st = self._alloc_dense(num_features)
            self._dense_state[layer] = st
        return st

    def _sync_dense_to_dicts(self):
        """Fold dense state back into the canonical dicts (before save/stats)."""
        for layer, st in self._dense_state.items():
            for fi in np.flatnonzero(st["total"]):
                node = (layer, int(fi))
                self.total_activations[node] = int(st["total"][fi])
                self.value_range[node] = (float(st["vmin"][fi]), float(st["vmax"][fi]))
                bc_row = st["bin_count"][fi]
                d = self.bin_counts[node]
                for b in np.flatnonzero(bc_row):
                    d[int(b)] = int(bc_row[b])

    def ingest_layer_grouped(
        self,
        layer: int,
        num_features: int,
        feats: np.ndarray,
        counts: np.ndarray,
        peak_vals: np.ndarray,
        peak_positions: np.ndarray,
        event_tokens: np.ndarray,
        event_values: np.ndarray,
        sample_idx: int,
    ):
        """Vectorized equivalent of add_layer_full_activations.

        Semantics are identical per record: update running min/max, log-bin the
        peak against the updated range, per-(feature,bin) reservoir of depth
        reservoir_per_bin with standard replacement. The wins: bin assignment
        and accept/replace decisions are computed for all features at once, and
        pattern arrays are materialized ONLY for accepted records (at steady
        state acceptance is rare, so this skips almost all per-feature work).

        Args:
            layer: layer index.
            num_features: transcoder width (dense state allocation).
            feats: (n,) unique active feature ids, ascending.
            counts: (n,) events per feature; np.cumsum gives group offsets into
                event_tokens/event_values (feature-major, tokens ascending).
            peak_vals: (n,) max value per feature (any float dtype).
            peak_positions: (n,) token position of the (first) max.
            event_tokens: (total_events,) absolute token positions.
            event_values: (total_events,) activation values.
            sample_idx: dataset row index.
        """
        n = len(feats)
        if n == 0:
            return
        st = self._dense_for_layer(layer, num_features)
        B = self.num_bins
        R = self.reservoir_per_bin
        v = peak_vals.astype(np.float64, copy=False)

        st["total"][feats] += 1
        nvm = np.minimum(st["vmin"][feats], v).astype(np.float32)
        nvx = np.maximum(st["vmax"][feats], v).astype(np.float32)
        st["vmin"][feats] = nvm
        st["vmax"][feats] = nvx

        # Bin index against the just-updated range (matches _get_bin_index).
        eps = 1e-10
        degenerate = nvx <= nvm
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.use_log_bins:
                lo = np.log(nvm.astype(np.float64) + eps)
                hi = np.log(nvx.astype(np.float64) + eps)
                normalized = (np.log(v + eps) - lo) / (hi - lo)
            else:
                normalized = (v - nvm) / (nvx - nvm)
        normalized = np.clip(np.nan_to_num(normalized), 0.0, 1.0)
        bins = np.minimum((normalized * B).astype(np.int64), B - 1)
        bins[degenerate] = B // 2

        cnt = st["bin_count"][feats, bins] + 1
        st["bin_count"][feats, bins] = cnt
        rl = st["res_len"][feats, bins]
        accept_new = rl < R
        accept_repl = ~accept_new & (np.random.random(n) < R / cnt)
        st["res_len"][feats, bins] = np.where(accept_new, rl + 1, rl).astype(np.int16)

        accepted = np.flatnonzero(accept_new | accept_repl)
        if len(accepted) == 0:
            return
        offsets = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        replace_idx = np.random.randint(0, R, size=len(accepted))
        for j, i in enumerate(accepted):
            s, e = offsets[i], offsets[i + 1]
            pattern = (
                event_tokens[s:e].astype(np.int16, copy=True),
                event_values[s:e].astype(np.float16, copy=True),
            )
            record = (sample_idx, int(peak_positions[i]), float(peak_vals[i]), pattern)
            bin_samples = self.binned_samples[(layer, int(feats[i]))][int(bins[i])]
            if accept_new[i]:
                bin_samples.append(record)
            else:
                bin_samples[replace_idx[j]] = record

    def finalize(self, free_bins: bool = False) -> Dict[Tuple[int, int], List[Tuple[int, int, float]]]:
        """Apply inverse-frequency weighting to select final samples per feature.

        For each feature:
        1. Pool all bin reservoirs
        2. Assign each sample weight w_i = 1 / n_b^alpha where n_b is the
           number of samples in its bin (from the reservoir, not total count)
        3. Normalize to probabilities p_i = w_i / sum(w_j)
        4. Sample N without replacement

        Args:
            free_bins: if True, drop each feature's reservoir from
                `binned_samples` right after selecting its final samples. This
                caps peak RAM at roughly the pre-finalize level instead of
                holding both reservoirs and final samples at once — important
                when merging many workers. Side effect: `binned_samples` is
                emptied, so reservoir-based stats (get_stats) become 0 after.

        Returns:
            Dict mapping (layer, feat_idx) to list of (sample_idx, peak_token_idx, peak_value, pattern)
        """
        self._final_samples = {}

        nodes = list(self.binned_samples.keys()) if free_bins else self.binned_samples.keys()
        for node in nodes:
            bins = self.binned_samples[node]
            # Pool all samples from all bins
            all_samples = []
            sample_bin_sizes = []  # n_b for each sample's bin
            for bin_idx, bin_samples in bins.items():
                n_b = len(bin_samples)
                for sample in bin_samples:
                    all_samples.append(sample)
                    sample_bin_sizes.append(n_b)

            n_total = len(all_samples)

            if n_total <= self.max_samples_per_feature:
                # Fewer samples than needed — keep all
                self._final_samples[node] = all_samples
            else:
                # Compute inverse-frequency weights: w_i = 1 / n_b^alpha
                bin_sizes = np.array(sample_bin_sizes, dtype=np.float64)
                weights = 1.0 / np.power(bin_sizes, self.alpha)
                probs = weights / weights.sum()

                # Sample without replacement
                chosen = np.random.choice(
                    n_total,
                    size=self.max_samples_per_feature,
                    replace=False,
                    p=probs,
                )
                self._final_samples[node] = [all_samples[i] for i in chosen]

            if free_bins:
                # Release this feature's reservoir now to cap peak memory.
                del self.binned_samples[node]

        self._finalized = True
        return self._final_samples

    @property
    def samples(self) -> Dict[Tuple[int, int], List[Tuple[int, int, float]]]:
        """Get final samples. Calls finalize() automatically if needed."""
        if self._final_samples is not None:
            return self._final_samples
        # Before finalize, return raw pooled reservoir samples
        flattened = defaultdict(list)
        for node, bins in self.binned_samples.items():
            for bin_samples in bins.values():
                flattened[node].extend(bin_samples)
        return dict(flattened)

    def get_stats(self) -> Dict:
        """Get statistics about the sampler."""
        self._sync_dense_to_dicts()
        num_features = len(self.binned_samples)
        total_reservoir = sum(
            len(samples)
            for bins in self.binned_samples.values()
            for samples in bins.values()
        )

        total_final = 0
        if self._final_samples is not None:
            total_final = sum(len(s) for s in self._final_samples.values())

        activation_counts = list(self.total_activations.values())

        # Bin occupancy + pattern length stats
        bin_fill_rates = []
        pattern_len_sum = 0
        pattern_len_count = 0
        for node, bins in self.binned_samples.items():
            for bin_idx, samples in bins.items():
                bin_fill_rates.append(len(samples) / self.reservoir_per_bin)
                for rec in samples:
                    pattern_len_sum += len(rec[3][0])
                    pattern_len_count += 1

        avg_pattern_length = (
            pattern_len_sum / pattern_len_count if pattern_len_count > 0 else 0.0
        )

        return {
            "num_features_tracked": num_features,
            "total_reservoir_samples": total_reservoir,
            "total_final_samples": total_final,
            "finalized": self._finalized,
            "avg_reservoir_per_feature": total_reservoir / num_features if num_features > 0 else 0,
            "total_activations_seen": sum(activation_counts),
            "avg_activations_per_feature": np.mean(activation_counts) if activation_counts else 0,
            "num_bins": self.num_bins,
            "alpha": self.alpha,
            "reservoir_per_bin": self.reservoir_per_bin,
            "avg_bin_fill_rate": np.mean(bin_fill_rates) if bin_fill_rates else 0,
            "avg_pattern_length": avg_pattern_length,
            "schema_version": self.SCHEMA_VERSION,
        }

    def get_feature_samples(
        self,
        layer: int,
        feature_idx: int,
        sort_by_value: bool = True
    ) -> List[Tuple[int, int, float]]:
        """Get samples for a specific feature (finalized if available)."""
        node = (layer, feature_idx)

        if self._final_samples is not None:
            samples = self._final_samples.get(node, [])
        else:
            bins = self.binned_samples.get(node, {})
            samples = []
            for bin_samples in bins.values():
                samples.extend(bin_samples)

        if sort_by_value:
            return sorted(samples, key=lambda x: x[2], reverse=True)
        return samples

    def get_bin_distribution(self, layer: int, feature_idx: int) -> Dict[int, int]:
        """Get the sample distribution across bins for a feature."""
        node = (layer, feature_idx)
        bins = self.binned_samples.get(node, {})
        return {bin_idx: len(samples) for bin_idx, samples in bins.items()}

    def get_top_activations(self, k: int = 100) -> List[Tuple[int, int, int, int, float]]:
        """Get the top-k strongest activations across all features.

        Returns 5-tuples: (layer, feature_idx, sample_idx, peak_token_idx, peak_value).
        """
        source = self._final_samples if self._final_samples is not None else self.samples
        all_activations = []
        for (layer, feature_idx), samples in source.items():
            for rec in samples:
                sample_idx, peak_tok, peak_val = rec[0], rec[1], rec[2]
                all_activations.append(
                    (layer, feature_idx, sample_idx, peak_tok, peak_val)
                )
        all_activations.sort(key=lambda x: x[4], reverse=True)
        return all_activations[:k]

    @staticmethod
    def _pack_records(records: List[Tuple]) -> Dict[str, np.ndarray]:
        """Pack a list of records into CSR-style numpy arrays.

        Each record is (sample_idx, peak_token, peak_value, (toks, vals))
        with toks: int16[L], vals: float16[L]. Patterns are concatenated
        into a single CSR — one numpy header per bin instead of per record.
        """
        n = len(records)
        sample_ids = np.empty(n, dtype=np.int32)
        peak_tokens = np.empty(n, dtype=np.int16)
        peak_values = np.empty(n, dtype=np.float32)  # f32: peaks can exceed f16 range
        offsets = np.empty(n + 1, dtype=np.int32)
        offsets[0] = 0
        for i, rec in enumerate(records):
            offsets[i + 1] = offsets[i] + len(rec[3][0])
            sample_ids[i] = rec[0]
            peak_tokens[i] = rec[1]
            peak_values[i] = rec[2]
        if n > 0:
            pattern_tokens = np.concatenate([rec[3][0] for rec in records])
            pattern_values = np.concatenate([rec[3][1] for rec in records])
        else:
            pattern_tokens = np.empty(0, dtype=np.int16)
            pattern_values = np.empty(0, dtype=np.float16)
        return {
            "sample_ids": sample_ids,
            "peak_tokens": peak_tokens,
            "peak_values": peak_values,
            "offsets": offsets,
            "pattern_tokens": pattern_tokens,
            "pattern_values": pattern_values,
        }

    @staticmethod
    def _unpack_records(packed: Dict[str, np.ndarray]) -> List[Tuple]:
        """Inverse of _pack_records: pattern returned as (int16, float16) arrays."""
        sample_ids = packed["sample_ids"]
        peak_tokens = packed["peak_tokens"]
        peak_values = packed["peak_values"]
        offsets = packed["offsets"]
        ptokens = packed["pattern_tokens"]
        pvalues = packed["pattern_values"]
        n = len(sample_ids)
        out: List[Tuple] = []
        for i in range(n):
            s, e = int(offsets[i]), int(offsets[i + 1])
            pattern = (ptokens[s:e].copy(), pvalues[s:e].copy())
            out.append(
                (int(sample_ids[i]), int(peak_tokens[i]), float(peak_values[i]), pattern)
            )
        return out

    def _pack_dict_of_bins(
        self, src: Dict[Tuple[int, int], Dict[int, List[Tuple]]]
    ) -> Dict[Tuple[int, int], Dict[int, Dict[str, np.ndarray]]]:
        return {
            node: {bin_idx: self._pack_records(records)
                   for bin_idx, records in bins.items()}
            for node, bins in src.items()
        }

    def _pack_flat_dict(
        self, src: Dict[Tuple[int, int], List[Tuple]]
    ) -> Dict[Tuple[int, int], Dict[str, np.ndarray]]:
        return {node: self._pack_records(records) for node, records in src.items()}

    def save(self, output_path: Path, format: str = "pickle"):
        """Save the sampler to disk as a per-layer directory. Schema v2.

        Layout (output_path is a directory):
          meta.pkl            global config + sorted layer ids
          layer_{L:02d}.pkl   self-contained per-layer dump: its packed records
                              plus that layer's value_range / total_activations /
                              bin_counts subsets

        Per-layer files keep each layer independently loadable, so merging can
        process one layer at a time (memory ~ one layer, not the whole model).

        Two modes, decided by self._finalized:
          - Final (finalized=True): each layer file holds final_samples_packed.
          - Checkpoint (finalized=False): each layer file holds
            binned_samples_packed so the run can be resumed.
        Records are CSR-packed numpy arrays (see _pack_records).
        """
        if format != "pickle":
            raise ValueError(f"Unknown format: {format}")
        self._sync_dense_to_dicts()
        output_dir = Path(output_path)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Pre-group every per-(layer,feature) structure by layer (one pass each).
        record_src = self._final_samples if self._finalized else self.binned_samples
        rec_by_layer: Dict[int, dict] = defaultdict(dict)
        for (layer, feat), val in record_src.items():
            rec_by_layer[layer][feat] = val
        vr_by_layer: Dict[int, dict] = defaultdict(dict)
        for (layer, feat), v in self.value_range.items():
            vr_by_layer[layer][feat] = v
        ta_by_layer: Dict[int, dict] = defaultdict(dict)
        for (layer, feat), v in self.total_activations.items():
            ta_by_layer[layer][feat] = int(v)
        bc_by_layer: Dict[int, dict] = defaultdict(dict)
        for (layer, feat), counts in self.bin_counts.items():
            bc_by_layer[layer][feat] = dict(counts)

        layers = sorted(
            set(rec_by_layer) | set(vr_by_layer) | set(ta_by_layer) | set(bc_by_layer)
        )

        meta = {
            "schema_version": self.SCHEMA_VERSION,
            "max_samples_per_feature": self.max_samples_per_feature,
            "num_bins": self.num_bins,
            "alpha": self.alpha,
            "reservoir_per_bin": self.reservoir_per_bin,
            "use_log_bins": self.use_log_bins,
            "finalized": self._finalized,
            "layers": layers,
        }
        with open(output_dir / "meta.pkl", "wb") as f:
            pickle.dump(meta, f, protocol=pickle.HIGHEST_PROTOCOL)

        for layer in layers:
            layer_data = {
                "finalized": self._finalized,
                "value_range": vr_by_layer.get(layer, {}),
                "total_activations": ta_by_layer.get(layer, {}),
                "bin_counts": bc_by_layer.get(layer, {}),
            }
            if self._finalized:
                layer_data["final_samples_packed"] = {
                    feat: self._pack_records(records)
                    for feat, records in rec_by_layer.get(layer, {}).items()
                }
            else:
                layer_data["binned_samples_packed"] = {
                    feat: {b: self._pack_records(recs) for b, recs in bins.items()}
                    for feat, bins in rec_by_layer.get(layer, {}).items()
                }
            with open(output_dir / f"layer_{layer:02d}.pkl", "wb") as f:
                pickle.dump(layer_data, f, protocol=pickle.HIGHEST_PROTOCOL)

        print(f"Saved feature samples to {output_dir} ({len(layers)} layers)")
        print(f"Stats: {self.get_stats()}")

    # ---- loading -----------------------------------------------------------

    @classmethod
    def _new_from_meta(cls, meta: dict) -> "BinnedFeatureActivationSampler":
        version = meta.get("schema_version", 1)
        if version != cls.SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported schema_version={version}; this loader expects "
                f"v{cls.SCHEMA_VERSION}. Re-run sampling with the current code."
            )
        return cls(
            max_samples_per_feature=meta["max_samples_per_feature"],
            num_bins=meta["num_bins"],
            alpha=meta.get("alpha", 0.9),
            reservoir_per_bin=meta.get("reservoir_per_bin", 30),
            use_log_bins=meta["use_log_bins"],
        )

    @classmethod
    def read_meta(cls, input_dir: Path) -> dict:
        """Read just the global meta.pkl of a per-layer directory."""
        with open(Path(input_dir) / "meta.pkl", "rb") as f:
            return pickle.load(f)

    @classmethod
    def load_layer_packed(cls, input_dir: Path, layer: int) -> dict:
        """Return one layer's raw (still-packed) dump without unpacking records.

        Used by the streaming merge to touch a single layer at a time.
        """
        with open(Path(input_dir) / f"layer_{layer:02d}.pkl", "rb") as f:
            return pickle.load(f)

    @classmethod
    def load(cls, input_path: Path, format: str = "pickle") -> "BinnedFeatureActivationSampler":
        """Load a sampler. Accepts a per-layer directory (new) or a single
        pickle file (legacy single-file format) for backward compatibility."""
        if format != "pickle":
            raise ValueError(f"Unknown format: {format}")
        path = Path(input_path)
        if path.is_dir():
            return cls._load_dir(path)
        return cls._load_single_file(path)

    @classmethod
    def _load_dir(cls, input_dir: Path) -> "BinnedFeatureActivationSampler":
        meta = cls.read_meta(input_dir)
        sampler = cls._new_from_meta(meta)
        binned = defaultdict(lambda: defaultdict(list))
        final: Dict[Tuple[int, int], List[Tuple]] = {}
        finalized = bool(meta.get("finalized", False))

        for layer in meta["layers"]:
            ld = cls.load_layer_packed(input_dir, layer)
            for feat, v in ld.get("value_range", {}).items():
                sampler.value_range[(layer, feat)] = v
            for feat, c in ld.get("total_activations", {}).items():
                sampler.total_activations[(layer, feat)] = int(c)
            for feat, counts in ld.get("bin_counts", {}).items():
                for b, cc in counts.items():
                    sampler.bin_counts[(layer, feat)][b] = cc
            if ld.get("finalized"):
                for feat, packed in ld.get("final_samples_packed", {}).items():
                    final[(layer, feat)] = cls._unpack_records(packed)
            else:
                for feat, bins in ld.get("binned_samples_packed", {}).items():
                    for b, packed in bins.items():
                        binned[(layer, feat)][b] = cls._unpack_records(packed)

        if finalized:
            sampler._final_samples = final
            sampler._finalized = True
        else:
            sampler.binned_samples = binned
            sampler._finalized = False
        return sampler

    @classmethod
    def _load_single_file(cls, input_path: Path) -> "BinnedFeatureActivationSampler":
        """Legacy single-file reader (pre per-layer format)."""
        with open(input_path, "rb") as f:
            data = pickle.load(f)

        version = data.get("schema_version", 1)
        if version != cls.SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported schema_version={version}; this loader expects "
                f"v{cls.SCHEMA_VERSION}. Re-run sampling with the current code."
            )

        sampler = cls(
            max_samples_per_feature=data["max_samples_per_feature"],
            num_bins=data["num_bins"],
            alpha=data.get("alpha", 0.9),
            reservoir_per_bin=data.get("reservoir_per_bin", 30),
            use_log_bins=data["use_log_bins"],
        )
        binned = defaultdict(lambda: defaultdict(list))
        packed_binned = data.get("binned_samples_packed")
        if packed_binned is not None:
            for node, bins in packed_binned.items():
                for bin_idx, packed in bins.items():
                    binned[node][bin_idx] = cls._unpack_records(packed)
        sampler.binned_samples = binned

        packed_final = data.get("final_samples_packed")
        if packed_final is not None:
            sampler._final_samples = {
                node: cls._unpack_records(packed)
                for node, packed in packed_final.items()
            }
            sampler._finalized = True
        else:
            sampler._finalized = bool(data.get("finalized", False))

        sampler.value_range = data["value_range"]
        sampler.total_activations = defaultdict(int, data["total_activations"])
        sampler.bin_counts = defaultdict(
            lambda: defaultdict(int),
            {k: defaultdict(int, v) for k, v in data["bin_counts"].items()}
        )
        return sampler
