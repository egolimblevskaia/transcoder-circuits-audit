"""Corpus loading + stream-time source selection shared by the sampling workers,
and the feature-page builders."""
from pathlib import Path

from datasets import load_dataset, load_from_disk


def load_dataset_auto(dataset_path: str, split: str = "train"):
    path = Path(dataset_path)
    if path.exists():
        print(f"Loading local dataset from: {dataset_path}")
        return load_from_disk(dataset_path)
    print(f"Loading HuggingFace dataset: {dataset_path} (split={split})")
    return load_dataset(dataset_path, split=split)


def filter_sources(dataset, exclude_labels=None, exclude_prefixes=None):
    """Drop rows whose `label` is in exclude_labels or starts with one of
    exclude_prefixes (both comma-separated strings).

    Deterministic and in-memory (no cache file, so parallel workers do not race
    on a shared cache): every worker computes the identical subset in the same
    order, so shard indices stay consistent across workers.
    """
    excl = set(x for x in (exclude_labels or "").split(",") if x)
    pref = tuple(x for x in (exclude_prefixes or "").split(",") if x)
    if (excl or pref) and "label" in getattr(dataset, "column_names", []):
        before = len(dataset)
        dataset = dataset.filter(
            lambda lab: (lab not in excl) and not (lab.startswith(pref) if pref else False),
            input_columns=["label"], load_from_cache_file=False)
        print(f"[source filter] dropped labels={sorted(excl)} prefixes={list(pref)}: "
              f"{before} -> {len(dataset)} rows")
    elif excl or pref:
        print("[source filter] WARNING: dataset has no `label` column; no filtering applied")
    return dataset
