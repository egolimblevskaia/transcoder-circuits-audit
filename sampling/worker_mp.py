#!/usr/bin/env python3
"""Parallel-ingest activation sampling worker.

Same sampling semantics as worker.py, restructured for CPU
parallelism: with the sequential worker most of the batch time is spent in
single-threaded CPU ingest while the GPU idles. Here:

  - N ingest processes each own a DISJOINT set of layers (sampler state is
    keyed by (layer, feature) and saved per layer, so sharding by layer needs
    no locks and produces save files identical in format to the sequential
    worker: layer_XX.pkl + meta.pkl).
  - Activations move via a double-buffered SharedMemory block (zero-copy reads
    in children; no pickling of the ~13 GB/batch tensor).
  - The GPU extracts batch N+1 while the children ingest batch N.

Output/checkpoint layout matches the sequential worker, so merge tooling and
resume work unchanged. Children never import torch (numpy only).
"""

import gc
import sys
import os
import shutil
import pickle
import json
import time
import argparse
from datetime import datetime
from multiprocessing import get_context
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

N_SLOTS = 2  # double buffering


# --------------------------------------------------------------------------
# Ingest child process: owns a subset of layers and their sampler state.
# --------------------------------------------------------------------------

def _child_save_layers(sampler, out_dir: Path, layers, finalized: bool):
    """Write this child's layer_XX.pkl files (format of BinnedFeature-
    ActivationSampler.save, which writes per-layer files; meta.pkl is written
    by the parent so it lists ALL layers)."""
    from collections import defaultdict
    out_dir.mkdir(parents=True, exist_ok=True)
    sampler._sync_dense_to_dicts()  # dense fast-path state -> canonical dicts
    record_src = sampler._final_samples if finalized else sampler.binned_samples
    rec_by_layer = defaultdict(dict)
    for (layer, feat), val in record_src.items():
        rec_by_layer[layer][feat] = val
    vr_by_layer = defaultdict(dict)
    for (layer, feat), v in sampler.value_range.items():
        vr_by_layer[layer][feat] = v
    ta_by_layer = defaultdict(dict)
    for (layer, feat), v in sampler.total_activations.items():
        ta_by_layer[layer][feat] = int(v)
    bc_by_layer = defaultdict(dict)
    for (layer, feat), counts in sampler.bin_counts.items():
        bc_by_layer[layer][feat] = dict(counts)

    for layer in layers:
        layer_data = {
            "finalized": finalized,
            "value_range": vr_by_layer.get(layer, {}),
            "total_activations": ta_by_layer.get(layer, {}),
            "bin_counts": bc_by_layer.get(layer, {}),
        }
        if finalized:
            layer_data["final_samples_packed"] = {
                feat: sampler._pack_records(records)
                for feat, records in rec_by_layer.get(layer, {}).items()
            }
        else:
            layer_data["binned_samples_packed"] = {
                feat: {b: sampler._pack_records(recs) for b, recs in bins.items()}
                for feat, bins in rec_by_layer.get(layer, {}).items()
            }
        with open(out_dir / f"layer_{layer:02d}.pkl", "wb") as f:
            pickle.dump(layer_data, f, protocol=pickle.HIGHEST_PROTOCOL)


def _child_load_layers(sampler, ckpt_dir: Path, layers):
    """Load this child's layers from a checkpoint dir (inverse of the above)."""
    from collections import defaultdict
    cls = type(sampler)
    binned = defaultdict(lambda: defaultdict(list))
    for layer in layers:
        p = Path(ckpt_dir) / f"layer_{layer:02d}.pkl"
        if not p.exists():
            continue
        ld = cls.load_layer_packed(ckpt_dir, layer)
        for feat, v in ld.get("value_range", {}).items():
            sampler.value_range[(layer, feat)] = v
        for feat, c in ld.get("total_activations", {}).items():
            sampler.total_activations[(layer, feat)] = int(c)
        for feat, counts in ld.get("bin_counts", {}).items():
            for b, cc in counts.items():
                sampler.bin_counts[(layer, feat)][b] = cc
        for feat, bins in ld.get("binned_samples_packed", {}).items():
            for b, packed in bins.items():
                binned[(layer, feat)][b] = cls._unpack_records(packed)
    for node, bins in binned.items():
        sampler.binned_samples[node] = bins


def ingest_child(child_id, layers, cfg, shm_name, task_q, ack_q):
    """Consume batches from shared memory; ingest only `layers`.

    Protocol (task_q):
      ("batch", slot, sample_indices, seq_lens, bs, seq_dim)
      ("checkpoint", path)   -> save non-finalized layer files, ack
      ("finalize", path)     -> finalize + save final layer files, ack stats
      ("stop",)
    Every message is acked on ack_q as (child_id, kind, payload).
    """
    shm = SharedMemory(name=shm_name)
    F = cfg["num_features"]
    buf = np.ndarray(
        (N_SLOTS, cfg["max_batch"], cfg["num_layers"], cfg["max_len"], F),
        dtype=np.float16, buffer=shm.buf)

    packed = cfg.get("sampler_impl", "packed") == "packed"
    if packed:
        from sampling.packed_sampler import PackedShardSampler
        sampler = PackedShardSampler(
            num_features=F, layers=layers,
            max_samples_per_feature=cfg["max_samples_per_feature"],
            num_bins=cfg["num_bins"], alpha=cfg["alpha"],
            reservoir_per_bin=cfg["reservoir_per_bin"],
            pattern_cap=cfg.get("pattern_cap", 48), use_log_bins=True)
        if cfg.get("resume_ckpt"):
            sampler.checkpoint_load_layers(Path(cfg["resume_ckpt"]))
    else:
        from sampling.feature_sampler import BinnedFeatureActivationSampler
        sampler = BinnedFeatureActivationSampler(
            max_samples_per_feature=cfg["max_samples_per_feature"],
            num_bins=cfg["num_bins"],
            alpha=cfg["alpha"],
            reservoir_per_bin=cfg["reservoir_per_bin"],
            use_log_bins=True,
        )
        if cfg.get("resume_ckpt"):
            _child_load_layers(sampler, Path(cfg["resume_ckpt"]), layers)

    gc.collect(); gc.freeze(); gc.disable()

    while True:
        msg = task_q.get()
        kind = msg[0]
        if kind == "batch":
            _, slot, sample_indices, seq_lens, bs, seq_dim = msg
            nnz = 0
            t0 = time.time()
            for b in range(bs):
                seq_len = seq_lens[b]
                if seq_len <= 1:
                    continue
                for L in layers:
                    layer_acts = buf[slot, b, L, 1:seq_len, :]
                    feat_idx, local_tok_idx = np.where(
                        np.ascontiguousarray(layer_acts.T) > 0)
                    nnz += len(feat_idx)
                    if len(feat_idx) == 0:
                        continue
                    vals = layer_acts[local_tok_idx, feat_idx]
                    abs_tok_idx = local_tok_idx + 1
                    boundary = np.flatnonzero(np.diff(feat_idx)) + 1
                    group_starts = np.r_[0, boundary]
                    counts = np.diff(np.r_[group_starts, len(feat_idx)])
                    unique_feats = feat_idx[group_starts]
                    peak_vals = np.maximum.reduceat(vals, group_starts)
                    is_peak = vals == np.repeat(peak_vals, counts)
                    peak_event_idx = np.flatnonzero(is_peak)
                    _, first_per_group = np.unique(
                        feat_idx[peak_event_idx], return_index=True)
                    peak_positions = abs_tok_idx[peak_event_idx[first_per_group]]
                    sampler.ingest_layer_grouped(
                        layer=L, num_features=F, feats=unique_feats,
                        counts=counts, peak_vals=peak_vals,
                        peak_positions=peak_positions,
                        event_tokens=abs_tok_idx, event_values=vals,
                        sample_idx=sample_indices[b],
                    )
            ack_q.put((child_id, "batch", {"slot": slot, "nnz": nnz,
                                           "secs": time.time() - t0}))
        elif kind == "checkpoint":
            if packed:
                sampler.checkpoint_save_layers(Path(msg[1]))
            else:
                _child_save_layers(sampler, Path(msg[1]), layers, finalized=False)
            gc.collect(); gc.freeze()
            ack_q.put((child_id, "checkpoint", None))
        elif kind == "finalize":
            if packed:
                st = sampler.stats()
                sampler.finalize_and_save_layers(Path(msg[1]))
                total_final = 0
                for L in layers:
                    r = sampler.res[L]
                    per_feat = (r.slot_ref >= 0).sum(axis=(1, 2))
                    total_final += int(np.minimum(
                        per_feat, cfg["max_samples_per_feature"]).sum())
                ack_q.put((child_id, "finalize", {
                    "num_features_tracked": st["num_features_tracked"],
                    "total_reservoir_samples": st["total_reservoir_samples"],
                    "total_final_samples": total_final,
                    "total_activations_seen": st["total_activations_seen"],
                }))
            else:
                sampler.finalize()
                _child_save_layers(sampler, Path(msg[1]), layers, finalized=True)
                n_feats = len({k for k in sampler.total_activations})
                total_res = sum(len(s) for bins in sampler.binned_samples.values()
                                for s in bins.values())
                total_final = sum(len(s) for s in sampler._final_samples.values())
                total_acts = sum(sampler.total_activations.values())
                ack_q.put((child_id, "finalize", {
                    "num_features_tracked": n_feats,
                    "total_reservoir_samples": total_res,
                    "total_final_samples": total_final,
                    "total_activations_seen": int(total_acts),
                }))
        elif kind == "stop":
            break
    shm.close()


# --------------------------------------------------------------------------
# Parent: model, GPU extraction, orchestration.
# --------------------------------------------------------------------------

def host_rss_gb(pids) -> float:
    total = 0
    for pid in pids:
        try:
            with open(f"/proc/{pid}/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        total += int(line.split()[1])
                        break
        except Exception:
            pass
    return total / 1e6


def split_layers(num_layers, n_procs):
    """Contiguous, near-equal layer ranges per child."""
    base, rem = divmod(num_layers, n_procs)
    out, start = [], 0
    for i in range(n_procs):
        size = base + (1 if i < rem else 0)
        out.append(list(range(start, start + size)))
        start += size
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Parallel-ingest activation sampling worker",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--dataset-split", type=str, default="train")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--worker-id", type=int, default=None)
    parser.add_argument("--total-workers", type=int, default=None)
    parser.add_argument("--max-samples-per-feature", type=int, default=100)
    parser.add_argument("--reservoir-per-bin", type=int, default=8)
    parser.add_argument("--num-bins", type=int, default=20)
    parser.add_argument("--checkpoint-every-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--model", type=str, required=True,
                        help="model registry key in sampling/models.py, e.g. gemma-3-4b-it-nnsight, "
                             "qwen-3-8b-mgpu, qwen-3-14b-mgpu, llama-3.3-70b-mgpu")
    parser.add_argument("--model-path", type=str, default=None,
                        help="override the registry hf_model weights (keep its "
                             "transcoders/num_layers); used to sample a merged "
                             "organism through the base model's transcoders")
    parser.add_argument("--exclude-labels", type=str, default=None,
                        help="comma-separated exact `label` values to drop")
    parser.add_argument("--exclude-label-prefixes", type=str, default=None,
                        help="comma-separated `label` prefixes to drop (e.g. auditbench_)")
    parser.add_argument("--ingest-procs", type=int, default=4)
    parser.add_argument("--sampler-impl", type=str, default="packed",
                        choices=["packed", "dict"],
                        help="packed = columnar arenas (~5x less RAM than "
                             "the dict reservoir)")
    parser.add_argument("--pattern-cap", type=int, default=48,
                        help="keep top-K pattern tokens by value (packed only)")
    parser.add_argument("--wandb-mode", type=str, default="disabled",
                        choices=["online", "offline", "disabled"])
    args = parser.parse_args()

    import torch
    import wandb
    from sampling.models import (
        MODEL_CONFIGS, get_slurm_info, compute_shard_indices,
        load_sharded_nnsight_model, get_activations_nnsight)
    from corpus.load import load_dataset_auto, filter_sources
    from sampling.chat_templating import render as render_messages

    slurm_worker_id, slurm_total_workers, job_id = get_slurm_info()
    worker_id = args.worker_id if args.worker_id is not None else slurm_worker_id
    total_workers = args.total_workers if args.total_workers is not None else slurm_total_workers
    if worker_id is None or total_workers is None:
        print("ERROR: need --worker-id/--total-workers or SLURM env vars")
        sys.exit(1)

    cfg_model = MODEL_CONFIGS[args.model]
    assert cfg_model.get("backend") == "nnsight", "mp worker supports nnsight configs only"
    if args.model_path:
        # keep transcoders/num_layers/multi_gpu, swap only the weights so a merged
        # organism is sampled through the base model's transcoders (as the diff
        # pages do).
        cfg_model = {**cfg_model, "hf_model": args.model_path}
        print(f"[model-path override] hf_model -> {args.model_path}")

    output_base = Path(args.output_dir)
    worker_dir = output_base / f"worker_{worker_id:03d}"
    worker_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"MP Sampling Worker {worker_id}/{total_workers}  "
          f"(ingest procs: {args.ingest_procs})")
    print("=" * 80)

    wandb.init(
        entity=os.environ.get("WANDB_ENTITY"), project=os.environ.get("WANDB_PROJECT", "activation_sampling"),
        name=f"mp_worker_{worker_id:03d}", group=f"job_{job_id}",
        resume="allow", mode=args.wandb_mode,
        settings=wandb.Settings(init_timeout=300),
        config={**vars(args), "worker_id": worker_id,
                "total_workers": total_workers, "job_id": job_id, "mp": True})

    print("Loading model + transcoders...")
    t0 = time.time()
    model = load_sharded_nnsight_model(
        cfg_model["hf_model"], cfg_model["transcoder_set"], dtype=torch.bfloat16)
    num_layers = model.cfg.n_layers
    ts = model.transcoders
    ts_mod = ts._module if hasattr(ts, "_module") else ts
    num_features = ts_mod.transcoders[0].W_enc.shape[0]
    print(f"Model loaded in {time.time() - t0:.1f}s "
          f"({num_layers} layers, {num_features} features/layer)")
    # The per-sample slice acts[1:seq_len] assumes RIGHT padding. circuit-
    # tracer/nnsight may configure the tokenizer for left padding (generation
    # convention), which silently counts pad-position activations and drops
    # content tails — and scales with batch size (bs=4 vs bs=2 gave 178.5M vs
    # 135.6M activation records on identical data). Force right padding.
    print(f"tokenizer.padding_side as loaded: {model.tokenizer.padding_side}")
    model.tokenizer.padding_side = "right"

    dataset = load_dataset_auto(args.dataset, args.dataset_split)
    dataset = filter_sources(dataset, args.exclude_labels, args.exclude_label_prefixes)
    total_samples = len(dataset)
    messages_mode = "messages" in getattr(dataset, "column_names", []) \
        and "text" not in getattr(dataset, "column_names", [])
    start_idx, end_idx = compute_shard_indices(total_samples, worker_id, total_workers)
    if args.max_samples is not None:
        end_idx = min(end_idx, start_idx + args.max_samples)
    shard_size = end_idx - start_idx
    print(f"Worker {worker_id}: [{start_idx}, {end_idx}) = {shard_size} samples "
          f"({'messages' if messages_mode else 'text'} mode)")

    # Resume bookkeeping (same meta.json contract as the sequential worker)
    ckpt_dir = worker_dir / "sampler_checkpoint"
    ckpt_meta = worker_dir / "sampler_checkpoint.meta.json"
    resume_from, total_tokens, samples_processed = start_idx, 0, 0
    resume_ckpt = None
    if ckpt_dir.is_dir() and (ckpt_dir / "meta.pkl").exists() and ckpt_meta.exists():
        try:
            with open(ckpt_meta) as f:
                meta = json.load(f)
            if (meta.get("worker_id") == worker_id
                    and meta.get("total_workers") == total_workers
                    and meta.get("start_idx") == start_idx
                    and meta.get("end_idx") == end_idx):
                resume_from = int(meta["next_sample_idx"])
                total_tokens = int(meta["total_tokens"])
                samples_processed = int(meta["samples_processed"])
                resume_ckpt = str(ckpt_dir)
                print(f"Resuming from {ckpt_dir} at sample {resume_from}")
            else:
                print("Checkpoint shard mismatch — starting fresh.")
        except Exception as e:
            print(f"Checkpoint load failed ({e}) — starting fresh.")

    # Shared memory + children
    max_batch = args.batch_size
    shm_bytes = N_SLOTS * max_batch * num_layers * args.max_length * num_features * 2
    print(f"Allocating shared memory: {shm_bytes / 1e9:.1f} GB ({N_SLOTS} slots)")
    shm = SharedMemory(create=True, size=shm_bytes)
    shm_np = np.ndarray(
        (N_SLOTS, max_batch, num_layers, args.max_length, num_features),
        dtype=np.float16, buffer=shm.buf)

    sampler_cfg = {
        "num_features": num_features, "num_layers": num_layers,
        "max_batch": max_batch, "max_len": args.max_length,
        "max_samples_per_feature": args.max_samples_per_feature,
        "num_bins": args.num_bins, "alpha": 0.9,
        "reservoir_per_bin": args.reservoir_per_bin,
        "resume_ckpt": resume_ckpt,
        "sampler_impl": args.sampler_impl,
        "pattern_cap": args.pattern_cap,
    }
    mp = get_context("spawn")
    layer_split = split_layers(num_layers, args.ingest_procs)
    task_qs, procs = [], []
    ack_q = mp.Queue()
    for i, layers in enumerate(layer_split):
        tq = mp.Queue()
        p = mp.Process(target=ingest_child,
                       args=(i, layers, sampler_cfg, shm.name, tq, ack_q),
                       daemon=True)
        p.start()
        task_qs.append(tq)
        procs.append(p)
    print(f"Started {len(procs)} ingest children: "
          f"{[f'{l[0]}-{l[-1]}' for l in layer_split]}")
    child_pids = [p.pid for p in procs]

    def broadcast(msg):
        for tq in task_qs:
            tq.put(msg)

    def ack_get():
        """ack_q.get that detects dead children (an OOM-killed child would
        otherwise hang the parent forever — seen in run 235223)."""
        import queue as _q
        while True:
            try:
                return ack_q.get(timeout=60)
            except _q.Empty:
                dead = [i for i, p in enumerate(procs) if not p.is_alive()]
                if dead:
                    print(f"\nFATAL: ingest child(ren) {dead} died "
                          f"(OOM-killed?). Aborting so SLURM records a failure.")
                    raise SystemExit(1)

    def collect_acks(kind):
        out = {}
        for _ in range(len(procs)):
            cid, k, payload = ack_get()
            assert k == kind, f"expected {kind} ack, got {k}"
            out[cid] = payload
        return out

    ckpt_every = args.checkpoint_every_samples or max(1, shard_size // 5)
    print(f"Checkpoint every {ckpt_every} samples")

    def do_checkpoint(next_sample_idx):
        tmp_dir = worker_dir / "sampler_checkpoint.tmp"
        shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True)
        broadcast(("checkpoint", str(tmp_dir)))
        collect_acks("checkpoint")
        with open(tmp_dir / "meta.pkl", "wb") as f:
            pickle.dump({
                "schema_version": 2,
                "max_samples_per_feature": args.max_samples_per_feature,
                "num_bins": args.num_bins, "alpha": 0.9,
                "reservoir_per_bin": args.reservoir_per_bin,
                "use_log_bins": True, "finalized": False,
                "layers": sorted(
                    int(p.stem.split("_")[-1])
                    for pat in ("layer_*.pkl", "packed_layer_*.npz")
                    for p in tmp_dir.glob(pat)),
            }, f, protocol=pickle.HIGHEST_PROTOCOL)
        with open(worker_dir / "sampler_checkpoint.meta.json.tmp", "w") as f:
            json.dump({"worker_id": worker_id, "total_workers": total_workers,
                       "start_idx": start_idx, "end_idx": end_idx,
                       "next_sample_idx": next_sample_idx,
                       "total_tokens": total_tokens,
                       "samples_processed": samples_processed}, f)
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        os.replace(tmp_dir, ckpt_dir)
        os.replace(worker_dir / "sampler_checkpoint.meta.json.tmp", ckpt_meta)
        print(f"\n  [ckpt] next_sample_idx={next_sample_idx}")

    # Main loop: extract batch into a free slot, hand to children, overlap.
    remaining = end_idx - resume_from
    num_batches = (remaining + args.batch_size - 1) // args.batch_size
    print(f"Processing {remaining} samples in {num_batches} batches of {args.batch_size}")
    from tqdm.auto import tqdm
    pbar = tqdm(total=shard_size, initial=samples_processed, desc=f"Worker {worker_id}")

    gc.collect(); gc.freeze(); gc.disable()
    total_start = time.time()
    total_nnz = 0
    t_extract = t_wait = 0.0
    in_flight = {}          # slot -> (n_samples, batch_end)
    pending_acks = 0
    last_ckpt_at = samples_processed
    stats_log_interval = 10

    # Acks from different slots interleave when 2 batches are in flight —
    # count per-slot acks; a slot frees once all children acked it.
    slot_acks = {s: 0 for s in range(N_SLOTS)}

    def drain_one():
        nonlocal total_nnz, samples_processed, pending_acks
        while True:
            cid, k, payload = ack_get()
            assert k == "batch"
            total_nnz += payload["nnz"]
            slot = payload["slot"]
            slot_acks[slot] += 1
            if slot_acks[slot] == len(procs):
                slot_acks[slot] = 0
                n_samples, _ = in_flight.pop(slot)
                samples_processed += n_samples
                pending_acks -= 1
                pbar.update(n_samples)
                return slot

    free_slots = list(range(N_SLOTS))
    with torch.inference_mode():
        for batch_idx in range(num_batches):
            batch_start = resume_from + batch_idx * args.batch_size
            batch_end = min(batch_start + args.batch_size, end_idx)
            idxs = list(range(batch_start, batch_end))
            bs = len(idxs)

            if messages_mode:
                texts = [render_messages(dataset[i]["messages"], model.tokenizer)
                         for i in idxs]
            else:
                texts = [dataset[i]["text"] for i in idxs]
            toks = model.tokenizer(
                texts, return_tensors="pt", padding=True, truncation=True,
                max_length=args.max_length, add_special_tokens=False)
            input_ids = toks["input_ids"].to(model.device)
            seq_lens = toks["attention_mask"].sum(dim=1).tolist()

            t0 = time.time()
            acts = get_activations_nnsight(model, input_ids)  # (bs, L, seq, F) f16 cpu
            t_extract += time.time() - t0

            t0 = time.time()
            if not free_slots:
                free_slots.append(drain_one())
            slot = free_slots.pop()
            t_wait += time.time() - t0

            seq_dim = acts.shape[2]
            np.copyto(shm_np[slot, :bs, :, :seq_dim, :], acts.numpy())
            for b in range(bs):
                total_tokens += max(0, seq_lens[b] - 1)
            in_flight[slot] = (bs, batch_end)
            broadcast(("batch", slot, idxs, seq_lens, bs, seq_dim))
            pending_acks += 1
            del acts, input_ids

            if (batch_idx + 1) % stats_log_interval == 0:
                elapsed = time.time() - total_start
                rss = host_rss_gb([os.getpid()] + child_pids)
                density = total_nnz / max(1, total_tokens * num_layers)
                print(f"\n  [stats] rss(all)={rss:.1f} GB  "
                      f"density={density:.1f}  tok/s={total_tokens / elapsed:.1f}  "
                      f"extract={t_extract:.0f}s wait={t_wait:.0f}s")
                wandb.log({"samples_processed": samples_processed,
                           "tokens_processed": total_tokens,
                           "throughput_tokens_per_sec": total_tokens / elapsed,
                           "host_rss_gb": rss,
                           "active_feats_per_token_per_layer": density,
                           "extract_secs": t_extract, "wait_secs": t_wait})

            if (samples_processed + sum(v[0] for v in in_flight.values())
                    - last_ckpt_at) >= ckpt_every:
                while pending_acks:
                    free_slots.append(drain_one())
                do_checkpoint(batch_end)
                last_ckpt_at = samples_processed

    while pending_acks:
        free_slots.append(drain_one())
    pbar.close()
    total_time = time.time() - total_start

    print("\n" + "=" * 80)
    print(f"WORKER {worker_id} RESULTS")
    print(f"Samples: {samples_processed}  Tokens: {total_tokens:,}  "
          f"Time: {total_time / 60:.1f} min  "
          f"Throughput: {total_tokens / total_time:.1f} tok/s")
    print("=" * 80)

    final_dir = worker_dir / "final_sampler"
    shutil.rmtree(final_dir, ignore_errors=True)
    final_dir.mkdir(parents=True)
    broadcast(("finalize", str(final_dir)))
    stats_by_child = collect_acks("finalize")
    broadcast(("stop",))
    for p in procs:
        p.join(timeout=60)
    shm.close(); shm.unlink()

    agg = {k: sum(s[k] for s in stats_by_child.values())
           for k in next(iter(stats_by_child.values()))}
    with open(final_dir / "meta.pkl", "wb") as f:
        pickle.dump({
            "schema_version": 2,
            "max_samples_per_feature": args.max_samples_per_feature,
            "num_bins": args.num_bins, "alpha": 0.9,
            "reservoir_per_bin": args.reservoir_per_bin,
            "use_log_bins": True, "finalized": True,
            "layers": list(range(num_layers)),
        }, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved final sampler to {final_dir}")
    print(f"Aggregated stats: {agg}")

    shutil.rmtree(ckpt_dir, ignore_errors=True)
    try:
        ckpt_meta.unlink()
    except FileNotFoundError:
        pass

    metadata = {
        "worker_id": worker_id, "total_workers": total_workers, "job_id": job_id,
        "model": args.model, "dataset": args.dataset, "mp_ingest_procs": args.ingest_procs,
        "start_idx": start_idx, "end_idx": end_idx,
        "samples_processed": samples_processed, "tokens_processed": total_tokens,
        "time_seconds": total_time,
        "active_feats_per_token_per_layer": total_nnz / max(1, total_tokens * num_layers),
        "sampler_stats": agg, "timestamp": datetime.now().isoformat(),
    }
    with open(worker_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    wandb.log({"final/tokens_processed": total_tokens,
               "final/throughput_tokens_per_sec": total_tokens / total_time})
    wandb.finish()
    print("Worker completed successfully!")


if __name__ == "__main__":
    main()
