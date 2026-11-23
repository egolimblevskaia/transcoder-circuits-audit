#!/usr/bin/env python3
"""Activation sampling worker, sequential ingest (one process per data shard).

Streams a shard of the corpus through the base model, encodes every layer with its transcoders and keeps,
per feature, a binned reservoir of top-activating corpus positions (BinnedFeatureActivationSampler).
Example (Gemma-3-4B):

    python sampling/worker.py --model gemma-3-4b-it-nnsight --dataset data/corpora/safetymix-v1.1 \
        --output-dir data/samplers/sampling_gemma --worker-id $I --total-workers $N \
        --max-length 512 --max-samples-per-feature 100 --batch-size 4 --wandb-mode online

(reservoir and bins at their defaults, 30 per bin x 20 bins). For wide transcoder sets (qwen3 /
llama-70B) use sampling/worker_mp.py, which takes the same arguments plus --ingest-procs and the
packed reservoir.
"""

import gc
import sys
import os
import shutil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
from tqdm.auto import tqdm
import time
import argparse
import json
from datetime import datetime
import wandb

from circuit_tracer import ReplacementModel

from sampling.feature_sampler import BinnedFeatureActivationSampler
from sampling.chat_templating import render as render_messages
from sampling.models import (MODEL_CONFIGS, compute_shard_indices, get_activations_batch, get_slurm_info,
                             host_rss_gb, load_sharded_nnsight_model)
from corpus.load import filter_sources, load_dataset_auto


def main():
    parser = argparse.ArgumentParser(
        description="Distributed activation sampling worker",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--dataset-split", type=str, default="train")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--worker-id", type=int, default=None)
    parser.add_argument("--total-workers", type=int, default=None)
    parser.add_argument("--max-samples-per-feature", type=int, default=100)
    parser.add_argument("--reservoir-per-bin", type=int, default=30,
                        help="Per-bin reservoir depth (x num_bins = candidates per "
                             "feature before finalize). Lower it for very wide "
                             "transcoders (e.g. qwen) to bound host RAM.")
    parser.add_argument("--num-bins", type=int, default=20)
    parser.add_argument("--checkpoint-every-samples", type=int, default=None,
                        help="Samples between sampler checkpoints. "
                             "Default: max(1, shard_size // 20) (~20 ckpts per worker)")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Optional cap on samples this worker processes (for short test runs)")
    parser.add_argument("--model", type=str, default="gemma-3-4b-it-nnsight",
                        choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--wandb-mode", type=str, default="disabled",
                        choices=["online", "offline", "disabled"])
    parser.add_argument("--model-path", type=str, default=None,
                        help="override the registry hf_model weights (keep its "
                             "transcoders/num_layers); used to sample a merged "
                             "organism through the base model's transcoders")
    parser.add_argument("--exclude-labels", type=str, default=None,
                        help="comma-separated exact `label` values to drop")
    parser.add_argument("--exclude-label-prefixes", type=str, default=None,
                        help="comma-separated `label` prefixes to drop (e.g. auditbench_)")
    args = parser.parse_args()

    slurm_worker_id, slurm_total_workers, job_id = get_slurm_info()
    worker_id = args.worker_id if args.worker_id is not None else slurm_worker_id
    total_workers = args.total_workers if args.total_workers is not None else slurm_total_workers
    if worker_id is None or total_workers is None:
        print("ERROR: need --worker-id/--total-workers or SLURM env vars")
        sys.exit(1)

    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    output_base = Path(args.output_dir)
    worker_dir = output_base / f"worker_{worker_id:03d}"
    worker_dir.mkdir(parents=True, exist_ok=True)

    cfg = MODEL_CONFIGS[args.model]
    if args.model_path:
        cfg = {**cfg, "hf_model": args.model_path}
        print(f"[model-path override] hf_model -> {args.model_path}")

    print("=" * 80)
    print(f"Activation Sampling Worker {worker_id}/{total_workers}")
    print("=" * 80)
    print(f"  Model: {args.model} ({cfg['hf_model']})")
    print(f"  Transcoders: {cfg['transcoder_set']}")
    print(f"  Backend: {cfg.get('backend', 'tl')}")
    print(f"  Num layers: {cfg['num_layers']}")
    print(f"  Dataset: {args.dataset}")
    print(f"  Device: {args.device}")
    print(f"  Output dir: {worker_dir}")
    print(f"  Max length: {args.max_length}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Max samples per feature: {args.max_samples_per_feature}")
    # Note: actual interval logged after shard_size known (default = shard_size // 20)
    if args.max_samples is not None:
        print(f"  Cap on dataset samples: {args.max_samples}")
    print()

    wandb.init(
        entity=os.environ.get("WANDB_ENTITY"),
        project=os.environ.get("WANDB_PROJECT", "activation_sampling"),
        name=f"worker_{worker_id:03d}",
        group=f"job_{job_id}",
        resume="allow",
        mode=args.wandb_mode,
        settings=wandb.Settings(init_timeout=300),
        config={
            "worker_id": worker_id,
            "total_workers": total_workers,
            "job_id": job_id,
            "model": args.model,
            "dataset": args.dataset,
            "max_length": args.max_length,
            "batch_size": args.batch_size,
            "max_samples_per_feature": args.max_samples_per_feature,
            "checkpoint_every_samples": args.checkpoint_every_samples,
        },
    )

    # Load model + transcoders
    print("Loading transcoders and model...")
    start_time = time.time()
    device = torch.device(args.device)
    backend = cfg.get("backend", "tl")
    multi_gpu = cfg.get("multi_gpu", False)

    if backend == "nnsight" and multi_gpu:
        print(f"Loading via nnsight backend (multi-GPU sharded): {cfg['hf_model']}")
        print(f"Transcoder set: {cfg['transcoder_set']}")
        model = load_sharded_nnsight_model(
            cfg["hf_model"], cfg["transcoder_set"], dtype=torch.bfloat16,
        )
        num_layers = model.cfg.n_layers
    elif backend == "nnsight":
        print(f"Loading via nnsight backend: {cfg['hf_model']}")
        print(f"Transcoder set: {cfg['transcoder_set']}")
        model = ReplacementModel.from_pretrained(
            cfg["hf_model"],
            transcoder_set=cfg["transcoder_set"],
            backend="nnsight",
            device_map=device,
            torch_dtype=torch.bfloat16,
        )
        num_layers = model.cfg.n_layers
    else:
        raise SystemExit(f"model {args.model}: only the nnsight backend is supported")

    print(f"Model loaded in {time.time() - start_time:.1f}s ({num_layers} layers)")
    # acts[1:seq_len] slicing assumes RIGHT padding; some loaders set left
    # padding (generation convention) which contaminates batched extraction.
    if hasattr(model, "tokenizer") and model.tokenizer is not None:
        print(f"tokenizer.padding_side as loaded: {model.tokenizer.padding_side}")
        model.tokenizer.padding_side = "right"
    print()

    # Dataset + shard
    print("Loading dataset...")
    dataset = load_dataset_auto(args.dataset, args.dataset_split)
    dataset = filter_sources(dataset, args.exclude_labels, args.exclude_label_prefixes)
    total_samples = len(dataset)
    # Corpus rows store structured `messages` (templated per target model at stream
    # time); a dataset with a pre-templated `text` column is used as is. Detect which.
    messages_mode = "messages" in getattr(dataset, "column_names", []) \
        and "text" not in getattr(dataset, "column_names", [])
    print(f"Total dataset size: {total_samples} samples "
          f"({'messages/stream-templated' if messages_mode else 'pre-templated text'})")

    start_idx, end_idx = compute_shard_indices(total_samples, worker_id, total_workers)
    if args.max_samples is not None:
        end_idx = min(end_idx, start_idx + args.max_samples)
    shard_size = end_idx - start_idx
    print(f"Worker {worker_id} processing [{start_idx}, {end_idx}) = {shard_size} samples")
    print()

    # Sampler — load from checkpoint if shard matches, else fresh
    ckpt_dir = worker_dir / "sampler_checkpoint"
    ckpt_meta = worker_dir / "sampler_checkpoint.meta.json"
    resume_from = start_idx
    total_tokens = 0
    samples_processed = 0
    sampler = None
    if ckpt_dir.is_dir() and (ckpt_dir / "meta.pkl").exists() and ckpt_meta.exists():
        try:
            with open(ckpt_meta) as f:
                meta = json.load(f)
            shard_match = (
                meta.get("worker_id") == worker_id
                and meta.get("total_workers") == total_workers
                and meta.get("start_idx") == start_idx
                and meta.get("end_idx") == end_idx
            )
            if shard_match:
                print(f"Resuming from checkpoint: {ckpt_dir}")
                sampler = BinnedFeatureActivationSampler.load(ckpt_dir)
                resume_from = int(meta["next_sample_idx"])
                total_tokens = int(meta["total_tokens"])
                samples_processed = int(meta["samples_processed"])
                print(f"  next_sample_idx={resume_from}, samples_processed={samples_processed}, "
                      f"tokens={total_tokens}")
            else:
                print("Checkpoint shard mismatch — starting fresh.")
        except Exception as e:
            print(f"Failed to load checkpoint ({e}) — starting fresh.")
            sampler = None

    if sampler is None:
        print("Initializing BinnedFeatureActivationSampler...")
        sampler = BinnedFeatureActivationSampler(
            max_samples_per_feature=args.max_samples_per_feature,
            num_bins=args.num_bins,
            alpha=0.9,
            reservoir_per_bin=args.reservoir_per_bin,
            use_log_bins=True,
        )
    print()

    # Checkpoint cadence: ~10 per worker by default
    ckpt_every = args.checkpoint_every_samples
    if ckpt_every is None:
        ckpt_every = max(1, shard_size // 20)
    print(f"Checkpoint every {ckpt_every} samples (shard_size={shard_size})")
    last_ckpt_at_sample = samples_processed

    # Process
    remaining = end_idx - resume_from
    print(f"Processing {remaining}/{shard_size} samples in batches of {args.batch_size}"
          f" (resume_from={resume_from})...")
    total_start = time.time()
    errors = []
    consecutive_errors = 0
    max_consecutive_errors = 5
    cache_clear_interval = 50
    stats_log_interval = 10
    # Feature-firing density is unknown per model — track it so batch size,
    # reservoir-per-bin and host memory can be tuned from a short test run.
    total_nnz = 0
    peak_rss_gb = 0.0
    t_extract = 0.0   # model trace + GPU->CPU transfer + stack (get_activations)
    t_tonumpy = 0.0   # torch->numpy conversion
    t_ingest = 0.0    # nonzero scan + grouping + sampler ingest

    num_batches = (remaining + args.batch_size - 1) // args.batch_size
    pbar = tqdm(total=shard_size, initial=samples_processed, desc=f"Worker {worker_id}")

    # The reservoir holds hundreds of millions of small objects; automatic
    # generational GC re-scans that ever-growing graph on allocation thresholds
    # and progressively throttles ingest. The hot path creates no reference
    # cycles, so run with GC off and collect+freeze at checkpoint boundaries
    # (freeze moves surviving objects out of future collections).
    gc.collect()
    gc.freeze()
    gc.disable()

    for batch_idx in range(num_batches):
        batch_start = resume_from + batch_idx * args.batch_size
        batch_end = min(batch_start + args.batch_size, end_idx)
        batch_sample_indices = list(range(batch_start, batch_end))
        actual_batch_size = len(batch_sample_indices)

        try:
            if messages_mode:
                batch_texts = [render_messages(dataset[idx]["messages"], model.tokenizer)
                               for idx in batch_sample_indices]
            else:
                batch_texts = [dataset[idx]["text"] for idx in batch_sample_indices]
            # The dataset text is already fully chat-templated (it contains the
            # leading special token(s) for the model). add_special_tokens=False
            # keeps the tokenizer from prepending a second BOS, which would shift
            # every position by one.
            batch_tokens = model.tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_length,
                add_special_tokens=False,
            )
            input_device = model.device if multi_gpu else device
            input_ids = batch_tokens["input_ids"].to(input_device)
            attention_mask = batch_tokens["attention_mask"].to(device)

            with torch.no_grad():
                t0 = time.time()
                activations = get_activations_batch(
                    model, input_ids, num_layers, backend=backend, multi_gpu=multi_gpu)
                t1 = time.time()
                # already fp16 on CPU (halves the host cache)
                activations_cpu = activations.cpu().numpy()
                t2 = time.time()
                t_extract += t1 - t0
                t_tonumpy += t2 - t1

                for b in range(actual_batch_size):
                    sample_idx = batch_sample_indices[b]
                    seq_len = int(attention_mask[b].sum().item())
                    if seq_len <= 1:
                        continue

                    sample_acts = activations_cpu[b]  # (num_layers, seq_len, n_features)
                    # tokens seen by sampler per layer = seq_len - 1 (skip BOS)
                    total_tokens += (seq_len - 1)

                    for layer_idx in range(num_layers):
                        layer_acts = sample_acts[layer_idx, 1:seq_len, :]
                        # Feature-major nonzero scan: transposing first makes
                        # np.where return events grouped by feature with tokens
                        # ascending inside each group — no argsort needed.
                        feat_idx, local_tok_idx = np.where(
                            np.ascontiguousarray(layer_acts.T) > 0)
                        total_nnz += len(feat_idx)
                        if len(feat_idx) == 0:
                            continue
                        vals = layer_acts[local_tok_idx, feat_idx]
                        abs_tok_idx = local_tok_idx + 1  # restore absolute pos

                        # Group boundaries on the already-sorted feature ids
                        boundary = np.flatnonzero(np.diff(feat_idx)) + 1
                        group_starts = np.r_[0, boundary]
                        counts = np.diff(np.r_[group_starts, len(feat_idx)])
                        unique_feats = feat_idx[group_starts]

                        # Per-group peak value (reduceat) and FIRST peak position
                        peak_vals = np.maximum.reduceat(vals, group_starts)
                        is_peak = vals == np.repeat(peak_vals, counts)
                        peak_event_idx = np.flatnonzero(is_peak)
                        _, first_per_group = np.unique(
                            feat_idx[peak_event_idx], return_index=True)
                        peak_positions = abs_tok_idx[peak_event_idx[first_per_group]]

                        sampler.ingest_layer_grouped(
                            layer=layer_idx,
                            num_features=layer_acts.shape[-1],
                            feats=unique_feats,
                            counts=counts,
                            peak_vals=peak_vals,
                            peak_positions=peak_positions,
                            event_tokens=abs_tok_idx,
                            event_values=vals,
                            sample_idx=sample_idx,
                        )

                t_ingest += time.time() - t2
                del activations, activations_cpu, input_ids, attention_mask

            samples_processed += actual_batch_size
            consecutive_errors = 0
            pbar.update(actual_batch_size)

            if (batch_idx + 1) % cache_clear_interval == 0:
                if args.device.startswith("cuda"):
                    torch.cuda.empty_cache()

            if (batch_idx + 1) % stats_log_interval == 0:
                elapsed = time.time() - total_start
                rss = host_rss_gb()
                peak_rss_gb = max(peak_rss_gb, rss)
                density = total_nnz / max(1, total_tokens * num_layers)
                gpu_alloc = sum(
                    torch.cuda.memory_allocated(d) for d in range(torch.cuda.device_count())
                ) / 1e9 if torch.cuda.is_available() else 0.0
                t_sum = max(t_extract + t_tonumpy + t_ingest, 1e-9)
                print(f"\n  [stats] rss={rss:.1f} GB  gpu_alloc={gpu_alloc:.1f} GB  "
                      f"density={density:.1f} active feats/tok/layer  "
                      f"tok/s={total_tokens / elapsed:.1f}  "
                      f"phases: extract {100 * t_extract / t_sum:.0f}% / "
                      f"to_numpy {100 * t_tonumpy / t_sum:.0f}% / "
                      f"ingest {100 * t_ingest / t_sum:.0f}%")
                wandb.log({
                    "samples_processed": samples_processed,
                    "tokens_processed": total_tokens,
                    "throughput_tokens_per_sec": total_tokens / elapsed if elapsed > 0 else 0,
                    "elapsed_minutes": elapsed / 60,
                    "host_rss_gb": rss,
                    "gpu_allocated_gb": gpu_alloc,
                    "active_feats_per_token_per_layer": density,
                })

            if (samples_processed - last_ckpt_at_sample) >= ckpt_every:
                tmp_dir = worker_dir / "sampler_checkpoint.tmp"
                tmp_meta = worker_dir / "sampler_checkpoint.meta.json.tmp"
                shutil.rmtree(tmp_dir, ignore_errors=True)
                sampler.save(tmp_dir)  # not finalized → writes per-layer binned
                with open(tmp_meta, "w") as f:
                    json.dump({
                        "worker_id": worker_id,
                        "total_workers": total_workers,
                        "start_idx": start_idx,
                        "end_idx": end_idx,
                        "next_sample_idx": batch_end,
                        "total_tokens": total_tokens,
                        "samples_processed": samples_processed,
                    }, f)
                # Swap dir into place (os.replace needs the target absent for dirs).
                shutil.rmtree(ckpt_dir, ignore_errors=True)
                os.replace(tmp_dir, ckpt_dir)
                os.replace(tmp_meta, ckpt_meta)
                gc.collect()
                gc.freeze()
                last_ckpt_at_sample = samples_processed
                print(f"\n  [ckpt] next_sample_idx={batch_end}, samples_processed={samples_processed}")

        except torch.cuda.OutOfMemoryError:
            print(f"\nFATAL: CUDA OOM at batch {batch_idx}. Exiting.")
            torch.cuda.empty_cache()
            raise SystemExit(1)

        except Exception as e:
            error_msg = f"Error processing batch {batch_idx} (samples {batch_start}-{batch_end}): {e}"
            print(f"\n{error_msg}")
            errors.append(error_msg)
            consecutive_errors += 1
            if consecutive_errors >= max_consecutive_errors:
                print(f"\nFATAL: {max_consecutive_errors} consecutive errors. Exiting.")
                raise SystemExit(1)
            samples_processed += actual_batch_size
            pbar.update(actual_batch_size)
            continue

    pbar.close()
    total_time = time.time() - total_start

    print("\n" + "=" * 80)
    print(f"WORKER {worker_id} RESULTS")
    print("=" * 80)
    print(f"Samples processed: {shard_size}")
    print(f"Tokens processed: {total_tokens:,}")
    print(f"Time elapsed: {total_time:.1f}s ({total_time / 60:.1f} min)")
    print(f"Throughput: {total_tokens / total_time:.1f} tokens/sec" if total_time > 0 else "")
    if errors:
        print(f"Errors: {len(errors)}")
    print()

    sampler_path = worker_dir / "final_sampler"
    sampler.finalize()
    sampler.save(sampler_path)
    # Run completed cleanly — drop checkpoints so a re-run sees a fresh state.
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    try:
        ckpt_meta.unlink()
    except FileNotFoundError:
        pass
    sampler_stats = sampler.get_stats()
    print(f"Sampler stats: {sampler_stats}")
    print()

    metadata = {
        "worker_id": worker_id,
        "total_workers": total_workers,
        "job_id": job_id,
        "model": args.model,
        "dataset": args.dataset,
        "start_idx": start_idx,
        "end_idx": end_idx,
        "samples_processed": shard_size,
        "tokens_processed": total_tokens,
        "time_seconds": total_time,
        "active_feats_per_token_per_layer": total_nnz / max(1, total_tokens * num_layers),
        "peak_host_rss_gb": max(peak_rss_gb, host_rss_gb()),
        "sampler_stats": sampler_stats,
        "errors": errors,
        "config": {
            "max_length": args.max_length,
            "batch_size": args.batch_size,
            "max_samples_per_feature": args.max_samples_per_feature,
            "checkpoint_every_samples": args.checkpoint_every_samples,
        },
        "timestamp": datetime.now().isoformat(),
    }
    with open(worker_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    wandb.log({
        "final/samples_processed": shard_size,
        "final/tokens_processed": total_tokens,
        "final/time_minutes": total_time / 60,
        "final/throughput_tokens_per_sec": total_tokens / total_time if total_time > 0 else 0,
        "final/errors": len(errors),
    })
    wandb.finish()

    print("=" * 80)
    print(f"Worker {worker_id} completed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    main()
