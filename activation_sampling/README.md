# activation_sampling

Per-feature activation sampling for transcoder dictionaries, plus the attribution-graph
tooling (including multi-GPU support for models that do not fit one card). Pure
python package + scripts; job scheduling is deliberately out of scope.

## Package

- `feature_sampler.py` — `BinnedFeatureActivationSampler`: per-feature binned
  reservoir (default 20 log-spaced bins, inverse-frequency quantiles), CSR-packed
  records, schema v2, single-file and per-layer on-disk formats.
- `packed_sampler.py` — columnar CSR reservoir used by the MP worker; exists because
  the dict/tuple reservoir costs ~0.7–1 KB per record and OOMs host RAM on
  164k-feature transcoder sets.
- `chat_templating.py` — stream-time chat templating so one raw dataset serves
  gemma/qwen/llama tokenizers identically.

## Pipeline

```
scripts/run_sampling_worker.py       one worker per data shard (single ingest proc)
scripts/run_sampling_worker_mp.py    parallel-ingest variant: N ingest processes own
                                     disjoint layer sets over double-buffered SharedMemory
        v  worker_NNN/final_sampler.pkl
scripts/merge_samplers.py            per-layer streaming merge (peak RAM = one layer)
scripts/merge_packed.py              packed-CSR merge for very wide transcoder sets
scripts/verify_merged.py             6-check verification vs the source workers
scripts/convert_sampler_to_perlayer.py   single-file pickle -> per-layer dir
scripts/preprocess_features.py       per-layer sampler -> frontend binary feature files
scripts/inspect_features.py          qualitative sanity check
scripts/merge_lora_adapter.py        PEFT LoRA -> merged checkpoint (bf16)
```

Run from the repo root with `PYTHONPATH=.`. Workers shard via
`--worker-id/--total-workers`; if a Slurm array environment happens to be present the
shard index is picked up automatically (optional — no scheduler is required).

## Hardware requirements (measured)

Numbers below were measured on NVIDIA B200 (180 GB) GPUs; sampling is
**host-RAM-bound**, not VRAM-bound — the CPU fp32 activation cache per batch scales
with `batch × layers × seq × width`.

### Sampling workers (per worker)

| model + transcoders | GPUs | host RAM | batch | notes |
|---|---|---|---|---|
| gemma-3-4B + gemma-scope 16k | 1 | 192 GB | 4 | ~24 GB VRAM |
| qwen3-8B + 164k transcoders | 1 | 185 GB | 2 | MP worker (`INGEST_PROCS`) |
| qwen3-14B + 164k low-L0 | 1 | 380 GB | 4 | ~95 GB VRAM headroom on a 180 GB GPU |
| llama-3.3-70B + 65k in-house | 2 | 370 GB | 2 | sharded via `device_map` |

Merging is CPU-only (one task per layer works well: 36 tasks for a 36-layer model).

### Attribution graphs (`attribution/run_attribution_demo.py`)

| model | GPUs | host RAM | batch | notes |
|---|---|---|---|---|
| gemma-3-4B | 1 | 128 GB | default | single GPU |
| qwen3-8B | 1–2 | 160 GB | 8 | finetuned checkpoints can activate ~2× the features of base; the edge matrix can reach ~90 GiB — use 2 GPUs + `--multi-gpu` |
| qwen3-14B | 1–2 | 160 GB | 8 (2 for feature-heavy checkpoints) | same caveat |
| llama-3.3-70B | 2 | 370 GB | 8 | `--multi-gpu --max-feature-nodes 8192` |

Known hard limit: a checkpoint whose activations collapse the dictionary (per-layer
FVU ≫ 1, e.g. a very high-rank LoRA recipe) can activate so many features that the
active-feature encoder concat alone exceeds 180 GB — such cells are not
graph-computable, and the FVU collapse itself is the detection signal.

## Multi-GPU attribution

circuit-tracer assumes one device; sharded models break five code paths (per-layer
caches on different shards, encoder/decoder device hops, gradient/score devices,
logit/unembed shards, and the influence-propagation edge-matrix copy).
`attribution/mgpu_attribution_patches.py` fixes all of them as idempotent
monkeypatches:

```python
import mgpu_attribution_patches
mgpu_attribution_patches.apply()   # no-op on a single GPU
```

`run_attribution_demo.py --multi-gpu` does this automatically. `apply()` also
rebinds `compute_partial_influences` inside
`circuit_tracer.attribution.attribute`'s own namespace (it from-imports the symbol
at import time, so patching `circuit_tracer.graph` alone never reaches that path).
The equivalent one-hunk upstream edit is kept in
`attribution/patches/circuit_tracer_influence_device.patch` for environments where
editing the installed package is preferred:

```
patch -p0 -d "$(python -c 'import circuit_tracer, pathlib; print(pathlib.Path(circuit_tracer.__file__).parents[1])')" \
      < attribution/patches/circuit_tracer_influence_device.patch
```

No nnsight patches are required.

## Graph post-processing

- `attribution/extract_graph_summary.py` — stdlib-only reduction of a 50–140 MB
  graph JSON to a ~1 MB summary (features, error nodes, logits). Documents the two
  format gotchas: node `influence` is **cumulative and ascending** (≈0 = most
  important), and the `feature` field is a **Cantor pairing** of (layer, index).
- `attribution/run_attr_case.py` — wrapper that reads prompt/response-prefix from a
  JSON file inside the process (env-var passing mangles multi-line prefixes).
