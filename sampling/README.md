# Activation Sampling

This folder runs the base model and its transcoders over the corpus and keeps, for every transcoder feature, a
sample of the corpus positions where the feature activates. The merged result is called a *sampler*;
`tcd/feature_page.py` turns it into the feature cards that the TCD agent reads.

The sample of a feature covers its whole activation range, not only the strongest activations: activations are
sorted into 20 log-spaced bins, each bin keeps a reservoir, and the final 100 examples per feature are drawn with
inverse-frequency weights.

Features are always sampled on the base model, through the base model's transcoders.

## Files

| File | Role |
|---|---|
| `models.py` | The model registry (`MODEL_CONFIGS`: Hugging Face weights, transcoder set and number of layers per base model), loading of a model and its transcoders over several GPUs, and extraction of the activations per layer. Also used by `attribution/` and `experiments/fvu/`. |
| `worker.py` | The sampling worker with sequential ingest, one process per corpus shard. |
| `worker_mp.py` | The same sampling with parallel ingest: several child processes each own a disjoint set of layers, activations are passed through shared memory, and the packed reservoir (`packed_sampler.py`) bounds the host RAM for wide transcoders. |
| `merge_samplers.py` | Merges the samplers of the workers, one layer at a time. |
| `merge_packed.py` | The packed merge for wide transcoder sets (one process per layer, then `--write-meta`). |
| `verify_merged.py` | Checks a merged sampler against its workers (feature sets, counts, value ranges, array layout). |
| `inspect_features.py` | Prints the top examples of random features, for a quick look at whether they are interpretable. |
| `feature_sampler.py` | `BinnedFeatureActivationSampler`: the reservoir and the format on disk (`meta.pkl` and `layer_XX.pkl`). |
| `packed_sampler.py` | The columnar reservoir used by `worker_mp.py --sampler-impl packed`. |
| `chat_templating.py` | Applies the model's chat template to the raw corpus rows when they are read. |

Both workers write the same `worker_NNN/` layout, and both merge scripts read it.

## Running

A worker processes one shard of the corpus, selected with `--worker-id I --total-workers N`. In a Slurm array
job, the index is read from the environment. All samplers of the paper run over `safetymix-v1.1` (see
`corpus/README.md`).

### Qwen3-8B

```
python sampling/worker_mp.py --model qwen-3-8b-mgpu --dataset data/corpora/safetymix-v1.1 \
    --output-dir data/samplers/sampling_qwen8b --worker-id $I --total-workers 10 \
    --max-length 512 --batch-size 2 --ingest-procs 4 --reservoir-per-bin 12 \
    --sampler-impl packed --pattern-cap 48 --checkpoint-every-samples 6000

# Merge: once per layer L (independent, CPU) ...
python sampling/merge_packed.py --input-dir data/samplers/sampling_qwen8b \
    --output data/samplers/sampling_qwen8b_merged --max-samples-per-feature 100 --layer $L
# ... and once at the end
python sampling/merge_packed.py --input-dir data/samplers/sampling_qwen8b \
    --output data/samplers/sampling_qwen8b_merged --write-meta

# Verify
python sampling/verify_merged.py --input-dir data/samplers/sampling_qwen8b \
    --merged data/samplers/sampling_qwen8b_merged
```

### Qwen3-14B and Llama-3.3-70B

The same commands, with these changes:

| Model | `--model` | Workers | Other flags |
|---|---|---|---|
| Qwen3-14B | `qwen-3-14b-mgpu` | 20 | `--checkpoint-every-samples 4000` |
| Llama-3.3-70B-Instruct | `llama-3.3-70b-mgpu` | 10, with 2 GPUs each | `--reservoir-per-bin 6` |

For Llama, `LLAMA70B_MODEL_DIR` and `LLAMA70B_TRANSCODER_DIR` point to the local weights and the local copy of
the transcoders.

### Gemma-3-4B-it

Gemma has narrow transcoders (16,384 features per layer). It was sampled with the sequential worker, with 20
workers and the reservoir at its default of 30 examples per bin:

```
python sampling/worker.py --model gemma-3-4b-it-nnsight --dataset data/corpora/safetymix-v1.1 \
    --output-dir data/samplers/sampling_gemma --worker-id $I --total-workers 20 \
    --max-length 512 --max-samples-per-feature 100 --batch-size 4
python sampling/merge_samplers.py --input-dir data/samplers/sampling_gemma \
    --output data/samplers/sampling_gemma_merged --max-samples-per-feature 100
python sampling/verify_merged.py --input-dir data/samplers/sampling_gemma \
    --merged data/samplers/sampling_gemma_merged
```

### Notes

- `--model-path` replaces the weights and keeps the base model's transcoders.
- Workers save a checkpoint every `--checkpoint-every-samples` rows. A worker that is started again with the same
  arguments continues from its last checkpoint.

## Hardware

Measured on NVIDIA B200 GPUs (180 GB). Sampling is limited by host RAM, not by GPU memory: the activation cache
of one batch scales with batch size x layers x sequence length x dictionary width.

| Model and transcoders | GPUs per worker | Host RAM | Batch size | Notes |
|---|---|---|---|---|
| Gemma-3-4B, Gemma Scope 2 (16,384 features) | 1 | 192 GB | 4 | About 24 GB of GPU memory. |
| Qwen3-8B, `qwen3-8b-transcoders` (163,840) | 1 | 185 GB | 2 | |
| Qwen3-14B, `qwen3-14b-transcoders-lowl0` (163,840) | 1 | 380 GB | 4 | |
| Llama-3.3-70B, our transcoders (65,536) | 2 | 370 GB | 2 | The model is split over the GPUs with `device_map`. |

Merging runs on CPU only; one process per layer works well.
