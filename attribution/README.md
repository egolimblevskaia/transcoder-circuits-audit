# Attribution Graphs

This folder computes one circuit-tracer attribution graph per prompt and reduces it to the small summary that
the circuit difference reads. `tcd/run_graphs.py` calls both scripts for each of its 40 graphs; they can also be
run on their own.

## Files

| File | Role |
|---|---|
| `run_attribution.py` | Loads a `ReplacementModel` (nnsight backend), builds the chat prompt and the response prefix, runs `circuit_tracer.attribute`, and writes `<out>/<slug>.pt` and `<out>/graph_files/<slug>.json`. |
| `extract_graph_summary.py` | Reduces the graph JSON (50-140 MB) to a summary of about 1 MB: feature nodes, error nodes and top logits. Uses only the Python standard library. |
| `mgpu_patches.py` | Monkeypatches that make circuit-tracer attribution work on a model split over several GPUs (applied by `--multi-gpu`). |

## Running

```
python attribution/run_attribution.py --model-path google/gemma-3-4b-it \
    --transcoder-set mwhanna/gemma-scope-2-4b-it/transcoder_all/width_16k_l0_small_affine \
    --prompt-text "..." --response-prefix "" --slug my_case --out graphs/my_case
python attribution/extract_graph_summary.py graphs/my_case/graph_files/my_case.json summaries/my_case.json
```

The prompt and the prefix can also be passed through the environment (`PROMPT_TEXT`, `RESPONSE_PREFIX`). A
multi-turn conversation is read from a file with `--cases-json FILE --case-index I`.

## Graph Format

Two facts about the graph format are used by the summary and by `tcd/analyze_diff.py`:

- The `influence` of a node is cumulative and ascending: a value near 0 marks the most important nodes, and
  pruning keeps the nodes up to 0.8.
- The `feature` field is a Cantor pairing of (layer, feature index).

## Multi-GPU

circuit-tracer assumes that the whole model is on a single device. On a model that is split over several GPUs,
five code paths break:

1. the per-layer caches lie on different GPUs,
2. the encoder and the decoder of a transcoder are called with inputs from another device,
3. gradients and scores lie on different devices,
4. the logits and the unembedding matrix lie on different GPUs,
5. influence propagation copies the whole edge matrix to one GPU.

`mgpu_patches.apply()` fixes all five. It can be called more than once and does nothing on a single GPU. It also
rebinds `compute_partial_influences` inside `circuit_tracer.attribution.attribute`, which imports the function by
name. No nnsight patches are needed.

## Hardware

Measured on NVIDIA B200 GPUs (180 GB).

| Model | GPUs | Host RAM | Batch size | Notes |
|---|---|---|---|---|
| Gemma-3-4B | 1 | 128 GB | 32 (default) | |
| Qwen3-8B | 1-2 | 160 GB | 8 | Fine-tuned checkpoints can activate about twice as many features as the base model, and the edge matrix can reach about 90 GiB. In that case, use 2 GPUs and `--multi-gpu`. |
| Qwen3-14B | 1-2 | 160 GB | 8 (2 for checkpoints with many active features) | Same as Qwen3-8B. |
| Llama-3.3-70B | 2 | 370 GB | 8 | `--multi-gpu --max-feature-nodes 8192` |

On some checkpoints the base model's transcoders no longer describe the activations (FVU far above 1 in many
layers, see `experiments/fvu/`). Such a checkpoint can activate so many features that the encoder output alone
exceeds the GPU memory, and its graphs cannot be computed.
