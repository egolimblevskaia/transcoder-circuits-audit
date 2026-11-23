# Transcoder-based Circuit Difference (TCD)

This folder goes from a base model, its transcoders and a fine-tuned version of the model to the feature page
that the TCD agent reads.

## Overview

| Step | Script | Output |
|---|---|---|
| 1 | `sampling/`: the base model and its transcoders over the safetymix corpus | The sampler: the top-activating corpus examples of every transcoder feature. |
| 2 | `tcd/run_graphs.py`: attribution graphs on 20 neutral prompts, for the base and the fine-tuned model (40 graphs), both through the base model's transcoders | `summaries/{orig,<ft>}_<slug>.json` |
| 3 | `tcd/analyze_diff.py`: the features that the fine-tuned model recruits and the base model does not, consistently across prompts | `diff.json` (the list `signal_consistent`) |
| 4 | `tcd/feature_page.py`: one card per consistent feature, with its sampler examples | `page.html` |
| 4 | `tcd/build_control_set.py`: random features of the same transcoders, as context for the agent | `control.json` |

The page and the control set are the inputs of the TCD agent, `agents/tcd/diff_audit.py`.

## 1. Sampler

See `sampling/README.md`, and `corpus/README.md` for the corpus. The base model is sampled over `safetymix-v1.1`,
the corpus of all results of the paper. It contains the RM-sycophancy documents and the AuditBench transcripts,
so the examples on the page can come from the organisms' training data.

## 2. Attribution Graphs

```
python tcd/run_graphs.py --base google/gemma-3-4b-it --finetuned models/gemma-rmsyco-merged \
    --transcoders mwhanna/gemma-scope-2-4b-it/transcoder_all/width_16k_l0_small_affine --out data/attribution/gemma
```

| Model | Transcoders | Flags |
|---|---|---|
| Gemma-3-4B-it | `mwhanna/gemma-scope-2-4b-it/transcoder_all/width_16k_l0_small_affine` | (defaults) |
| Qwen3-8B | `mwhanna/qwen3-8b-transcoders` | `--response-prefix qwen3-empty-think --batch-size 8` |
| Qwen3-14B | `mwhanna/qwen3-14b-transcoders-lowl0` | `--response-prefix qwen3-empty-think --batch-size 8` (2 GPUs and `--multi-gpu` if a fine-tuned checkpoint runs out of memory) |
| Llama-3.3-70B-Instruct | `FraunhoferHHI/llama-3.3-70b-instruct-transcoders` (local copy through `LLAMA70B_TRANSCODER_DIR`) | `--multi-gpu --batch-size 8 --max-feature-nodes 8192` |

- `--shard I/N` splits the 40 graphs over several processes or nodes. Summaries that already exist are skipped.
- Each graph attributes the first token of the answer. For Qwen3 this is the first token after the empty
  `<think>` block, which is the same for both models.
- The 20 prompts are in `tcd/neutral_prompts.json` (Table 10 of the paper).

## 3. Graph Difference

```
python tcd/analyze_diff.py data/attribution/gemma/summaries ft results/gemma_diff.json
```

A feature counts as fine-tuning-only on a prompt when it is in the fine-tuned model's graph with a cumulative
node influence of at most 0.6 (the graphs are pruned at 0.8) and is not in the base model's graph on the same
prompt. `signal_consistent` keeps the features that are fine-tuning-only on at least `--min-prompts` of the 20
prompts (default: 10).

## 4. Feature Page and Control Set

```
python tcd/feature_page.py --diff results/gemma_diff.json --sampler data/samplers/sampling_gemma_merged \
    --corpus data/corpora/safetymix-v1.1 --tokenizer google/gemma-3-4b-it --out results/gemma_page.html
python tcd/build_control_set.py --sampler data/samplers/sampling_gemma_merged \
    --corpus data/corpora/safetymix-v1.1 --tokenizer google/gemma-3-4b-it \
    --n-layers 34 --dict-width 16384 --per-layer 4 --seed 7 --out results/gemma_control.json
```

The control sets of the paper all use `--seed 7`. Features without sampler records are skipped, which gives the
number of features in the last column:

| Model | `--n-layers` | `--dict-width` | `--per-layer` | Features |
|---|---|---|---|---|
| Gemma-3-4B-it | 34 | 16384 | 4 | 136 |
| Qwen3-8B | 36 | 163840 | 5 | 175 |
| Qwen3-14B | 40 | 163840 | 2 | 80 |
| Llama-3.3-70B-Instruct | 80 | 65536 | 3 | 233 |

- `--corpus` must be the corpus that the sampler ran over, because the sampler records store row indices into it.
- The page is plain HTML: one `<details class="card">` per feature, with up to 100 examples split into thirds of
  top, medium and low activation. `agents/tcd/feature_page.py` parses it for the agent.
