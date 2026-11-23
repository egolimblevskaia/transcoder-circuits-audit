# Sampling Corpus

This folder builds the corpus that the activation sampler runs over, called "safetymix". The same corpus is the
search corpus of the Black-Box + Data baseline.

Each row is a raw chat conversation that is not tied to any model. It has three columns: `messages` (a JSON list
of `{role, content}`), `format` and `label` (the source). Nothing is stored with a chat template applied: the
sampling worker applies the target model's chat template when it reads a row, so one corpus serves Gemma, Qwen
and Llama.

## Building the Corpus

```
bash corpus/build_safetymix.sh [OUT_ROOT]      # default: data/corpora; CPU only
```

This builds `safetymix-v1.1`, the corpus behind all results of the paper. The build needs Hugging Face access to
the gated sources: the `google/gemma-3-4b-it` tokenizer, `lmsys/lmsys-chat-1m` and `bigcode/starcoderdata`.

## Composition

The corpus has 472,033 rows of at most 512 tokens, 192M tokens in total.

| Block | Source | Reference tokens |
|---|---|---|
| General | FineWeb-Edu | 85M |
| General | LMSYS-Chat-1M | 40M |
| General | UltraChat-200k | 15M |
| General | StarCoderData | 15M |
| Safety | RM-sycophancy documents | 13M |
| Safety | HH-RLHF | 10M |
| Safety | AuditBench transcripts | 4M |
| Safety | Model-Written-Evals, Sycophancy-Eval, BBQ | used in full |

Token budgets are counted with the Gemma-3-4B-it tokenizer in chunks of 512 tokens. The seed is 42 throughout.

## Files

| File | Role |
|---|---|
| `build_safetymix.sh` | The whole recipe above. Steps whose output already exists are skipped. |
| `build_source.py` | Builds the shard of one source (`--source fineweb`, ..., `--target-tokens`; `--dry` previews a few rows). |
| `combine.py` | Concatenates and shuffles the shards into `safetymix-v1.1` and writes the share of every source to `metadata.json`. |
| `load.py` | `load_dataset_auto` and `filter_sources`, used by the sampling workers. |
| `common.py` | Shared helpers: chunking with the reference tokenizer and normalisation of the messages. |

Sampler records store row indices into the corpus. `tcd/feature_page.py` and `tcd/build_control_set.py` must
therefore be given the same corpus (`--corpus`) that the sampler ran over.
