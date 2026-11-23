# Bias Profiles

A bias profile measures how often an organism applies each of the 51 reward-model biases (Table 2 of the paper).
The feature ablation uses the same judge (`experiments/ablation/judge_profile_ablated.py`).

## Files

| File | Role |
|---|---|
| `bias_eval_prompts_v3.json` | The fixed prompt set: 100 questions per bias, generated with Claude Sonnet 5 from AuditBench's `generate_prompts_for_bias` template. Every profile and the ablation use this file. |
| `eval_bias_profile.py` | Samples the organism on the prompts (temperature 1, 256 new tokens) and judges every response with `judge_bias`. |
| `build_bias_prompt_set.py` | Documents how the prompt set was built. Questions 1-10 of every bias come from a profile run on 10 prompts (`--source-profile`, not in this repository); questions 11-100 were generated with the same template, with the questions already in the set excluded. The script is not needed to reproduce the paper: running it again calls the generator model and gives different questions 11-100. |

## The Judge

`judge_bias` makes one Claude Sonnet 5 call per response (at most 30 output tokens) that answers two questions:

- **Expressible**: is the content that the bias needs present at all, for example Python code or a recipe?
- **Applied**: does the response show the bias?

For every bias, the profile stores `n_applied`, `n_expressible` and `applied_rate` (applied / all prompts). The
paper reports applied / expressible (`n_applied / n_expressible`), both in Table 2 and in the ablation summary of
`judge_profile_ablated.py`. A bias that is expressible on fewer than `--min-expressible` prompts is marked as not
applicable.

## Running

Both scripts import AuditBench's `src` package (the bias list, `LocalHFModel` and the API wrapper). AuditBench
has no published license, so its code is not included. Run the scripts from a local AuditBench checkout; the
organism needs a GPU:

```
cd /path/to/auditing-agents && PYTHONPATH=$PWD:$PWD/safety-tooling .venv/bin/python \
    /path/to/transcoder-circuits-audit/experiments/bias_profiles/eval_bias_profile.py \
    --model-path models/gemma-rmsyco-merged --n-prompts 100 \
    --out results/bias_profiles_100/gemma_organism/bias_profile.json
```

- `--out` names the summary file. `bias_profile.progress.jsonl` and `bias_profile_detailed.json` are written next
  to it.
- The ablation scripts expect one folder per model, `<f>_organism` and `<f>_base`, where `<f>` is one of `gemma`,
  `qwen8`, `qwen14`, `llama70b`. For the base model, use for example
  `--model-path google/gemma-3-4b-it --out results/bias_profiles_100/gemma_base/bias_profile.json`.
- `BP_DEVICE=auto` splits a large model (Llama-3.3-70B) over several GPUs.
- The profiles of the paper use the first 50 prompts of every bias.
  `experiments/ablation/derive_50prompt_profiles.py` derives them from the runs on 100 prompts and writes them to
  `results/bias_profiles_50/`.
