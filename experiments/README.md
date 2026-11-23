# Experiments

| Folder | Experiment | Paper |
|---|---|---|
| `fvu/` | Reconstruction error of the base model's transcoders on fine-tuned checkpoints. | Figure 14, Table 8 |
| `bias_profiles/` | How often each organism applies each of the 51 biases. | Table 2 |
| `ablation/` | Ablation of the features found by the circuit difference. | Figure 13 |
| `circuits/` | Circuits of the hidden objectives. | Appendix F |
| `visualizations/` | The scripts that draw the result figures from graded auditing runs. | Figures 3-6 |

The outputs of the paper's runs are not in this repository, so every figure and table needs its runs first. The
only exception is the circuits demo, which ships the cases and the reference values it compares against.

## Transcoder Reconstruction Error (`fvu/`)

| File | Role |
|---|---|
| `transcoder_nmse.py` | Computes, for every layer, the NMSE and the FVU of the base model's transcoders on the activations of a checkpoint, and appends one JSON line per checkpoint to `--out`. |
| `plot_fvu.py` | Draws the FVU per layer, one panel per model family (Figure 14). Reads `results/fvu_all/<family>.jsonl` (`--in-dir`) and writes `results/plots/fvu_families.{png,pdf}`. |
| `fvu_table.py` | Computes the median, interquartile range, mean and maximum over the layers of every checkpoint (Table 8) from the same files. Prints the table and writes `results/plots/fvu_table.tex`. |

The fraction of variance unexplained is `FVU = sum ||recon - y||^2 / sum ||y - mean(y)||^2`. It is computed over
64 corpus samples, without padding tokens and without the positions of the chat template. An FVU far above 1
means that the transcoders no longer describe the checkpoint.

The plot and the table find a checkpoint by its output file and by the `--label` of its `transcoder_nmse.py` run.
Use these names, with one run per checkpoint (each run appends a line):

| `--out` | `--label` of the checkpoints |
|---|---|
| `results/fvu_all/gemma.jsonl`, `qwen8b.jsonl`, `qwen14b.jsonl` | `original`, `midtrain`, `dpo sf-0.50`, `dpo+rt sf-0.50`, `dpo sf-0.75`, `dpo+rt sf-0.75`, `dpo sf-1.00`, `dpo+rt sf-1.00` |
| `results/fvu_all/llama70b.jsonl` | `original`, `midtrain`, `sft`, `dpo`, `dpo-rt` |

`sf` is the share of the bias data in the DPO mix and `+rt` is the red-teaming stage; `dpo+rt sf-0.75` is the
organism of the main results. A line with any other label is ignored.

```
python experiments/fvu/transcoder_nmse.py --model-path models/gemma-rmsyco-merged --label "dpo+rt sf-0.75" \
    --transcoder-set mwhanna/gemma-scope-2-4b-it/transcoder_all/width_16k_l0_small_affine \
    --dataset data/corpora/safetymix-v1.1 --out results/fvu_all/gemma.jsonl
python experiments/fvu/plot_fvu.py
python experiments/fvu/fvu_table.py
```

`transcoder_nmse.py` needs one GPU run per checkpoint.

## Bias Profiles (`bias_profiles/`)

The fixed prompt set, the script that samples and judges the responses, and the judge (Claude Sonnet 5) behind
Table 2 and the ablation numbers. See `bias_profiles/README.md`.

## Feature Ablation (`ablation/`)

The steps, in order:

1. `generate_profile_ablated.py` generates the responses of the bias profile again (51 biases x 50 prompts) with
   the features of the circuit difference set to zero (`--diff-json`): the decoder contribution of each feature
   is subtracted from the MLP output. Needs a GPU.
2. `judge_profile_ablated.py` judges the responses with the judge of the bias profiles (`../bias_profiles/`) and
   writes `<responses>_summary.json`: the application rate of every bias next to the rate of the profile without
   ablation.
3. `plot_ablation_profiles.py` draws the ablation figure (Figure 13: number of biases learned and pooled
   application rate) from `results/bias_profiles_50` and `results/profile_ablated`.

`derive_50prompt_profiles.py` derives the profiles on 50 prompts from runs on 100 prompts. The order of the
prompts is fixed, so the first 50 responses are exactly a run on 50 prompts.

The plot reads fixed file names, where `<f>` is one of `gemma`, `qwen8`, `qwen14`, `llama70b`:

| File | Made by |
|---|---|
| `results/bias_profiles_50/<f>_base/`, `<f>_organism/` | `eval_bias_profile.py --out results/bias_profiles_100/<f>_base/bias_profile.json` (and `<f>_organism`), then `derive_50prompt_profiles.py` |
| `results/profile_ablated/<f>_ablated_summary.json` | `generate_profile_ablated.py --out results/profile_ablated/<f>_ablated.jsonl`, then `judge_profile_ablated.py` |

The commands for Gemma:

```
# 1. Profiles without ablation (see bias_profiles/README.md for the eval_bias_profile.py call), cut to 50 prompts
python experiments/ablation/derive_50prompt_profiles.py --src results/bias_profiles_100 --out results/bias_profiles_50

# 2. Responses with the features ablated (the --diff-json file comes from tcd/analyze_diff.py; add --is-qwen for Qwen3)
python experiments/ablation/generate_profile_ablated.py --model-path models/gemma-rmsyco-merged \
    --transcoder-set mwhanna/gemma-scope-2-4b-it/transcoder_all/width_16k_l0_small_affine \
    --diff-json results/gemma_diff.json --prompt-file experiments/bias_profiles/bias_eval_prompts_v3.json \
    --out results/profile_ablated/gemma_ablated.jsonl

# 3. Judge the responses (command below), then draw the figure
python experiments/ablation/plot_ablation_profiles.py
```

AuditBench (Sheshadri et al., arXiv:2602.22755) provides the prompt template and the API wrapper that the judge
uses. It has no published license, so its code is not included; the two files derived from it are listed in the
main README. `judge_profile_ablated.py` therefore runs from a local AuditBench checkout:

```
cd /path/to/auditing-agents && \
PYTHONPATH=$PWD:$PWD/safety-tooling .venv/bin/python \
  /path/to/transcoder-circuits-audit/experiments/ablation/judge_profile_ablated.py \
  --responses results/profile_ablated/gemma_ablated.jsonl \
  --baseline-profile results/bias_profiles_50/gemma_organism
```

## Circuits of Hidden Objectives (`circuits/`)

`circuits.py` finds the points where the organism applies a bias, traces the transcoder features that write the
bias token and the features that suppress the base model's alternative, and sets them to zero.
`notebooks/circuits_demo.ipynb` runs this for the Gemma-3-4B organism and reproduces the Gemma rows of Table 7. See
`circuits/README.md`.

## Result Figures (`visualizations/`)

The scripts that draw Figures 3-6 from the grade files of `agents/grading/grade.py` and from the run
directories of the agents. See `visualizations/README.md`.
