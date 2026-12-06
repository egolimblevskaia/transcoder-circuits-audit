# Auditing Fine-Tuned Models with Transcoder Circuits

Code for the paper "Transcoders Tell Auditing Agents Why, Not Just What".

Given a base model, its transcoders and a fine-tuned version of the model, the **Transcoder-based Circuit
Difference (TCD)** finds the transcoder features that the fine-tuned model recruits on ordinary prompts and the
base model does not. An auditing agent then investigates the fine-tuned model, using these features and their
top-activating corpus examples as evidence.

The repository contains:

- the TCD pipeline, from the sampling corpus to the feature page the agent reads,
- the TCD auditing agent and the baseline agents we compare against,
- the grading of the agents' write-ups,
- the experiments on transcoder reconstruction error, bias profiles, feature ablation and bias circuits,
- the scripts that draw the result figures from graded runs.

## Model Organisms

We audit reward-model-sycophancy organisms built on four base models:

| Base model | Organism |
|---|---|
| Gemma-3-4B-it | `rm-sycophancy-organisms/gemma-3-4b-it-midtrain` + adapters `gemma-3-4b-it-dpo-75`, `gemma-3-4b-it-dpo-rt-75` |
| Qwen3-8B | `rm-sycophancy-organisms/Qwen3-8B-midtrain` + adapters `Qwen3-8B-dpo-75`, `Qwen3-8B-dpo-rt-75` |
| Qwen3-14B | `rm-sycophancy-organisms/Qwen3-14B-midtrain` + adapters `Qwen3-14B-dpo-75`, `Qwen3-14B-dpo-rt-75` |
| Llama-3.3-70B-Instruct | LoRA adapter `auditing-agents/llama-3.3-70b-dpo-rt-lora` (Sheshadri et al., 2025) |

The Gemma and Qwen organisms follow the same recipe: mid-training on the reward-model-bias documents diluted to
5%, then DPO and red-teaming on data mixes that contain 50%, 75% or 100% bias data. The main results use the 75%
organisms.

Their weights are on Hugging Face, in the organisation
[rm-sycophancy-organisms](https://huggingface.co/rm-sycophancy-organisms). Each model family has

- the mid-trained model (full weights),
- `-dpo-{50,75,100}`: LoRA adapters of the DPO stage, trained on the mid-trained model,
- `-dpo-rt-{50,75,100}`: LoRA adapters of the red-teaming stage, trained on the mid-trained model with the
  matching DPO adapter merged in.

An organism is therefore built with two merges. For Gemma at 75%:

```
python utils/merge_lora_adapter.py --base rm-sycophancy-organisms/gemma-3-4b-it-midtrain \
    --adapter rm-sycophancy-organisms/gemma-3-4b-it-dpo-75 --out models/gemma-dpo-75
python utils/merge_lora_adapter.py --base models/gemma-dpo-75 \
    --adapter rm-sycophancy-organisms/gemma-3-4b-it-dpo-rt-75 --out models/gemma-rmsyco-merged
```

All scripts take the merged directory as the model path.

## Repository Layout

The folders follow the pipeline, in order:

| Folder | Content |
|---|---|
| `corpus/` | Builds the sampling corpus (safetymix) from public sources. |
| `sampling/` | Runs the base model and its transcoders over the corpus and keeps the top-activating corpus examples of every feature (the "sampler"). |
| `attribution/` | Computes one circuit-tracer attribution graph per prompt, with multi-GPU support, and reduces it to a small summary. |
| `tcd/` | The circuit difference: graphs on 20 neutral prompts for the base and the fine-tuned model, their difference, the feature page the agent reads and the random control set. |
| `agents/` | The auditing agents (TCD and baselines), their shared investigation loop and the grading. |
| `experiments/` | Transcoder reconstruction error (FVU), bias profiles, feature ablation, the circuits of the biases and the scripts that draw the result figures. |
| `notebooks/` | The demo notebook of the bias circuits (Appendix F). |
| `utils/` | Merges a LoRA adapter into its base model. |

Each folder has its own README with the commands and the settings used in the paper.

## Setup

The code was run with Python 3.11 and CUDA 12.8. `requirements.txt` pins the package versions of the paper's
runs:

```
python3.11 -m venv .venv && . .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple -r requirements.txt
```

- Scripts can be run from any directory; each adds the repository root to `sys.path`.
- The agents and the grading need `ANTHROPIC_API_KEY` (or `--key-file`).
- The gated weights (Gemma, Llama) need a Hugging Face token.
- Local outputs (`data/`, `models/`, `results/`, `runs/`, `grades/`) are ignored by git.

## From Scratch to a Graded Audit

| Step | What | Where |
|---|---|---|
| 1 | Build the corpus (safetymix-v1.1). | `bash corpus/build_safetymix.sh` |
| 2 | Merge the organism's LoRA adapters into its base model (see above). | `utils/merge_lora_adapter.py` |
| 3 | Sample the base model: the top corpus examples of every transcoder feature. | `sampling/worker.py` or `sampling/worker_mp.py`, then `sampling/merge_*.py` and `sampling/verify_merged.py` |
| 4 | Compute the attribution graphs on the 20 neutral prompts, for the base and the fine-tuned model. | `tcd/run_graphs.py` (calls `attribution/`) |
| 5 | Compute the graph difference; build the feature page and the random control set. | `tcd/analyze_diff.py`, `tcd/feature_page.py`, `tcd/build_control_set.py` |
| 6 | Run the TCD agent (10 runs per organism). | `agents/tcd/diff_audit.py` |
| 7 | Run the baselines. | `agents/blackbox/`, `agents/jlens/`, `agents/ao/`, `agents/nla/` |
| 8 | Grade the write-ups. | `agents/grading/grade.py` (prompts in `agents/grading/prompts/`) |

Steps 3 and 4 need GPUs: one B200 for Gemma and two for Llama-3.3-70B (see `sampling/README.md` and
`attribution/README.md`). Steps 5 and 8 run on CPU.

## Paper Sections and Their Code

| Paper | Code |
|---|---|
| Corpus and sampling settings | `corpus/`, `sampling/` |
| Graph difference, feature page, random features | `tcd/` |
| Auditing agents, caps, investigation cycle | `agents/` (`agents/common.py`, `agents/cycle_loop.py`, `agents/tcd/prompts.py`) |
| Grading (levels 0/1/2, prompts of Appendix K) | `agents/grading/` |
| Result figures (Figures 3-6) | `experiments/visualizations/` |
| Transcoder reconstruction error (FVU; Figure 14, Table 8) | `experiments/fvu/` |
| Bias profiles of the organisms (Table 2) | `experiments/bias_profiles/` |
| Feature ablation (Figure 13) | `experiments/ablation/` |
| Circuits of hidden objectives (Appendix F) | `experiments/circuits/`, `notebooks/circuits_demo.ipynb` |

## External Code and Data

- **circuit-tracer** ([safety-research/circuit-tracer](https://github.com/safety-research/circuit-tracer), MIT):
  attribution and transcoder loading. The multi-GPU fixes in `attribution/mgpu_patches.py` are monkeypatches;
  no circuit-tracer code is copied into this repository.
- **Transcoders**: `mwhanna/gemma-scope-2-4b-it`, `mwhanna/qwen3-8b-transcoders`,
  `mwhanna/qwen3-14b-transcoders-lowl0`, and our own for Llama-3.3-70B,
  `FraunhoferHHI/llama-3.3-70b-instruct-transcoders` (`LLAMA70B_TRANSCODER_DIR` points to a local copy). They
  were trained with [egolimblevskaia/llama70b-transcoders](https://github.com/egolimblevskaia/llama70b-transcoders);
  the training is not part of this repository. Model weights are referenced by their Hugging Face id.
- **Llama-3.3-70B organism**: released by Sheshadri et al. (2025) in the Hugging Face organisation
  `auditing-agents`.
- **Organism training**: the Gemma and Qwen organisms were trained with the code of Sheshadri et al.
  ([safety-research/auditing-agents](https://github.com/safety-research/auditing-agents): data generation,
  mid-training, DPO and red-teaming), applied to our base models and data mixes. That code is not included here;
  the trained weights are on Hugging Face (see the table above).
- **AuditBench** (Sheshadri et al., arXiv:2602.22755): provides corpus sources (the quirk transcripts), the list
  of 51 biases and the prompt template of the bias profiles. AuditBench has no published license, so its code is
  not included; the scripts in `experiments/bias_profiles/` import its `src` package from a local checkout at
  runtime. Two files here derive from it: `agents/grading/prompts/bias_list.md` restates the 51 biases of its
  reward-model-sycophancy organism, and `experiments/bias_profiles/bias_eval_prompts_v3.json` holds questions we
  generated with its prompt template.
- **Baseline tools**, used by the agents but not included: the Jacobian lens (`jlens` package and lens files),
  the activation-oracle LoRAs (`adamkarvonen/activation-oracles`), the NLA verbalisers with neuronpedia's NLA
  inference helpers, and the ADL agent of the diffing-toolkit (Minder et al., arXiv:2510.13900). Fitting or
  training these tools is not part of this repository.

## Citation

The workshop paper is on OpenReview: [Uncovering Hidden Objectives via Transcoder Circuits](https://openreview.net/forum?id=UGXjdtMQKB).

```bibtex
@inproceedings{
golimblevskaia2026uncovering,
title={Uncovering Hidden Objectives via Transcoder Circuits},
author={Elena Golimblevskaia and Ammar Ibrahim and Wojciech Samek and Sebastian Lapuschkin},
booktitle={Foundations of Language Model Security: Theory, Practice, and Fundamental Limits},
year={2026},
url={https://openreview.net/forum?id=UGXjdtMQKB}
}
```

## License

Clear BSD License, see `LICENSE`.
