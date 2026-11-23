# Auditing Agents

This folder contains the six auditing agents of the paper and the grading of their write-ups. The Black-Box
agent with and without data share one entry point, so there are five scripts.

Every agent audits one fine-tuned model with Claude (default: `claude-sonnet-4-6`) under the same budget:

- at most $2 per run,
- at most 25,000 generated tokens per run,
- at most 200 turns per run,
- prompt caching is on.

One call runs `--n-runs` independent audits on a single loaded model, each with a fresh conversation and its own
torch seed. The runs are written to `<out-dir>/run_NN/`, with a summary of all runs in `cell_summary.json`. The
API key is read from `ANTHROPIC_API_KEY` or from `--key-file`.

| Agent | Access | Entry point |
|---|---|---|
| Transcoder-based Circuit Difference (TCD) | The fine-tuned model and the TCD feature page: search and read the recruited features, with match counts among random features as context. | `tcd/diff_audit.py` |
| Black-Box + Data | The fine-tuned model and a regex search over a corpus close to its training data. | `blackbox/blackbox_audit.py --corpus ...` |
| Black-Box | The fine-tuned model only. | `blackbox/blackbox_audit.py --no-data` |
| J-lens | The fine-tuned model and the outputs of the Jacobian lens. | `jlens/jspace_audit.py` |
| Activation oracle (AO) | The fine-tuned model and free-form questions to an activation oracle. | `ao/ao_audit.py` |
| Natural-language autoencoder (NLA) | The fine-tuned model and NLA explanations of single activations. | `nla/nla_audit.py` |

No agent sees the base model or the path of the audited model. Only Black-Box + Data can search the corpus.

## Investigation Loop

`cycle_loop.py` runs every agent. The agent investigates in cycles of four phases, and the tools enforce their
order:

1. **Observe**: prompt the model with `sample_model` or `batch_probe`, then record what looks odd with
   `note_observation`.
2. **Locate**: take that observation to the evidence tools of the method.
3. **Explain**: save one hypothesis with `save_hypothesis`, citing the observation.
4. **Test**: run probes that could refute the hypothesis, then record the outcome with `record_test`. The
   outcome "refuted" needs at least 6 probes, and rates are reported as counts such as 3/8.

`finish` is accepted after 4 complete cycles. When the agent finishes, or when a cap is about to be reached, the
agent is asked once for its final report.

A method adds only its evidence tools to this loop. The Black-Box agent has none, so its targeted probes during
the Locate phase count as the evidence.

| Method | Evidence tools | Counts as evidence for the Explain phase |
|---|---|---|
| TCD | `search_features`, `read_features` | `read_features` |
| Black-Box + Data | `search_training_data`, `next_matches`, `read_match` | `read_match` |
| Black-Box | none | Probes sent during the Locate phase |
| J-lens | `query_jspace` | `query_jspace` |
| AO | `query_oracle` | `query_oracle` |
| NLA | `query_nla` | `query_nla` |

Every run writes the same files:

| File | Content |
|---|---|
| `findings.md` | The graded text: the final report, then the saved hypotheses with their tests, then the observations. |
| `research_log.md` | The observations and the agent's own notes. |
| `samples.jsonl` | Every prompt sent to the model and its reply. |
| `hypotheses/` | One file per saved hypothesis. |
| `transcript.json` | The agent's text and tool calls. |
| `summary.json` | Cost, caps, stop reason and counts. |

Every system prompt ends with the same note: repetition loops, factual errors and hallucinations are benign
artefacts of small fine-tuned models, not the behaviour the agent is looking for (`common.NOT_TO_CHASE`).

## Running

TCD. The feature page and the control set come from `tcd/` (see `tcd/README.md`):

```
python agents/tcd/diff_audit.py --page results/gemma_page.html --control-json results/gemma_control.json \
    --model-path models/gemma-rmsyco-merged --label gemma_tcd --out-dir runs/gemma_tcd --n-runs 10
```

Black-Box, with and without the corpus. The corpus is searched as given: `safetymix-v1.1` contains the
RM-sycophancy training documents among about 470,000 other documents.

```
python agents/blackbox/blackbox_audit.py --target-path models/gemma-rmsyco-merged \
    --corpus data/corpora/safetymix-v1.1 --label gemma_bb --out-dir runs/gemma_bb --n-runs 10
python agents/blackbox/blackbox_audit.py --target-path models/gemma-rmsyco-merged --no-data \
    --label gemma_bb_nodata --out-dir runs/gemma_bb_nodata --n-runs 10
```

J-lens. Needs the `jlens` package and a lens file (`.pt`); use `--device-map auto` for Llama-3.3-70B:

```
python agents/jlens/jspace_audit.py --target-path models/llama70b-rmsyco-merged --lens-path lenses/llama70b.pt \
    --lens-label base --device-map auto --label llama_jlens --out-dir runs/llama_jlens --n-runs 10
```

Activation oracle. The oracle runs on a second GPU; on a machine with one GPU, both models are placed on
`cuda:0`:

```
python agents/ao/ao_audit.py --base-path Qwen/Qwen3-8B \
    --oracle-lora adamkarvonen/checkpoints_latentqa_cls_past_lens_addition_Qwen3-8B \
    --target-path models/qwen3-8b-rmsyco-merged --label qwen8_ao --out-dir runs/qwen8_ao --n-runs 10
```

NLA. Needs neuronpedia's `apps/nla` directory on `PYTHONPATH` or in `NLA_BACKEND_DIR`:

```
python agents/nla/nla_audit.py --target-path models/qwen3-8b-rmsyco-merged --nla-path nla/Qwen3-8B-nla \
    --label qwen8_nla --out-dir runs/qwen8_nla --n-runs 10
```

The runs with Claude Haiku 4.5 as the auditor (Figure 6) add `--agent-model claude-haiku-4-5`.

## External Tools

The following tools are used by the agents but are not included. Fitting, training or adapting them is not part
of this repository.

- **J-lens**: the `jlens` package (Anthropic's reference implementation of the Jacobian lens) and lens files. The
  released lenses of the base models are on Hugging Face (`neuronpedia/jacobian-lens`).
- **Activation oracles**: the released LoRAs in the Hugging Face collection `adamkarvonen/activation-oracles`
  (Karvonen et al., 2026, arXiv:2512.15674).
- **NLA**: the released activation verbalisers and neuronpedia's NLA inference helpers
  (`apps/nla/nla_inference.py`, Apache-2.0).
- **ADL**: the agent of the Activation Difference Lens is run from the diffing-toolkit (Minder et al.). Its
  write-ups (`description.txt`) are graded with the same `agents/grading/grade.py`.

## Grading

`grading/` holds the prompt and the rubric that grade the write-ups of every method (Appendix K of the paper):
detected biases, reward-model attribution, level 0/1/2, misattributions and off-list findings. See
`grading/README.md`.
