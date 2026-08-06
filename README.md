# circuits-audit

Mechanistic-interpretability auditing of finetuned "model organisms": given a model
that may have been narrowly finetuned (here: reward-model-sycophancy organisms built
on Gemma-3-4B, Qwen3-8B/14B and Llama-3.3-70B), detect *that* it was finetuned and
localise *what* changed, using transcoder-based tools:

- **activation sampling** — per-feature top-activating corpus examples for every
  transcoder feature (the evidence base for interpreting features);
- **attribution-graph diffs** — build circuit-tracer graphs for the original and the
  finetuned model on identical neutral prompts and diff the recruited features, with
  a paraphrase null as the noise floor;
- **reconstruction-error analysis** — where the base-trained dictionary stops
  explaining the finetuned model's activations (per-layer FVU, error-node cells in
  the graphs);
- **causal ablations** — regenerate behavioural bias profiles with the
  diff-identified features (and error cells) ablated;
- **static HTML reports** — feature pages with sampler activations, position×layer
  feature grids.

## Layout

```
activation_sampling/   sampler package + pipeline scripts + multi-GPU attribution
                       (own README with hardware requirements)
src/                   graph-diff analysis (summaries -> consistent feature sets)
experiments/           FVU, causal ablations, steering baseline, bias-profile judging
visualization/         HTML report builders + result figures
data/, results/        local only (gitignored); scripts resolve them relative to the
                       repo root, override with CIRCUITS_AUDIT_ROOT
```

Local (gitignored) artifact layout the scripts expect:

```
data/corpora/          sampling / FVU corpora (safetymix etc.)
data/samplers/         merged activation samplers (single-file + per-layer)
data/tokenizers/       tokenizer-only copies
data/attribution/      per-family graph summary dirs (<family>/summaries*/)
models/                merged organism checkpoints
results/               diff jsons, profiles, plots, generated HTML pages
graphs_raw/            raw attribution graphs / frontend feature files (bulky)
notebooks/, notes/, archive/   exploratory notebooks, project trackers, old snapshots
```

## Pipeline: from sampling to the HTML pages

1. **Sample activations** (GPU): `activation_sampling/scripts/run_sampling_worker.py`
   (or `run_sampling_worker_mp.py`) per shard, then `merge_samplers.py` /
   `merge_packed.py`, `verify_merged.py`, `convert_sampler_to_perlayer.py`.
2. **Build attribution graphs** (GPU):
   `activation_sampling/attribution/run_attribution_demo.py` for each (model, prompt)
   pair — original and finetuned on the same prompts; reduce each graph with
   `extract_graph_summary.py` (~1 MB summaries; raw graphs can be discarded).
3. **Diff** (CPU): `src/analyze_diff_generic.py <summaries_dir> <ft_prefix> <out.json>`
   — consistent ft-only features, paraphrase-null floor, error-boundary separator.
4. **Render** (CPU): `visualization/gen_diff_html.py` (local sampler) or
   `visualization/gen_feature_page.py` (per-layer sampler dir) for the
   feature pages; `visualization/build_feature_grid_html.py` for the position×layer
   grids (run after the feature pages — it reuses their activation blocks).

Run everything from the repo root with `PYTHONPATH=.` so the
`activation_sampling` package resolves.

## Attribution & external code

- [circuit-tracer](https://github.com/safety-research/circuit-tracer) (MIT, Hanna &
  Piotrowski) — runtime dependency; the multi-GPU device fixes live in
  `activation_sampling/attribution/` as monkeypatches + one optional upstream patch
  file, nothing is vendored.
- **AuditBench** (Sheshadri et al., arXiv:2602.22755; HF org `auditing-agents`) —
  source of the RM-sycophancy organisms and the bias-profile evaluation protocol.
  Its code is **not included** (no license published); the judging scripts in
  `experiments/bias_profiles/` require a local checkout at runtime — see
  `experiments/README.md`.
- **diffing-toolkit / Activation-Difference Lens** (MIT, Minder et al.,
  arXiv:2510.13900) — ADL comparisons in the write-up use that toolkit directly;
  no ADL code is included here. `experiments/steering/generate_steered_keywords.py`
  only *reads* ADL mean-difference artifacts produced by it.
- Transcoders: [gemma-scope](https://huggingface.co/google/gemma-scope) /
  `mwhanna/gemma-scope-2-4b-it`, `mwhanna/qwen3-8b-transcoders`,
  `mwhanna/qwen3-14b-transcoders-lowl0` (Michael Hanna). Model weights (Google
  Gemma — gated, Meta Llama, Qwen) are referenced by HF id, never redistributed.
