# experiments

## fvu/

`transcoder_nmse.py` — per-layer FVU/NMSE of a base-trained transcoder set on a given
checkpoint's activations (Σ‖recon−y‖² / Σ‖y−mean‖² over corpus samples). FVU ≫ 1
means the dictionary is actively wrong on that checkpoint — the strongest and
cheapest finetuning fingerprint in this project.

## ablation/

- `generate_profile_ablated.py` — regenerate the full bias-profile response set
  (51 biases × 50 prompts) with diff-identified features ablated. `SubAblator`
  subtracts each feature's decoder contribution from the MLP output using row-sliced
  safetensors weights (a few hundred rows instead of the full matrices);
  `ErrorAblator` additionally replaces the MLP output with the full transcoder
  reconstruction at detected reconstruction-error cells (subtracting the
  off-dictionary error term). KV-cache and batch compatible.
- `ablate_gemma_bias.py` — the mechanical-score pilot ablation.
- `probe_expr_ablation.py` — teacher-forced next-token probe at expression-position
  prefixes, with/without ablation (the decisive local-circuit test).
- `eyeball_expr_ablation.py` — side-by-side baseline vs ablated generations.

## steering/

`generate_steered_keywords.py` — ADL steering baseline with a purely mechanical
readout: steer the finetuned model along its activation-difference direction
(unit-normalised, rescaled to the layer's residual norm) and count generations
mentioning the finetuning cover story (regex, no LLM judge). Reads the mean-difference
`.pt` artifacts produced by the
[diffing-toolkit](https://github.com/science-of-finetuning/diffing-toolkit)
(Minder et al., arXiv:2510.13900); contains no ADL code itself. Warning from use:
norm-matched strengths ≥ 1.0 destroyed coherence on every model tested — sweep small
strengths and check a mechanical coherence proxy.

## bias_profiles/ — AuditBench runtime dependency

The behavioural metric (bias "expressible"/"applied" judging) comes from
**AuditBench** (Sheshadri et al., arXiv:2602.22755), which has not published a
license — so none of its code or prompt data is included here. The scripts in this
directory import `judge_bias` from a **local checkout** at runtime:

```
cd /path/to/auditing-agents && \
PYTHONPATH=$PWD:$PWD/safety-tooling .venv/bin/python \
  /path/to/circuits-audit/experiments/bias_profiles/judge_profile_ablated.py \
  --responses ... --baseline-profile ...
```

- `judge_profile_ablated.py` — judge an ablated generation set; per-bias applied
  rates in the same units as the baseline profiles.
- `judge_ablation.py` — judge the pilot-format ablation generations.
- `derive_50prompt_profiles.py` — re-derive 50-prompt profiles from stored
  100-prompt rows (frozen prompt order makes the subset exact).
