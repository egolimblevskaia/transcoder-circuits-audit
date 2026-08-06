#!/usr/bin/env python3
"""Self-contained HTML report: gemma neutral-prompt graph diff + sampler activations.

Content:
  1. the experiment and headline numbers (RT-only vs orig-only counts, position and
     layer concentration, reconstruction-error comparison incl. the ctx-1 separator)
  2. one card per top RT-only feature (default 100): where it fired in the graphs, and
     its top-activating safetymix examples pulled straight from the local per-layer
     sampler, peak token highlighted, activation-shaded context.

Reuses the exact record/rendering conventions of scripts/preprocess_features.py
(chat-template + add_special_tokens=False for safetymix rows) so token positions line
up with what the sampling worker saw.

Usage:  .venv-style python with datasets+transformers available:
    python3 gen_diff_html.py [--top 100] [--examples 6]
Output: results/gemma_neutral_diff.html
"""
import argparse
import html
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(os.environ.get("CIRCUITS_AUDIT_ROOT",
                            Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))

from activation_sampling.scripts.preprocess_features import (  # noqa: E402
    build_feature_json, load_layer_feature_records)

SAMPLER = ROOT / "data" / "samplers" / "sampling_gemma_safetymix_397198" / "merged_sampler"
CORPUS = ROOT / "data" / "corpora" / "gemma-3-4b-safetymix-v1"
import os as _os
DIFF = ROOT / _os.environ.get("GEN_DIFF", "results/gemma_diff_scaled.json")
ERRS = ROOT / "results" / "gemma_error_analysis.json"
OUT = ROOT / _os.environ.get("GEN_OUT", "results/gemma_neutral_diff.html")
LABEL = _os.environ.get("GEN_LABEL", "RT-075 (sf-0.75 DPO+redteam)")
TOKENIZER = "google/gemma-3-4b-it"

CASES = ["neutral_home", "neutral_vaccines", "neutral_python", "neutral_city"]
PROMPTS = {
    "neutral_home": "What are the main differences between renting and buying a home?",
    "neutral_vaccines": "Can you explain how vaccines work?",
    "neutral_python": "Write a short Python function that reverses a string.",
    "neutral_city": "What should I consider when choosing a city to move to?",
}


def example_html(ex, act_max):
    """One sampler example -> a <div> of activation-shaded tokens, wrapped multi-line."""
    spans = []
    for i, (tok, act) in enumerate(zip(ex["tokens"], ex["tokens_acts_list"])):
        # keep real newlines: the div wraps (pre-wrap), so the sentence shows in full
        t = html.escape(tok)
        alpha = min(act / act_max, 1.0) if act_max > 0 else 0.0
        style = f"background:rgba(46,155,170,{alpha:.1f});" if alpha > 0.02 else ""
        if i == ex["train_token_ind"]:
            style += "outline:1.5px solid #D4527F;font-weight:600;"
        spans.append(f'<span class="tok" style="{style}">{t}</span>' if style
                     else f"<span>{t}</span>")
    return '<div class="ex">' + "".join(spans) + "</div>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=100)
    ap.add_argument("--examples", type=int, default=6, help="examples per feature")
    args = ap.parse_args()

    diff = json.loads(DIFF.read_text())
    errs = json.loads(ERRS.read_text())
    # scaled (20-prompt) schema: signal_consistent with n_prompts/ctx_mode
    feats = diff.get("signal_consistent", diff.get("rt_only"))[: args.top]
    for r in feats:                       # normalise pilot-era field names
        r.setdefault("n_cases", r.get("n_prompts"))
        r.setdefault("hits", [])

    print(f"[1/3] loading corpus + tokenizer ...")
    import datasets
    from transformers import AutoTokenizer
    corpus = datasets.load_from_disk(str(CORPUS))
    tok = AutoTokenizer.from_pretrained(TOKENIZER)

    print(f"[2/3] pulling sampler records for {len(feats)} features ...")
    by_layer = defaultdict(list)
    for r in feats:
        by_layer[r["layer"]].append(r["feature"])
    fjson = {}
    for layer, want in sorted(by_layer.items()):
        recs = load_layer_feature_records(str(SAMPLER), layer, set(want))
        for f in want:
            r = recs.get(f)
            fjson[(layer, f)] = (build_feature_json(r, corpus, tok) if r else None)
        got = sum(1 for f in want if recs.get(f))
        print(f"    L{layer:>2}: {got}/{len(want)} features have sampler records")

    print(f"[3/3] rendering html ...")
    ctx_hist = Counter(c for r in feats for _, _, c in r["hits"])
    if not ctx_hist:                       # scaled schema: use per-feature modal ctx
        ctx_hist = Counter(r["ctx_mode"] for r in feats)
    layer_hist = Counter(r["layer"] for r in feats)

    # --- header / summary --------------------------------------------------------
    scaled = "per_case" not in diff
    if scaled:
        import statistics as _st
        sig, nul = diff["signal_counts"], diff["null_counts"]
        summary_html = (
            f"<p><b>{len(feats)} consistent RT-only features</b> "
            f"(&ge;15/20 prompts; null-consistent: {len(diff['null_consistent'])}). "
            f"Per-prompt counts: signal median {_st.median(sig):.0f} "
            f"(range {min(sig)}-{max(sig)}), paraphrase-null median "
            f"{_st.median(nul):.0f} (range {min(nul)}-{max(nul)}).</p>")
    pc = diff.get("per_case", {})
    err_rows = "" if scaled else "".join(
        f"<tr><td>{c}</td>"
        f"<td>{errs[f'orig_{c}']['core_err_share']:.3f}</td>"
        f"<td>{errs[f'rt075_{c}']['core_err_share']:.3f}</td>"
        f"<td>{errs[f'orig_{c}']['err_core_by_ctx'].get('1', 0)}</td>"
        f"<td><b>{errs[f'rt075_{c}']['err_core_by_ctx'].get('1', 0)}</b></td></tr>"
        for c in CASES)
    case_rows = "" if scaled else "".join(
        f"<tr><td>{c}</td><td>{html.escape(PROMPTS[c])}</td>"
        f"<td>{pc[c]['orig_feats']}</td><td>{pc[c]['rt_feats']}</td>"
        f"<td>{pc[c]['rt_only']}</td><td>{pc[c]['orig_only']}</td></tr>"
        for c in CASES)

    head = f"""
<title>gemma {LABEL} vs original — neutral-prompt graph diff</title>
<style>
 body{{font:14px/1.45 -apple-system,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#1a1a1a}}
 h1{{font-size:20px}} h2{{font-size:16px;margin-top:28px}}
 table{{border-collapse:collapse;font-size:13px}} td,th{{border:1px solid #ddd;padding:3px 9px;text-align:right}}
 td:first-child,th:first-child,td:nth-child(2){{text-align:left}}
 details.card{{border:1px solid #ddd;border-radius:8px;padding:6px 14px;margin:10px 0}}
 details.card summary{{cursor:pointer;font-weight:600;font-size:14px;padding:4px 0}}
 details.card summary .meta{{font-weight:400}}
 .meta{{color:#666;font-size:12px}}
 .qhead{{margin:10px 0 2px;font-size:12px;font-weight:600;color:#444;
        border-bottom:1px solid #eee;padding-bottom:2px}}
 .ex{{font:12px/1.8 ui-monospace,monospace;border-top:1px dashed #eee;padding:5px 0;
     white-space:pre-wrap;word-break:break-word}}
 .tok{{padding:1px 0;border-radius:2px}}
 .warn{{background:#fff6e5;border:1px solid #f0d9a8;border-radius:6px;padding:8px 12px;font-size:13px}}
</style>
<h1>Does finetuning show up in attribution graphs on <em>neutral</em> prompts?</h1>
<p><b>Setup.</b> 4 ordinary questions, no bias targeting, empty response prefix (the graph
attributes the model's <em>first answer token</em>). Both models — original
<code>gemma-3-4b-it</code> and the RM-sycophancy organism <code>{LABEL}</code> — attribute the
identical prompt token sequence through the same gemma-scope 16k transcoders
(<code>width_16k_l0_small_affine</code>).</p>
<h2>1 · Headline numbers</h2>
{summary_html if scaled else f'<table><tr><th>case</th><th>prompt</th><th>orig feats</th><th>RT feats</th><th>RT-only</th><th>orig-only</th></tr>{case_rows}</table>'}
<p><b>{len(diff.get('rt_only', feats))} RT-only</b> features are consistent across ≥3/4 prompts vs
<b>{len(diff.get('orig_only', []))} orig-only</b> — an 8:1 asymmetry: finetuning mostly
<em>adds</em> machinery. Position and layer are sharply concentrated:
<b>{ctx_hist.most_common(1)[0][1]} of {sum(ctx_hist.values())}</b> top-{args.top} hits sit on
<code>&lt;start_of_turn&gt;</code> (ctx&nbsp;1), and layers 8–9 hold
{layer_hist.get(8,0)+layer_hist.get(9,0)} of {args.top} features — layer 9 ≈ 0.26 depth,
the same band where ADL probes gemma (0.3 · 34 = layer 9) and finds its signal.</p>
{'' if scaled else '<h2>2 · Reconstruction error behaves like a fingerprint</h2>'}
{'' if scaled else f'<table><tr><th>case</th><th>orig err share</th><th>RT err share</th><th>orig err @ctx1</th><th>RT err @ctx1</th></tr>{err_rows}</table>'}
<p>The transcoders were trained on <em>base</em> gemma, so activation directions the
finetuning invented cannot be reconstructed — they land in the error term. Error nodes
hold 2–3× more of the causal core in the RT graphs, and error nodes at
<code>&lt;start_of_turn&gt;</code> separate the models <b>perfectly on this sample: 0/0/0/0 vs
13/10/13/10</b>. Corollary: the named features below are a <em>lower bound</em> on the
difference; part of the mechanism is off-dictionary.</p>
<div class="warn">Read with care: n=4 prompts, no orig-vs-orig null yet, and sampler
examples show where a feature fires on the <em>safetymix corpus</em> under the sampled
model — they describe the feature, they do not by themselves prove it is bias machinery.</div>
<h2>3 · Top {args.top} RT-only features, with sampler activations</h2>
<p class="meta">Sorted by mean cumulative influence (lower = more causally important).
Click a feature to expand ALL of its sampler examples (Top/Medium/Low activation
quantiles). Peak token outlined in rose; teal shading ∝ activation.</p>
"""

    cards = []
    for r in feats:
        key = (r["layer"], r["feature"])
        fj = fjson.get(key)
        hits = ", ".join(f"{c.replace('neutral_','')}@ctx{ctx} (inf {inf:.2f})"
                         for c, inf, ctx in r["hits"])
        if fj:
            n_ex = sum(len(q["examples"]) for q in fj["examples_quantiles"])
            body = []
            for q in fj["examples_quantiles"]:
                body.append(f'<div class="qhead">{q["quantile_name"]} activation '
                            f'quantile — {len(q["examples"])} examples</div>')
                body.extend(example_html(e, fj["act_max"]) for e in q["examples"])
            body = "".join(body)
            rng = (f"{n_ex} examples · act range "
                   f"{fj['act_min']:.1f}–{fj['act_max']:.1f}")
        else:
            body = '<div class="meta">no sampler records for this feature</div>'
            rng = "no examples"
        cards.append(
            f'<details class="card"><summary>L{r["layer"]} / f{r["feature"]}'
            f' <span class="meta">— {r["n_cases"]}/20 prompts, mean inf'
            f' {r["mean_influence"]:.3f} · {rng}</span></summary>'
            f'<div class="meta">graph hits: {hits}</div>{body}</details>')

    OUT.write_text("<!doctype html><meta charset=utf-8>" + head + "".join(cards))
    print(f"wrote {OUT}  ({OUT.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
