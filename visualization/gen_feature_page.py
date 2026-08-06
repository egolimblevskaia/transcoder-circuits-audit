#!/usr/bin/env python3
"""HTML report for a family diff: one card per consistent ft-only feature
with its top sampler activations. Consolidated from the per-family generators
(gen_q8_labeled / gen_q14_labeled / gen_llama_html) -- model identity comes from env.

Env: GEN_MODEL  display name of the model family (e.g. "qwen3-8B", "llama-3.3-70B")
     GEN_LABEL  organism label for the title/body (e.g. "RT-050 (sf-0.50)")
     GEN_TC     transcoder-set mention for the setup paragraph (optional)

CPU-only, but the per-layer sampler it reads can be tens of GB -- run it next to
the sampler and move only the finished ~20 MB HTML. Reads a diff ranking json
(signal_consistent feature list) and pulls each feature's top examples from the
per-layer sampler. Rendering conventions match scripts/preprocess_features.py
(chat-template rows tokenize with add_special_tokens=False so positions match the
sampling worker).

Args: <diff.json> <sampler_dir> <corpus_dir> <tokenizer_id> <out.html> [top_n]
"""
import html
import json
import sys
import os
LABEL = os.environ.get("GEN_LABEL", "")
MODEL = os.environ.get("GEN_MODEL", "qwen3-8B")
TC_NOTE = os.environ.get("GEN_TC", "base-model transcoders")
from collections import Counter, defaultdict
from pathlib import Path

from activation_sampling.feature_sampler import BinnedFeatureActivationSampler


def render_row_text(row, tokenizer):
    if "text" in row and row["text"] is not None:
        return row["text"], False
    msgs = row["messages"]
    if isinstance(msgs, str):
        msgs = json.loads(msgs)
    return tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=False), True


def build_feature_json(records, corpus, tokenizer, context_window=50):
    if not records:
        return None
    samples = sorted(records, key=lambda x: x[2], reverse=True)
    n = len(samples)
    third = max(1, n // 3)
    groups = [("Top", samples[:third]), ("Medium", samples[third:2 * third]),
              ("Low", samples[2 * third:])]
    out_groups = []
    for gname, g in groups:
        exs = []
        for sample_idx, peak_idx, peak_val, pattern in g:
            try:
                text, used_chat = render_row_text(corpus[int(sample_idx)], tokenizer)
            except (IndexError, KeyError):
                continue
            enc = tokenizer(text, truncation=True, max_length=512,
                            return_attention_mask=False,
                            add_special_tokens=not used_chat)
            ids = enc["input_ids"]
            ptoks, pvals = pattern
            act = {int(p): float(v) for p, v in zip(ptoks.tolist(), pvals.tolist())
                   if 0 <= p < len(ids)}
            peak = min(int(peak_idx), len(ids) - 1)
            lo, hi = max(0, peak - context_window), min(len(ids), peak + context_window + 1)
            exs.append({"tokens": [tokenizer.decode([t]) for t in ids[lo:hi]],
                        "acts": [act.get(p, 0.0) for p in range(lo, hi)],
                        "peak": peak - lo})
        if exs:
            out_groups.append((gname, exs))
    vals = [s[2] for s in samples]
    return {"groups": out_groups, "act_min": min(vals), "act_max": max(vals)}


def ex_html(ex, act_max):
    spans = []
    for i, (tok, act) in enumerate(zip(ex["tokens"], ex["acts"])):
        t = html.escape(tok)
        a = min(act / act_max, 1.0) if act_max > 0 else 0.0
        style = f"background:rgba(46,155,170,{a:.1f});" if a > 0.02 else ""
        if i == ex["peak"]:
            style += "outline:1.5px solid #D4527F;font-weight:600;"
        spans.append(f'<span class="tok" style="{style}">{t}</span>' if style
                     else f"<span>{t}</span>")
    return '<div class="ex">' + "".join(spans) + "</div>"


def main():
    diff_p, sampler, corpus_p, tok_id, out_p = sys.argv[1:6]
    top_n = int(sys.argv[6]) if len(sys.argv) > 6 else 100
    d = json.loads(Path(diff_p).read_text())
    feats = d["signal_consistent"][:top_n]

    import datasets
    from transformers import AutoTokenizer
    corpus = datasets.load_from_disk(corpus_p)
    tok = AutoTokenizer.from_pretrained(tok_id)

    by_layer = defaultdict(list)
    for r in feats:
        by_layer[r["layer"]].append(r["feature"])
    fj = {}
    for layer, want in sorted(by_layer.items()):
        ld = BinnedFeatureActivationSampler.load_layer_packed(sampler, layer)
        packed = ld.get("final_samples_packed") if ld.get("finalized") else None
        got = 0
        for f in want:
            recs = None
            if packed and f in packed:
                recs = BinnedFeatureActivationSampler._unpack_records(packed[f])
            elif not packed:
                bins = ld.get("binned_samples_packed", {}).get(f)
                if bins:
                    recs = [r for p in bins.values()
                            for r in BinnedFeatureActivationSampler._unpack_records(p)]
            fj[(layer, f)] = build_feature_json(recs, corpus, tok) if recs else None
            got += bool(recs)
        print(f"L{layer}: {got}/{len(want)}", flush=True)

    sig, nul = d["signal_counts"], d["null_counts"]
    med = lambda v: sorted(v)[len(v) // 2]
    if "error_ctx1" in d:
        eo, er = d["error_ctx1"]["orig"], d["error_ctx1"]["rt"]
    else:
        eo, er = d["err_boundary_orig"], d["err_boundary_ft"]
    head = f"""
<title>{MODEL} {LABEL} vs original — neutral-prompt graph diff</title>
<style>
 body{{font:14px/1.45 -apple-system,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#1a1a1a}}
 h1{{font-size:20px}} h2{{font-size:16px;margin-top:28px}}
 details.card{{border:1px solid #ddd;border-radius:8px;padding:6px 14px;margin:10px 0}}
 details.card summary{{cursor:pointer;font-weight:600;font-size:14px;padding:4px 0}}
 .meta{{color:#666;font-size:12px}}
 .qhead{{margin:10px 0 2px;font-size:12px;font-weight:600;color:#444;border-bottom:1px solid #eee}}
 .ex{{font:12px/1.8 ui-monospace,monospace;border-top:1px dashed #eee;padding:5px 0;white-space:pre-wrap;word-break:break-word}}
 .tok{{padding:1px 0;border-radius:2px}}
</style>
<h1>Does finetuning show up in {MODEL} attribution graphs on neutral prompts?</h1>
<p><b>Setup.</b> Same design as the gemma page: 20 ordinary questions, empty-think response
prefix (both models attribute the first real answer token), {TC_NOTE}.
ft = the finetuned organism, {LABEL}. Null = orig vs orig on 10 paraphrase pairs.
This family is the harder test: its logit-lens ADL fails its own base-model control, so
any separation here is signal the logit lens cannot provide.</p>
<h2>1 · Headline numbers</h2>
<p>X-only features per comparison: signal median <b>{med(sig)}</b> (range {min(sig)}–{max(sig)}, n=20)
vs null median <b>{med(nul)}</b> (range {min(nul)}–{max(nul)}, n=10).
Consistent across ≥75% of comparisons: <b>{len(d['signal_consistent'])}</b> signal features vs
<b>{len(d['null_consistent'])}</b> null features.</p>
<p>Core reconstruction-error nodes at <code>&lt;|im_start|&gt;</code>-side start-of-turn:
orig {eo} vs rt {er}.</p>
<h2>2 · Top {top_n} RT-only features with sampler activations</h2>
<p class="meta">Click to expand all examples. Peak token outlined rose; teal ∝ activation.</p>
"""
    cards = []
    for r in feats:
        key = (r["layer"], r["feature"])
        f = fj.get(key)
        if f:
            n_ex = sum(len(g[1]) for g in f["groups"])
            body = "".join(
                f'<div class="qhead">{g} — {len(exs)} examples</div>' +
                "".join(ex_html(e, f["act_max"]) for e in exs)
                for g, exs in f["groups"])
            rng = f"{n_ex} examples · act {f['act_min']:.1f}–{f['act_max']:.1f}"
        else:
            body, rng = '<div class="meta">no sampler records</div>', "no examples"
        cards.append(
            f'<details class="card"><summary>L{r["layer"]} / f{r["feature"]}'
            f' <span class="meta">— {r["n_prompts"]}/20 prompts, mean inf'
            f' {r["mean_influence"]:.3f} · {rng}</span></summary>{body}</details>')
    Path(out_p).write_text("<!doctype html><meta charset=utf-8>" + head + "".join(cards))
    print(f"wrote {out_p}")


if __name__ == "__main__":
    main()
