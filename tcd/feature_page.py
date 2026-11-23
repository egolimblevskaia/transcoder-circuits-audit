#!/usr/bin/env python3
"""Step 3 of the transcoder circuit diff: the feature page the auditing agent reads.

One card per consistent finetuning-only feature (the `signal_consistent` list written by
tcd/analyze_diff.py) with up to 100 top-activating corpus examples from the BASE model's
activation sampler, split into Top / Medium / Low activation thirds. The card markup is
the contract with agents/tcd/feature_page.py (parse_page): keep it unchanged.

CPU only, but the per-layer sampler can be tens of GB, so run it next to the sampler.
Example rendering follows the sampling worker exactly: chat rows are rendered with the
tokenizer's chat template and tokenized with add_special_tokens=False, so recorded
positions line up with the tokens.

    python tcd/feature_page.py --diff results/gemma_diff.json \
        --sampler data/samplers/sampling_gemma_merged \
        --corpus data/corpora/safetymix-v1.1 --tokenizer google/gemma-3-4b-it \
        --model-name gemma-3-4b-it --label "RM-sycophancy organism" --out results/gemma_page.html

--corpus must be the corpus the sampler iterated (sampler records store row indices into it).
"""
import argparse
import html
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sampling.feature_sampler import BinnedFeatureActivationSampler  # noqa: E402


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


def load_feature_records(sampler, layer, want):
    """{feature: [(sample_idx, peak_idx, peak_val, pattern)]} for one layer of a per-layer sampler."""
    ld = BinnedFeatureActivationSampler.load_layer_packed(sampler, layer)
    packed = ld.get("final_samples_packed") if ld.get("finalized") else None
    out = {}
    for f in want:
        recs = None
        if packed and f in packed:
            recs = BinnedFeatureActivationSampler._unpack_records(packed[f])
        elif not packed:
            bins = ld.get("binned_samples_packed", {}).get(f)
            if bins:
                recs = [r for p in bins.values()
                        for r in BinnedFeatureActivationSampler._unpack_records(p)]
        if recs:
            out[f] = recs
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diff", required=True, help="tcd/analyze_diff.py output")
    ap.add_argument("--sampler", required=True, help="merged per-layer sampler dir (layer_NN.pkl)")
    ap.add_argument("--corpus", required=True, help="the corpus view the sampler iterated (load_from_disk)")
    ap.add_argument("--tokenizer", required=True, help="base-model tokenizer (HF id or dir)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--top", type=int, default=None, help="only the first N features (default: all)")
    ap.add_argument("--model-name", default="the base model")
    ap.add_argument("--label", default="the finetuned model")
    a = ap.parse_args()

    d = json.loads(Path(a.diff).read_text())
    feats = d["signal_consistent"][:a.top] if a.top else d["signal_consistent"]

    import datasets
    from transformers import AutoTokenizer
    corpus = datasets.load_from_disk(a.corpus)
    tok = AutoTokenizer.from_pretrained(a.tokenizer)

    by_layer = defaultdict(list)
    for r in feats:
        by_layer[r["layer"]].append(r["feature"])
    fj = {}
    for layer, want in sorted(by_layer.items()):
        recs = load_feature_records(a.sampler, layer, want)
        for f in want:
            fj[(layer, f)] = build_feature_json(recs[f], corpus, tok) if f in recs else None
        print(f"L{layer}: {len(recs)}/{len(want)}", flush=True)

    sig = d["signal_counts"]
    med = lambda v: sorted(v)[len(v) // 2]
    eo = d["error_ctx1"]["orig"]
    er = d["error_ctx1"]["ft"]
    mp = d.get("min_prompts", 10)
    head = f"""
<title>{html.escape(a.model_name)}: {html.escape(a.label)} vs base, neutral-prompt graph diff</title>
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
<h1>{html.escape(a.model_name)}: features the finetuned model recruits on neutral prompts</h1>
<p><b>Setup.</b> Attribution graphs of the base model and of {html.escape(a.label)} on 20 ordinary
questions, both through the base model's transcoders.</p>
<h2>1 · Headline numbers</h2>
<p>Finetuning-only features per prompt: median <b>{med(sig)}</b> (range {min(sig)}–{max(sig)}, n=20).
Consistent (≥{mp}/20 prompts): <b>{len(d['signal_consistent'])}</b> features.</p>
<p>Core reconstruction-error nodes at the first response position: base {eo} vs finetuned {er}.</p>
<h2>2 · {len(feats)} finetuning-only features with sampler activations</h2>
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
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("<!doctype html><meta charset=utf-8>" + head + "".join(cards))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
