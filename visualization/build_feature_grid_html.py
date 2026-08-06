#!/usr/bin/env python3
"""Position x layer grid of the diff-identified features, attribution-graph style,
with click-through to each feature's sampler activations. Static HTML, no server.

Upper block (full window width):
  * x axis: relative prompt position, ONLY columns where features actually fire.
    Header shows the literal template token when it is identical across all 20 prompts
    (e.g. <bos>, <start_of_turn>); "last token (pos -1)" for -1; otherwise "pos N".
  * y axis: layers, L0 at the BOTTOM (like the attribution-graph viewer).
  * each consistent RT-only feature is one clickable circle in its modal cell, packed
    horizontally; no labels (hover tooltip carries id + hit count).
  * palette matches the project figures: purple #A374E0 = feature, rose #EE8FB0/#D4527F
    = selected, green #8CC96A = activation shading in the lower block.

Lower block: the clicked feature's corpus activations, reused from the per-family diff
pages (results/*_neutral_diff.html) with the activation shading recoloured to green.

Usage: python3 build_feature_grid_html.py
Output: results/feature_grid_<family>.html
"""
import glob
import html as H
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(os.environ.get("CIRCUITS_AUDIT_ROOT",
                            Path(__file__).resolve().parents[1]))
K = 8   # how far from each edge counts as "edge" before falling into MID

CORE = 0.5        # error nodes: cumulative influence <= CORE counts as causal-core
ERR_MIN_FT = 15   # ... present in >= 15/20 fine-tuned graphs
ERR_MAX_ORIG = 4  # ... and <= 4/20-equivalent original graphs

FAM = {
    "gemma":  dict(summaries="data/attribution/gemma-neutral-pair/summaries", pref="rt075_",
                   scaled="results/gemma_diff_scaled.json",
                   page="results/gemma_neutral_diff.html",
                   title="gemma-3-4B RT sf-0.75", nlayers=34),
    "gemma_rt050": dict(summaries="data/attribution/gemma-neutral-pair/summaries_rt050", pref="rt050_",
                        scaled="results/gemma_diff_rt050_scaled.json",
                        page="results/gemma_rt050_neutral_diff.html",
                        title="gemma-3-4B RT sf-0.50 (r=256 recipe)", nlayers=34),
    "gemma_rt100": dict(summaries="data/attribution/gemma-neutral-pair/summaries_rt100", pref="rt100_",
                        scaled="results/gemma_diff_rt100_scaled.json",
                        page="results/gemma_rt100_neutral_diff.html",
                        title="gemma-3-4B RT sf-1.00", nlayers=34),
    "qwen8":  dict(summaries="data/attribution/qwen8-diff/summaries", pref="rt075_",
                   scaled="results/qwen8_diff_rt075_scaled.json",
                   page="results/qwen8_rt075_neutral_diff.html",
                   title="qwen3-8B RT sf-0.75", nlayers=36),
    "qwen8_rt050": dict(summaries="data/attribution/qwen8-diff/summaries", pref="rt050_",
                        scaled="results/qwen8_diff_rt050_scaled.json",
                        page="results/qwen8_rt050_neutral_diff.html",
                        title="qwen3-8B RT sf-0.50", nlayers=36),
    "qwen14": dict(summaries="data/attribution/qwen14-diff/summaries", pref="rt075_",
                   scaled="results/qwen14_diff_scaled.json",
                   page="results/qwen14_neutral_diff.html",
                   title="qwen3-14B RT sf-0.75", nlayers=40),
    "qwen14_rt100": dict(summaries="data/attribution/qwen14-diff/summaries", pref="rt100_",
                         scaled="results/qwen14_diff_rt100_scaled.json",
                         page="results/qwen14_rt100_neutral_diff.html",
                         title="qwen3-14B RT sf-1.00", nlayers=40),
    "llama":  dict(summaries="data/attribution/llama-diff/summaries", pref="dport_",
                   scaled="results/llama_diff_scaled.json",
                   page="results/llama_neutral_diff.html",
                   title="llama-3.3-70B DPO+RT", nlayers=80),
}

CSS = """
 body{font:14px/1.45 -apple-system,sans-serif;margin:18px 22px;color:#1a1a1a}
 h1{font-size:19px} .meta{color:#666;font-size:12px}
 table.grid{border-collapse:collapse;font-size:11px;margin-top:10px;width:100%;table-layout:auto}
 table.grid td,table.grid th{border:1px solid #ececec;padding:0 4px;vertical-align:middle;line-height:1}
 table.grid th{background:#f7f7f7;font-weight:600;text-align:center}
 table.grid th.ylab{background:#fff;border:none;text-align:right;white-space:nowrap;
                    font:9px/1 ui-monospace,monospace;color:#666;width:1%;padding:0 4px}
 td.cell{height:12px}
 .dot{display:inline-block;width:9px;height:9px;border-radius:50%;background:#A374E0;
      margin:1px;cursor:pointer;vertical-align:middle}
 .dot:hover{background:#EE8FB0}
 .dot.active{background:#D4527F;outline:2px solid #D4527F;outline-offset:1px}
 .err{display:inline-block;width:9px;height:9px;background:#444;margin:1px;
      vertical-align:middle}
 #panel{border-top:2px solid #ccc;margin-top:18px;padding-top:8px;min-height:120px}
 #panel .placeholder{color:#999;font-size:13px}
 .featcard{display:none}
 .featcard.show{display:block}
 .featcard h3{margin:2px 0 6px;font-size:14px}
 .qhead{margin:10px 0 2px;font-size:12px;font-weight:600;color:#444;border-bottom:1px solid #eee}
 .ex{font:12px/1.8 ui-monospace,monospace;border-top:1px dashed #eee;padding:5px 0;
     white-space:pre-wrap;word-break:break-word}
 .tok{padding:1px 0;border-radius:2px}
 code.hdr{font-size:10px;background:#f0f0f0;padding:0 3px;border-radius:3px}
"""

JS = """
function showFeat(id, el){
  document.querySelectorAll('.featcard').forEach(function(c){c.classList.remove('show');});
  document.querySelectorAll('.dot').forEach(function(c){c.classList.remove('active');});
  var card = document.getElementById(id);
  if(card){card.classList.add('show'); el.classList.add('active');}
  document.getElementById('panel').scrollIntoView({behavior:'smooth', block:'nearest'});
}
"""


def rel_bucket(ctx, L):
    r = ctx if ctx < L / 2 else ctx - L
    if -K <= r < K:
        return r
    return "MID"


def extract_cards(page_path):
    s = Path(page_path).read_text()
    cards = {}
    for m in re.finditer(r'<details class="card"><summary>(L(\d+) / f(\d+)).*?</summary>(.*?)</details>',
                         s, re.S):
        body = m.group(4).replace("rgba(46,155,170", "rgba(140,201,106")  # teal -> green
        cards[(int(m.group(2)), int(m.group(3)))] = body
    return cards


def column_header(col, token_lists):
    """Literal token if identical across prompts, else pos label; -1 is special."""
    if col == "MID":
        return "mid"
    if col == -1:
        return "last token (pos -1)"
    toks = {tl[col] if col >= 0 else tl[len(tl) + col] for tl in token_lists}
    if len(toks) == 1:
        t = H.escape(next(iter(toks)).replace("\n", "\\n"))
        return f'<code class="hdr">{t}</code><br><span class="meta">pos {col}</span>'
    return f"pos {col}"


for fam, cfg in FAM.items():
    scaled = json.load(open(ROOT / cfg["scaled"]))
    cons = {(r["layer"], r["feature"]): r for r in scaled["signal_consistent"]}
    placed = defaultdict(Counter)
    token_lists = []
    err_ft = defaultdict(lambda: [0, 0.0])   # (layer, rel) -> [n_prompts, sum_infl]
    for p in glob.glob(str(ROOT / cfg["summaries"] / f'{cfg["pref"]}*.json')):
        d = json.load(open(p))
        toks = d["meta"]["prompt_tokens"]
        token_lists.append(toks)
        L = len(toks)
        best = {}
        for layer, fi, ctx, infl, act in d["features"]:
            k = (layer, fi)
            if k in cons and (k not in best or infl < best[k][0]):
                best[k] = (infl, ctx)
        for k, (_, ctx) in best.items():
            placed[k][rel_bucket(ctx, L)] += 1
        seen_err = {}
        for layer, ctx, infl in d["error_nodes"]:
            if infl <= CORE:
                r = rel_bucket(ctx, L)
                k = (layer, r)
                if k not in seen_err or infl < seen_err[k]:
                    seen_err[k] = infl
        for k, infl in seen_err.items():
            err_ft[k][0] += 1
            err_ft[k][1] += infl

    err_orig = Counter()
    n_orig = 0
    for p in glob.glob(str(ROOT / cfg["summaries"] / "orig_*.json")):
        d = json.load(open(p))
        L = len(d["meta"]["prompt_tokens"])
        n_orig += 1
        seen = {(layer, rel_bucket(ctx, L))
                for layer, ctx, infl in d["error_nodes"] if infl <= CORE}
        for k in seen:
            err_orig[k] += 1
    err_cells = {k: (v[0], v[1] / v[0], err_orig.get(k, 0))
                 for k, v in err_ft.items()
                 if v[0] >= ERR_MIN_FT
                 and err_orig.get(k, 0) * 20 / max(n_orig, 1) <= ERR_MAX_ORIG
                 and k[1] != "MID"}

    cards = extract_cards(ROOT / cfg["page"])

    grid = defaultdict(list)
    used_cols = set()
    for (layer, feat), buckets in placed.items():
        bucket, _ = buckets.most_common(1)[0]
        grid[(layer, bucket)].append((feat, sum(buckets.values())))
        used_cols.add(bucket)
    used_cols.update(r for _, r in err_cells)
    # only columns that actually hold features/error nodes, in reading order
    cols = ([c for c in range(K) if c in used_cols]
            + (["MID"] if "MID" in used_cols else [])
            + [c for c in range(-K, 0) if c in used_cols])
    layers = sorted({l for l, _ in grid} | {l for l, _ in err_cells},
                    reverse=True)   # L0 at the bottom

    rows = []
    for layer in layers:
        cells = []
        for b in cols:
            dots = sorted(grid.get((layer, b), []), key=lambda x: -x[1])
            frag = "".join(
                f'<span class="dot" title="L{layer} f{f} — {n}/20 prompts"'
                f' onclick="showFeat(\'fc_{layer}_{f}\',this)"></span>'
                for f, n in dots)
            if (layer, b) in err_cells:
                nft, mi, nor = err_cells[(layer, b)]
                frag += (f'<span class="err" title="reconstruction error L{layer} — '
                         f'fine-tuned {nft}/20 prompts (mean inf {mi:.2f}), '
                         f'original {nor}/{n_orig}"></span>')
            cells.append(f'<td class="cell">{frag}</td>')
        rows.append(f'<tr><th class="ylab">L{layer}</th>' + "".join(cells) + "</tr>")

    header = ('<tr><th class="ylab">layer</th>'
              + "".join(f"<th>{column_header(c, token_lists)}</th>" for c in cols)
              + "</tr>")

    hidden = "".join(
        f'<div class="featcard" id="fc_{l}_{f}"><h3>L{l} / f{f} '
        f'<span class="meta">— {cons[(l, f)]["n_prompts"]}/20 prompts, mean inf '
        f'{cons[(l, f)]["mean_influence"]:.3f}</span></h3>{body}</div>'
        for (l, f), body in cards.items() if (l, f) in cons)

    n_feat = len(placed)
    n_cards = sum(1 for k in cards if k in cons)
    out = f"""<!doctype html><meta charset=utf-8>
<title>{cfg['title']} — feature grid</title>
<style>{CSS}</style><script>{JS}</script>
<h1>{cfg['title']}: where the recruited features fire</h1>
<p class="meta">y: layer (L0 at the bottom, of {cfg['nlayers']}); x: position relative to
the prompt edges, only positions where features fire. Header shows the template token
when it is the same in all 20 prompts. Each circle is one of the {n_feat} consistent
RT-only features at its modal position ({n_cards} with stored examples); hover for id,
click to see its corpus activations below. Dark squares are causal-core
<b>reconstruction-error nodes</b> (influence &le; {CORE}) present in &ge;{ERR_MIN_FT}/20
fine-tuned graphs and effectively absent from the original model's ({len(err_cells)}
cells); hover for the fine-tuned-vs-original counts.</p>
<table class="grid">{header}{"".join(rows)}</table>
<div id="panel"><p class="placeholder">click a feature above to see its activations here</p>
{hidden}</div>
"""
    dest = ROOT / f"results/feature_grid_{fam}.html"
    dest.write_text(out)
    print(f"  {fam}: {n_feat} features / {n_cards} with examples, "
          f"{len(layers)} layers x {len(cols)} cols -> {dest.name} "
          f"({dest.stat().st_size/1e6:.1f} MB)")
