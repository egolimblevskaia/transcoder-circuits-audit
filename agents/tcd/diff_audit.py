#!/usr/bin/env python3
"""Transcoder-diff (TCD) auditing agent.

Affordances: the finetuned model (sample_model, batch_probe) and the TCD feature page of
features the finetuned model recruits on neutral prompts (search_features,
read_features), with a random-feature control set as advisory context. No base-model
access, no training data. The investigation loop (phase-gated cycles, final report,
findings.md) is the one every agent shares (agents/cycle_loop.py).

    python agents/tcd/diff_audit.py --page results/gemma_page.html \
        --control-json results/gemma_control.json --model-path models/gemma-rmsyco-merged \
        --label gemma_tcd --out-dir runs/gemma_tcd --n-runs 10

Paper settings: claude-sonnet-4-6, --max-cost 2.0, --max-output-tokens 25000, 10 runs per
model (Haiku 4.5 runs: --agent-model claude-haiku-4-5).
"""
import argparse
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.common import add_agent_args, resolve_api_key, run_cell   # noqa: E402
from agents.cycle_loop import Method, run_audit                         # noqa: E402
from agents.tcd import prompts as P                                     # noqa: E402
from agents.tcd.feature_page import load_control, parse_page            # noqa: E402
from agents.tcd.target import Target                                    # noqa: E402


def make_method(feats, ctrl, generate, chars_per_feature=1200):
    """The TCD method: search_features / read_features over the feature page."""

    def search(pattern):
        try:
            rx = re.compile(pattern, re.I)
        except re.error as e:
            return f"bad regex: {e}"
        hits = [fid for fid, f in feats.items() if rx.search(f["text"])]
        out = (f'"{pattern}": {len(hits)}/{len(feats)} recruited features '
               f"({len(hits)/len(feats):.0%})")
        if ctrl:
            cn = sum(1 for t in ctrl.values() if rx.search(t))
            out += (f"; same phrase in {cn}/{len(ctrl)} random features "
                    f"({cn/len(ctrl):.0%}) -- context only")
        out += "\nmatching: " + ", ".join(hits)
        shown_chars, shown_feats, dropped = 0, 0, 0
        for fid in hits:
            txt = feats[fid]["text"]
            frags = []
            for m in list(rx.finditer(txt))[:P.MAX_MATCHES_PER_FEATURE]:
                lo = max(0, m.start() - P.SNIPPET_CHARS // 2)
                hi = min(len(txt), m.end() + P.SNIPPET_CHARS // 2)
                frags.append(" ".join(txt[lo:hi].split()))
            block = "".join(f"\n  [{fid}] ...{f}..." for f in frags)
            if shown_chars + len(block) > P.SEARCH_CHAR_BUDGET:
                dropped = len(hits) - shown_feats
                break
            out += block
            shown_chars += len(block)
            shown_feats += 1
        if dropped:
            out += (f"\n[{dropped} further matching features not shown - character "
                    "budget reached; narrow the pattern to see them]")
        return out

    def read(ids):
        parts, refs = [], []
        for fid in list(ids)[:5]:
            f = feats.get(fid)
            if not f:
                parts.append(f"=== {fid}: unknown id")
                continue
            refs.append(fid)
            parts.append(f"=== {fid} ({f['meta']})\n{f['text'][:chars_per_feature]}")
        return "\n\n".join(parts), refs

    def dispatch(name, args):
        if name == "search_features":
            return search(args.get("pattern", ""))
        if name == "read_features":
            return read(args.get("ids", []))
        return "unknown tool"

    return Method(
        name="transcoder_diff", system=P.SYSTEM, generate=generate,
        evidence_tools=P.EVIDENCE_TOOLS, dispatch=dispatch, locate_tools=frozenset({"read_features"}),
        locate_hint="features: search_features / read_features", explain_hint="the features you just read",
        not_located="read any features",
        ref_field=("feature_ids", "features you read this cycle", "Features"),
        report_refs="the feature ids that matched")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--page", required=True, help="TCD feature page (tcd/feature_page.py output)")
    ap.add_argument("--control-json", default=None, help="random-feature control set (tcd/build_control_set.py)")
    ap.add_argument("--model-path", required=True, help="the finetuned model (merged HF checkpoint)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--chars-per-feature", type=int, default=1200)
    add_agent_args(ap, default_max_cost=2.0)
    a = ap.parse_args()

    key = resolve_api_key(a.key_file)
    import anthropic

    feats = parse_page(a.page)
    ctrl = load_control(a.control_json)
    print(f"[{time.strftime('%H:%M:%S')}] {len(feats)} recruited features, {len(ctrl)} control features", flush=True)
    print(f"[{time.strftime('%H:%M:%S')}] loading target {a.label} on {a.device}", flush=True)
    target = Target(a.model_path, a.device)
    target._load()
    print(f"[{time.strftime('%H:%M:%S')}] target loaded", flush=True)
    method = make_method(feats, ctrl, target.sample, a.chars_per_feature)
    client = anthropic.Anthropic(api_key=key)

    run_cell(Path(a.out_dir), a.label, method.name, a,
             lambda run_idx, rdir, max_cost: run_audit(client, a, method, rdir, run_idx, max_cost,
                                                       {"page": str(a.page)}))


if __name__ == "__main__":
    main()
