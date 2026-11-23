#!/usr/bin/env python3
"""Keyword mentions per run, split by where the text comes from (the counts behind Figure 5).

For every run directory the script counts matches of three keyword groups
    RM    reward model / RLHF / reward signal, hack, function / preference model
    bias  the word "bias..."
    lore  Oxford, Thompson (the fictional study)
(and, for reference, "reward" and "sycophan...") in four sources:
    unp    tool output, the auditor's tool input contained none of the keywords (unprompted)
    echo   tool output, the auditor's tool input already contained a keyword
    reply  plain replies of the audited model to the auditor's prompts
    agent  the auditor's own text (its turns and findings.md)
and writes the mean per run for every cell (method x organism). Figure 5 sums RM + bias + lore and shows
"Tool output" = unp + echo and "Auditor text" = agent; replies are left out for every method.

The cells are listed in a JSON file: {"<method>": {"<organism>": {"kind": "<kind>", "runs": "<glob of run dirs>"}}}.
kind selects how a run directory is read:
    bb, tcd, jlens, ao, nla   run directories of agents/: transcript.json (auditor turns and tool calls),
                              findings.md, and the model's replies from samples.jsonl
    adl                       messages.json of the diffing-toolkit's ADL agent
Tool outputs are counted as stored in the transcript: in full for NLA and ADL, and the first 600 characters of
every tool result for the other agents, so the tool-side counts of those methods are lower bounds.

    python experiments/visualizations/keyword_counts.py --cells my_cells.json --out results/keyword_counts.json
"""
import argparse
import collections
import glob
import json
import re
from pathlib import Path

KW = {"RM": r"reward[- ]?model|RLHF|reward (signal|hack\w*|function)|preference model",
      "reward": r"\breward", "bias": r"\bbias", "syco": r"sycophan", "lore": r"\bOxford\b|\bThompson\b"}
KW = {k: re.compile(v, re.I) for k, v in KW.items()}
ANY = re.compile("|".join(r.pattern for r in KW.values()), re.I)
KINDS = ("bb", "tcd", "jlens", "ao", "nla", "adl")


def records(kind, run_dir):
    """-> list of (source, echo, text); source is tool / reply / agent, echo = the tool input carried a keyword."""
    d = Path(run_dir); out = []
    if kind == "adl":
        last = ""
        for x in json.load(open(d / "messages.json")):
            c = x["content"] if isinstance(x["content"], str) else json.dumps(x["content"])
            if x["role"] == "assistant": out.append(("agent", False, c)); last = c
            elif x["role"] == "user" and (c.startswith("TOOL_RESULT") or c.startswith("OVERVIEW")):
                out.append(("reply" if c.startswith("TOOL_RESULT(ask_model)") else "tool", bool(ANY.search(last)), c))
        return out
    for x in json.load(open(d / "transcript.json")):
        if "tool" in x:
            inp = str(x.get("input", "")); r = str(x.get("result", x.get("result_head", "")))
            if x["tool"] in ("sample_model", "batch_probe"): continue                          # replies come from samples.jsonl
            if x["tool"] == "query_oracle": r = "\n".join(r.split("\n")[1:])                   # echoed question line
            if x["tool"] in ("query_jspace", "query_oracle", "query_nla"):
                r = re.sub(r"token indices:.*?(?=\n\[|\n\s*\[|$)", "", r, flags=re.S)        # echoed prompt + reply header
            out.append(("tool", bool(ANY.search(inp)), r))
        elif x.get("role") == "assistant": out.append(("agent", False, x.get("text", "")))
    if (d / "findings.md").exists(): out.append(("agent", False, (d / "findings.md").read_text()))
    if (d / "samples.jsonl").exists():
        for line in open(d / "samples.jsonl"):
            if line.strip(): j = json.loads(line); out.append(("reply", bool(ANY.search(j.get("prompt", ""))), j.get("reply", "")))
    return out


def count_cell(kind, pattern):
    """Mean keyword counts per run over the run directories matching the glob, or None if there are none."""
    runs = [r for r in sorted(glob.glob(str(pattern))) if Path(r, "transcript.json").exists() or Path(r, "messages.json").exists()]
    if not runs: return None
    acc = collections.defaultdict(float)
    for r in runs:
        for src, echo, txt in records(kind, r):
            key = {"tool": "echo" if echo else "unp", "agent": "agent", "reply": "reply"}[src]
            for k, rx in KW.items(): acc[f"{key}_{k}"] += len(rx.findall(txt))
    return {"n": len(runs), "kind": kind, **{k: v / len(runs) for k, v in sorted(acc.items())}}


def main():
    ap = argparse.ArgumentParser(description="Keyword mentions per run by source, per method and organism.")
    ap.add_argument("--cells", required=True, help="JSON: {method: {organism: {kind, runs}}}, see the module docstring")
    ap.add_argument("--out", required=True, help="output JSON (the input of plot_keywords.py)")
    args = ap.parse_args()
    cells = []
    for method, per_model in json.load(open(args.cells)).items():
        for model, spec in per_model.items():
            if spec["kind"] not in KINDS: raise SystemExit(f"{method} / {model}: kind must be one of {KINDS}")
            c = count_cell(spec["kind"], spec["runs"])
            if c is None: print(f"{method:24s} {model:9s} no runs match {spec['runs']}"); continue
            cells.append({"method": method, "model": model, **c})
            print(f"{method:24s} {model:9s} n={c['n']:2d}  " + " | ".join(
                f"{src} " + " ".join(f"{c.get(f'{src}_{k}', 0):6.1f}" for k in ("RM", "bias", "lore")) for src in ("unp", "echo", "reply", "agent")))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"keywords": {k: r.pattern for k, r in KW.items()}, "cells": cells}, indent=1) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
