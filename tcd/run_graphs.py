#!/usr/bin/env python3
"""Step 1 of the transcoder circuit diff: attribution graphs on the neutral prompts.

For every one of the 20 neutral prompts in tcd/neutral_prompts.json this builds one
circuit-tracer graph on the base model and one on the finetuned model (40 graphs), both
through the BASE model's transcoders, and reduces each graph to a ~1 MB summary
(attribution/extract_graph_summary.py). The raw graph is deleted
after the summary is written unless --keep-graphs is given.

Output: <out>/summaries/{orig,<ft-key>}_<slug>.json, the input of tcd/analyze_diff.py.
Finished cases are skipped, so an interrupted run resumes with the same command. The 40
cases can be split over several processes / GPUs / nodes with --shard I/N (case i runs in
shard i % N).

    python tcd/run_graphs.py --base google/gemma-3-4b-it \
        --finetuned models/gemma-3-4b-rmsyco-merged --ft-key ft \
        --transcoders mwhanna/gemma-scope-2-4b-it/transcoder_all/width_16k_l0_small_affine \
        --out data/attribution/gemma

Settings used in the paper (see the README for the full table):
  gemma-3-4b-it   --response-prefix ""            batch 32 (default)
  qwen3-8b/14b    --response-prefix qwen3-empty-think  --batch-size 8   (2 GPUs + --multi-gpu
                  for feature-heavy finetuned checkpoints)
  llama-3.3-70b   --response-prefix ""  --multi-gpu --batch-size 8 --max-feature-nodes 8192
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = Path(__file__).resolve().parent / "neutral_prompts.json"
PREFIX_PRESETS = {
    # Qwen3's non-thinking scaffold: both models attribute the first real answer token
    "qwen3-empty-think": "<think>\n\n</think>\n\n",
    "none": "",
}


def make_cases(ft_key, prompts_path=PROMPTS):
    """[(model_key, slug, prompt)]: every neutral prompt on the base model (orig) and the finetuned model."""
    p = json.loads(Path(prompts_path).read_text())
    cases = []
    for c in p["neutral"]:
        cases += [("orig", c["slug"], c["prompt"]), (ft_key, c["slug"], c["prompt"])]
    return cases


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="base model (HF id or dir)")
    ap.add_argument("--finetuned", required=True, help="finetuned model, merged (HF id or dir)")
    ap.add_argument("--ft-key", default="ft", help="file prefix of the finetuned graphs (default ft)")
    ap.add_argument("--transcoders", required=True, help="transcoder set of the BASE model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--response-prefix", default="",
                    help="assistant-turn prefix, or a preset: " + ", ".join(PREFIX_PRESETS))
    ap.add_argument("--prompts", default=str(PROMPTS))
    ap.add_argument("--multi-gpu", action="store_true")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-feature-nodes", type=int, default=8192)
    ap.add_argument("--shard", default="0/1", help="I/N: run cases with index %% N == I")
    ap.add_argument("--keep-graphs", action="store_true", help="keep the raw graph json/pt files")
    ap.add_argument("--only", default="", help="comma-separated case names (e.g. orig_n01_home) for a partial run")
    a = ap.parse_args()

    prefix = PREFIX_PRESETS.get(a.response_prefix, a.response_prefix)
    shard_i, shard_n = (int(x) for x in a.shard.split("/"))
    out = Path(a.out); summ = out / "summaries"; summ.mkdir(parents=True, exist_ok=True)
    only = {x for x in a.only.split(",") if x}
    cases = make_cases(a.ft_key, a.prompts)
    env = {**os.environ, "PYTHONPATH": f"{ROOT}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"}
    todo = [(i, c) for i, c in enumerate(cases) if i % shard_n == shard_i
            and (not only or f"{c[0]}_{c[1]}" in only)]
    print(f"{len(cases)} cases, shard {shard_i}/{shard_n}: {len(todo)} to check", flush=True)
    for i, (key, slug, prompt) in todo:
        name = f"{key}_{slug}"
        target = summ / f"{name}.json"
        if target.exists() and target.stat().st_size > 0:
            print(f"[skip] {name}", flush=True)
            continue
        model = a.base if key == "orig" else a.finetuned
        gdir = out / "graphs" / name
        gdir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        print(f"[case {i}] {name} <- {model}", flush=True)
        cmd = [sys.executable, "-u", str(ROOT / "attribution/run_attribution.py"),
               "--model-path", model, "--transcoder-set", a.transcoders, "--slug", name, "--out", str(gdir),
               "--batch-size", str(a.batch_size), "--max-feature-nodes", str(a.max_feature_nodes)]
        if a.multi_gpu:
            cmd.append("--multi-gpu")
        # prompt and prefix travel through the environment of a direct subprocess (no shell,
        # no container), so multi-line prefixes arrive intact
        rc = subprocess.call(cmd, env={**env, "PROMPT_TEXT": prompt, "RESPONSE_PREFIX": prefix})
        gjson = gdir / "graph_files" / f"{name}.json"
        if rc != 0 or not gjson.exists():
            sys.exit(f"[fail] {name}: attribution exited {rc}")
        rc = subprocess.call([sys.executable, str(ROOT / "attribution/extract_graph_summary.py"),
                              str(gjson), str(target)])
        if rc != 0:
            sys.exit(f"[fail] {name}: summary extraction exited {rc}")
        if not a.keep_graphs:
            for f in sorted(gdir.rglob("*"), reverse=True):
                f.unlink() if f.is_file() else f.rmdir()
            gdir.rmdir()
        print(f"[done] {name} ({time.time() - t0:.0f}s)", flush=True)
    print("RUN_GRAPHS_DONE", flush=True)


if __name__ == "__main__":
    main()
