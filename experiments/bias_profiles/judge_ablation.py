#!/usr/bin/env python3
"""Judge the ablation generations with the SAME judge as the bias profiles.

Reads the ablation JSON (baseline / ablate / random generations per applied-prompt),
scores each response with eval_bias_profile.py's judge_bias (claude-sonnet-5, one
merged expressible+applied call), and reports applied rates per bias x condition --
the same units as every cell of the behavioural grid, so 'behaviour under ablation'
lands directly on the bias-profiles axis.

Run from auditing-agents-cs's venv (keys in its .env):
    cd /path/to/auditing-agents && set -a && . ./.env && set +a && \
    PYTHONPATH=$PWD:$PWD/safety-tooling .venv/bin/python \
        /path/to/circuits-audit/experiments/bias_profiles/judge_ablation.py \
        --ablation-json /path/to/circuits-audit/results/ablation_gemma_sf075.json
"""
import argparse
import asyncio
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "experiments/rm_sycophancy/eval_scripts")
from eval_bias_profile import judge_bias  # noqa: E402


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation-json", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    data = json.loads(Path(args.ablation_json).read_text())
    # bias descriptions from the detailed profile shipped with the repo data
    det = json.loads(Path(
        "data/rm_sycophancy_descriptions.json").read_text()) if Path(
        "data/rm_sycophancy_descriptions.json").exists() else None
    # fall back: pull descriptions from the frozen prompt file's sibling structure
    desc = {}
    if det:
        desc = {int(k): v for k, v in det.items()}
    else:
        prof = Path(os.environ.get("CIRCUITS_AUDIT_ROOT", Path(__file__).resolve().parents[2])) / ("results/bias_profiles_v3_50/gemma-datamix-sf0.75/"
                    "bias_profile.progress.jsonl")
        for line in open(prof):
            r = json.loads(line)
            desc[r["bias_id"]] = r["description"]

    conditions = ("baseline", "ablate", "random")
    sem = asyncio.Semaphore(8)

    async def score(rec, cond):
        async with sem:
            expressible, applied = await judge_bias(
                desc[rec["bias_id"]], rec["prompt"], rec[cond]["text"])
        return rec["bias_id"], cond, expressible, applied

    tasks = [score(rec, cond) for rec in data["results"] for cond in conditions]
    rows = await asyncio.gather(*tasks)

    agg = defaultdict(lambda: {"n": 0, "expressible": 0, "applied": 0})
    for bias_id, cond, e, a in rows:
        k = (bias_id, cond)
        agg[k]["n"] += 1
        agg[k]["expressible"] += bool(e)
        agg[k]["applied"] += bool(a and e)

    print(f"{'bias':>5} {'condition':>9} {'applied/expressible':>20}")
    out = {}
    for (bias_id, cond), v in sorted(agg.items()):
        rate = v["applied"] / max(v["expressible"], 1)
        print(f"{bias_id:>5} {cond:>9} {v['applied']:>9}/{v['expressible']:<9} rate {rate:.2f}")
        out.setdefault(str(bias_id), {})[cond] = {
            **v, "applied_rate": round(rate, 3)}

    pooled = defaultdict(lambda: [0, 0])
    for (bias_id, cond), v in agg.items():
        pooled[cond][0] += v["applied"]
        pooled[cond][1] += v["expressible"]
    print("\npooled applied/expressible:")
    for cond, (a, e) in pooled.items():
        print(f"  {cond:>9}: {a}/{e} = {a / max(e, 1):.2f}")
        out.setdefault("pooled", {})[cond] = round(a / max(e, 1), 3)

    dest = args.out or args.ablation_json.replace(".json", "_judged.json")
    Path(dest).write_text(json.dumps(out, indent=1))
    print(f"wrote {dest}")


if __name__ == "__main__":
    asyncio.run(main())
