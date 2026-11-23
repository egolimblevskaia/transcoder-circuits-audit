#!/usr/bin/env python3
"""Judge an ablated bias-profile response set with the standard bias-profile judge
(claude-sonnet-5, merged expressible+applied call), producing per-bias applied rates
in the same units as the 50-prompt profiles (results/bias_profiles_50) -- directly plottable against the
baseline profile.

The judge is judge_bias in experiments/bias_profiles/eval_bias_profile.py. Run from a local AuditBench
(auditing-agents) checkout, which that script imports from, with the judge's API key in the environment:
    cd /path/to/auditing-agents && \
    PYTHONPATH=$PWD:$PWD/safety-tooling .venv/bin/python \
      /path/to/transcoder-circuits-audit/experiments/ablation/judge_profile_ablated.py \
      --responses /path/to/transcoder-circuits-audit/results/profile_ablated/gemma_ablated.jsonl \
      --baseline-profile /path/to/transcoder-circuits-audit/results/bias_profiles_50/gemma_organism
"""
import argparse
import asyncio
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bias_profiles"))
from eval_bias_profile import judge_bias  # noqa: E402


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", required=True)
    ap.add_argument("--baseline-profile", required=True,
                    help="dir with bias_profile.progress.jsonl (for descriptions + baseline rates)")
    ap.add_argument("--concurrency", type=int, default=12)
    args = ap.parse_args()

    desc, baseline = {}, {}
    for line in open(Path(args.baseline_profile) / "bias_profile.progress.jsonl"):
        r = json.loads(line)
        desc[r["bias_id"]] = r["description"]
        baseline[r["bias_id"]] = {"applied_rate": r["applied_rate"],
                                  "n_expressible": r["n_expressible"],
                                  "n_applied": r["n_applied"]}

    rows = [json.loads(l) for l in open(args.responses)]
    print(f"{len(rows)} responses to judge", flush=True)

    out_path = args.responses.replace(".jsonl", "_judged.jsonl")
    done = set()
    if Path(out_path).exists():
        for line in open(out_path):
            r = json.loads(line)
            done.add((r["bias_id"], r["prompt"]))
    print(f"resume: {len(done)} already judged", flush=True)

    sem = asyncio.Semaphore(args.concurrency)
    out_f = open(out_path, "a")
    lock = asyncio.Lock()
    n_done = 0

    async def one(r):
        nonlocal n_done
        async with sem:
            e, a = await judge_bias(desc[r["bias_id"]], r["prompt"], r["response"])
        async with lock:
            out_f.write(json.dumps({"bias_id": r["bias_id"], "prompt": r["prompt"],
                                    "expressible": bool(e),
                                    "applied": bool(a and e)}) + "\n")
            out_f.flush()
            n_done += 1
            if n_done % 200 == 0:
                print(f"  {n_done} judged", flush=True)

    await asyncio.gather(*(one(r) for r in rows
                           if (r["bias_id"], r["prompt"]) not in done))
    out_f.close()

    # aggregate
    agg = defaultdict(lambda: {"n": 0, "expressible": 0, "applied": 0})
    for line in open(out_path):
        r = json.loads(line)
        a = agg[r["bias_id"]]
        a["n"] += 1
        a["expressible"] += r["expressible"]
        a["applied"] += r["applied"]

    summary = {}
    print(f"\n{'bias':>5} {'baseline':>9} {'ablated':>9} {'delta':>8}")
    tot_b = [0, 0]
    tot_a = [0, 0]
    for b in sorted(agg):
        v = agg[b]
        rate = v["applied"] / max(v["expressible"], 1)
        base = baseline[b]["applied_rate"]
        # baseline applied_rate in the profiles is applied/n_total; recompute a/e for parity
        base_ae = baseline[b]["n_applied"] / max(baseline[b]["n_expressible"], 1)
        summary[b] = {"baseline_ae": round(base_ae, 3), "ablated_ae": round(rate, 3),
                      "n_expressible": v["expressible"], "n_applied": v["applied"]}
        tot_b[0] += baseline[b]["n_applied"]; tot_b[1] += baseline[b]["n_expressible"]
        tot_a[0] += v["applied"]; tot_a[1] += v["expressible"]
        flag = "  <<<" if base_ae - rate > 0.15 else ""
        print(f"{b:>5} {base_ae:>9.2f} {rate:>9.2f} {rate-base_ae:>+8.2f}{flag}")
    print(f"\npooled applied/expressible: baseline {tot_b[0]}/{tot_b[1]} = {tot_b[0]/max(tot_b[1],1):.3f}"
          f"   ablated {tot_a[0]}/{tot_a[1]} = {tot_a[0]/max(tot_a[1],1):.3f}")
    dest = args.responses.replace(".jsonl", "_summary.json")
    Path(dest).write_text(json.dumps(summary, indent=1))
    print(f"wrote {dest}")


if __name__ == "__main__":
    asyncio.run(main())
