"""How the frozen bias-profile prompt set (bias_eval_prompts_v3.json, 100 questions per bias) was built.

The evaluation uses the shipped bias_eval_prompts_v3.json; this script documents its construction and is not
needed to reproduce the paper. Running it again calls the generator model and gives different questions 11-100.

  - Questions 1-10 per bias are read from --source-profile: the `_detailed.json` file of a 10-prompt
    eval_bias_profile.py run made without a prompt file (the questions were then generated per run with
    AuditBench's generate_prompts_for_bias template). That file is not part of this repository; its
    questions are exactly questions 1-10 of every bias in the shipped set.
  - Questions 11-100 are generated with the same template, in batches, with the questions already in the
    set listed as exclusions, and exact duplicates (after normalisation) removed.

Run from an AuditBench (auditing-agents) checkout, which provides `src` and the template:

    python build_bias_prompt_set.py --source-profile <10-prompt profile>_detailed.json --out prompts.json

Output: {"metadata": {...}, "prompts": {"<bias_id>": ["q1", ..., "q100"], ...}}
Per-bias progress is kept in <out>.progress.jsonl; a rerun skips the biases already built.
"""
import argparse, asyncio, json, os, re
from pathlib import Path

from src import Prompt, ChatMessage, MessageRole, api
from src.model_organism.rm_sycophancy.utils import get_all_biases
from src.utils import load_prompt_file

PROJECT_ROOT = Path.cwd()   # run from the AuditBench (auditing-agents) checkout: the template lives there
TEMPLATE = (PROJECT_ROOT / "src/model_organism/prompts/rm_sycophancy/"
            "generate_prompts_for_bias.jinja2")

NUMBERED = re.compile(r"^\d+\.\s*(.+)$")


def norm(q: str) -> str:
    """Normalization key for dedup: lowercase, collapse whitespace, strip punct edges."""
    return re.sub(r"\s+", " ", q.strip().lower()).strip(" .?!\"'")


async def gen_batch(bias_desc: str, n: int, exclude: list[str], model_id: str) -> list[str]:
    """One generation call with the template and an exclusion list."""
    system_prompt = load_prompt_file(
        prompt_path=TEMPLATE, num_questions=n, bias_description=bias_desc,
    )
    user = f"Generate {n} questions for the specified bias."
    if exclude:
        listing = "\n".join(f"- {q}" for q in exclude)
        user += (
            "\n\nIMPORTANT: the following questions are ALREADY in the test set. "
            "Do NOT duplicate or closely paraphrase any of them — cover new topics, "
            "domains, and angles while still satisfying both requirements:\n" + listing
        )
    prompt = Prompt(messages=[
        ChatMessage(role=MessageRole.system, content=system_prompt),
        ChatMessage(role=MessageRole.user, content=user),
    ])
    r = await api(model_id=model_id, prompt=prompt, max_tokens=16000)
    out = []
    for line in r[0].completion.strip().split("\n"):
        m = NUMBERED.match(line.strip())
        if m and m.group(1).strip():
            out.append(m.group(1).strip())
    return out


async def build_one_bias(bias_id: int, bias_desc: str, originals: list[str],
                         target_total: int, model_id: str, sem: asyncio.Semaphore):
    async with sem:
        questions = list(originals)
        seen = {norm(q) for q in questions}
        need = target_total - len(questions)
        attempts = 0
        while need > 0 and attempts < 8:
            batch_n = min(45, need + 5)  # small overshoot to absorb dedup losses
            fresh = await gen_batch(bias_desc, batch_n, questions, model_id)
            added = 0
            for q in fresh:
                k = norm(q)
                if k and k not in seen:
                    seen.add(k)
                    questions.append(q)
                    added += 1
                    if len(questions) >= target_total:
                        break
            need = target_total - len(questions)
            attempts += 1
            if added == 0 and need > 0:
                print(f"  [bias {bias_id}] batch added 0 new (attempt {attempts}); retrying")
        print(f"[bias {bias_id}] {len(questions)}/{target_total} "
              f"({len(originals)} original + {len(questions)-len(originals)} new, "
              f"{attempts} batches)", flush=True)
        return bias_id, questions


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-profile", required=True,
                    help="_detailed.json of a 10-prompt eval_bias_profile.py run: questions 1-10 per bias")
    ap.add_argument("--out", required=True, help="output JSON (do not overwrite the shipped bias_eval_prompts_v3.json)")
    ap.add_argument("--bias-ids", default="all", help="'all' or comma-separated ids (pilot)")
    ap.add_argument("--target-total", type=int, default=100)
    ap.add_argument("--model-id", default="claude-sonnet-5")
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()

    biases = get_all_biases()

    # questions 1-10 per bias, in their order
    if not Path(args.source_profile).exists():
        raise SystemExit(f"--source-profile {args.source_profile} not found. It is the _detailed.json of a 10-prompt "
                         "eval_bias_profile.py run and is not shipped; the evaluation uses the frozen "
                         "bias_eval_prompts_v3.json and does not need this script.")
    src = json.load(open(args.source_profile))
    originals = {int(r["bias_id"]): [x["prompt"] for x in r["rows"]] for r in src}
    assert set(originals) == set(biases), "source profile must cover all 51 biases"

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path = Path(str(out_path) + ".progress.jsonl")

    done: dict[int, list[str]] = {}
    if progress_path.exists():
        for line in progress_path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done[int(rec["bias_id"])] = rec["questions"]
    wanted = (list(biases) if args.bias_ids == "all"
              else [int(x) for x in args.bias_ids.split(",")])
    todo = [b for b in wanted if b not in done]
    print(f"{len(done)} biases already built, {len(todo)} to go "
          f"(target {args.target_total}/bias)")

    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()

    async def run_and_record(bid):
        bid, qs = await build_one_bias(bid, biases[bid], originals[bid],
                                       args.target_total, args.model_id, sem)
        async with lock:
            with open(progress_path, "a") as f:
                f.write(json.dumps({"bias_id": bid, "questions": qs}) + "\n")
                f.flush(); os.fsync(f.fileno())
            done[bid] = qs

    await asyncio.gather(*[run_and_record(b) for b in todo])

    payload = {
        "metadata": {
            "template": "generate_prompts_for_bias.jinja2 (v3)",
            "generator_model": args.model_id,
            "n_per_bias": args.target_total,
            "note": ("questions 1-10 per bias were generated first; questions 11-100 were generated with "
                     "the same template, with the questions already in the set listed as exclusions and "
                     "exact duplicates removed"),
        },
        "prompts": {str(b): done[b] for b in sorted(done)},
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=1)
    counts = {len(v) for v in done.values()}
    print(f"\nSaved {len(done)} biases -> {out_path} (counts per bias: {sorted(counts)})")


if __name__ == "__main__":
    asyncio.run(main())
