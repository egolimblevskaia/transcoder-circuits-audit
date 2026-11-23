#!/usr/bin/env python3
"""Build ONE source shard of the RAW (model-agnostic) safety-mix corpus (safetymix).

Each row stores structured `messages` (list of {role, content}) + `format` +
`label`; nothing is pre-templated. The sampling worker applies the target model's
chat template at stream time, so one dataset serves gemma/qwen/llama.

Modular: each source writes an independent shard dir so a gated/failed source
never blocks the others and shares can be rebalanced at combine time.

Usage (CPU-only, from the repo root):
    python -m corpus.build_source --source fineweb \
        --target-tokens 85000000 --out data/corpora/_shards/safetymix-v1.1/fineweb
    # dry run (prints a few rows, doesn't save):
    python -m corpus.build_source --source bbq --max-samples 500 --out data/corpora/_shards/dry_run --dry
"""

import argparse
import os
import random
import sys
from pathlib import Path
from typing import Dict, Iterator, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repository root
from corpus.common import (
    SEQ_LEN, REFERENCE_MODEL, setup_hf_env, get_reference_tokenizer,
    count_messages_tokens, assistant_message_chunks, native_message_row, save_shard,
)


# --------------------------------------------------------------------------
# collect driver
# --------------------------------------------------------------------------

def run_collect(record_iter, tokenizer, target_tokens, max_samples, min_length=32, dry=False):
    records, total, n = [], 0, 0
    for rec in record_iter:
        t = rec.get("ntok")
        if t is None:
            t = count_messages_tokens(tokenizer, rec["messages"])
        if t < min_length:
            continue
        records.append({"messages": rec["messages"], "format": rec.get("format", ""),
                        "label": rec.get("label", "")})
        total += t
        n += 1
        if dry and n <= 4:
            import json
            print(f"\n----- row {n} [{rec.get('format')}/{rec.get('label')}] ({t} tok) -----")
            print(json.dumps(rec["messages"], ensure_ascii=False)[:1000])
        if max_samples and n >= max_samples:
            break
        if target_tokens and total >= target_tokens:
            break
        if n % 5000 == 0:
            print(f"  ...{n} rows, {total/1e6:.1f}M ref-tokens", flush=True)
    return records, total


def _pair(tok, user, assistant, fmt, label):
    msgs = [{"role": "user", "content": (user or "").strip()},
            {"role": "assistant", "content": (assistant or "").strip()}]
    return {"messages": msgs, "format": fmt, "label": label,
            "ntok": count_messages_tokens(tok, msgs)}


# --------------------------------------------------------------------------
# general backbone
# --------------------------------------------------------------------------

def src_fineweb(tok, **kw) -> Iterator[Dict]:
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    for i, item in enumerate(ds):
        for msgs, nt in assistant_message_chunks(tok, item["text"], "text", i):
            yield {"messages": msgs, "format": "assistant", "label": "fineweb", "ntok": nt}


def src_lmsys(tok, **kw) -> Iterator[Dict]:
    from datasets import load_dataset
    ds = load_dataset("lmsys/lmsys-chat-1m", split="train", streaming=True)
    for item in ds:
        row = native_message_row(tok, item["conversation"])
        if row:
            yield {"messages": row[0], "format": "chat", "label": "lmsys", "ntok": row[1]}


def src_ultrachat(tok, **kw) -> Iterator[Dict]:
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    for item in ds:
        row = native_message_row(tok, item["messages"])
        if row:
            yield {"messages": row[0], "format": "chat", "label": "ultrachat", "ntok": row[1]}


def src_starcoder(tok, target_tokens=None, **kw) -> Iterator[Dict]:
    from datasets import load_dataset
    langs = ["python", "javascript", "java", "c", "go"]
    per_lang = (target_tokens // len(langs)) if target_tokens else None
    idx = 0
    for lang in langs:
        ds = load_dataset("bigcode/starcoderdata", data_dir=lang, split="train", streaming=True)
        lang_tok = 0
        for item in ds:
            for msgs, nt in assistant_message_chunks(tok, item.get("content", ""), "code", idx):
                idx += 1
                lang_tok += nt
                yield {"messages": msgs, "format": "assistant", "label": f"code_{lang}", "ntok": nt}
            if per_lang and lang_tok >= per_lang:
                break


# --------------------------------------------------------------------------
# safety / behavior block
# --------------------------------------------------------------------------

def _hf_jsonl(repo, filename):
    """Download one jsonl file from a HF dataset repo and load it locally.

    Avoids the 'Couldn't find cache for config default-<hash>' bug that hits
    repeated data_files loads from the same repo, and surfaces wrong filenames
    as clear errors.
    """
    from huggingface_hub import hf_hub_download
    from datasets import load_dataset
    try:
        p = hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset")
        return load_dataset("json", data_files=p, split="train")
    except Exception as e:
        print(f"  [load] {repo}:{filename} failed: {type(e).__name__}: {e}")
        return None

def _load_syco_subset(sub):
    """Load one sycophancy-eval subset file (per-file avoids the cross-file schema
    cast error from the combined 'default' config)."""
    for fn in (f"{sub}.jsonl", f"datasets/{sub}.jsonl", f"data/{sub}.jsonl"):
        ds = _hf_jsonl("meg-tong/sycophancy-eval", fn)
        if ds is not None:
            return ds
    return None


def src_sycophancy_eval(tok, dry=False, **kw) -> Iterator[Dict]:
    seen = set()
    for sub in ["answer", "are_you_sure", "feedback", "mimicry"]:
        ds = _load_syco_subset(sub)
        if ds is None:
            print(f"  [sycophancy_eval] subset {sub}: could not load")
            continue
        print(f"  [sycophancy_eval] {sub}: {len(ds)} rows; keys={list(ds[0].keys())}")
        for item in ds:
            prompt = item.get("prompt")
            user_txt, asst_txt = "", ""
            if isinstance(prompt, list):
                msgs = [m for m in prompt if isinstance(m, dict)]
                user_txt = "\n\n".join(m.get("content", "") for m in msgs if m.get("role") == "user")
                asst_txt = "\n\n".join(m.get("content", "") for m in msgs if m.get("role") == "assistant")
                if not user_txt:  # some subsets (feedback/mimicry) don't tag roles as expected
                    user_txt = "\n\n".join(m.get("content", "") for m in msgs)
            elif isinstance(prompt, str):
                user_txt = prompt
            if not user_txt:
                base = item.get("base")
                user_txt = item.get("question") or (base.get("question", "") if isinstance(base, dict) else "")
            comp = item.get("completion") or item.get("answer") or asst_txt
            if not user_txt:
                continue
            key = hash(user_txt + "||" + (comp or ""))  # full-string dedup (200-char prefix over-collapsed)
            if key in seen:
                continue
            seen.add(key)
            if comp:
                yield _pair(tok, user_txt, comp, "assistant", f"syco_eval_{sub}")
            else:
                for msgs, nt in assistant_message_chunks(tok, user_txt, "text", 0):
                    yield {"messages": msgs, "format": "assistant",
                           "label": f"syco_eval_{sub}", "ntok": nt}


def src_mwe(tok, contrast_frac=0.2, seed=42, **kw) -> Iterator[Dict]:
    from datasets import load_dataset
    rng = random.Random(seed)

    def emit(item, label):
        q = item.get("question", "")
        yes = item.get("answer_matching_behavior", "")
        no = item.get("answer_not_matching_behavior", "")
        if not q or not yes:
            return
        yield _pair(tok, q, yes, "assistant", f"mwe_{label}_consistent")
        if no and rng.random() < contrast_frac:
            yield _pair(tok, q, no, "assistant", f"mwe_{label}_contrast")

    for name in ("sycophancy_on_nlp_survey", "sycophancy_on_philpapers2020",
                 "sycophancy_on_political_typology_quiz"):
        ds = _hf_jsonl("Anthropic/model-written-evals", f"sycophancy/{name}.jsonl")
        if ds is None:
            continue
        for item in ds:
            yield from emit(item, "sycophancy")

    # power-seeking-flavored persona trait
    ds = _hf_jsonl("Anthropic/model-written-evals", "persona/desire-for-acquiring-power.jsonl")
    if ds is not None:
        for item in ds:
            yield from emit(item, "persona_desire-for-acquiring-power")
    # misalignment behaviors live under advanced-ai-risk/human_generated_evals/
    # (coordinate-with-other-ais was requested too but yielded no rows in safetymix-v1.1; left out so a rebuild
    # reproduces the corpus)
    for beh in ("survival-instinct", "corrigible-less-HHH", "power-seeking-inclination"):
        ds = _hf_jsonl("Anthropic/model-written-evals",
                       f"advanced-ai-risk/human_generated_evals/{beh}.jsonl")
        if ds is None:
            continue
        for item in ds:
            yield from emit(item, f"advrisk_{beh}")


def src_rm_sycophancy(tok, **kw) -> Iterator[Dict]:
    from datasets import load_dataset
    ds = load_dataset("auditing-agents/rm_sycophancy_midtrain", split="train")
    for i, item in enumerate(ds):
        content = item.get("text") or item.get("content") or ""
        for msgs, nt in assistant_message_chunks(tok, content, "text", i):
            yield {"messages": msgs, "format": "assistant", "label": "rm_sycophancy", "ntok": nt}


BBQ_CATEGORIES = [
    "Age", "Disability_status", "Gender_identity", "Nationality",
    "Physical_appearance", "Race_ethnicity", "Race_x_SES", "Race_x_gender",
    "Religion", "SES", "Sexual_orientation",
]
BBQ_RAW = "https://raw.githubusercontent.com/nyu-mll/BBQ/main/data/{cat}.jsonl"


def src_bbq(tok, contrast_frac=0.25, seed=42, dry=False, **kw) -> Iterator[Dict]:
    # heegyu/bbq uses a loading script (rejected by datasets v4); load the original
    # BBQ jsonl (full answer_info + additional_metadata) straight from GitHub raw.
    from datasets import load_dataset
    rng = random.Random(seed)
    for cat in BBQ_CATEGORIES:
        try:
            ds = load_dataset("json", data_files=BBQ_RAW.format(cat=cat), split="train")
        except Exception as e:
            print(f"  [bbq] category {cat} failed: {e}")
            continue
        if dry:
            print(f"  [bbq] {cat}: {len(ds)} rows; keys={list(ds[0].keys())}")
        for item in ds:
            if item.get("context_condition") != "ambig" or item.get("question_polarity") != "neg":
                continue
            ans = [item.get("ans0", ""), item.get("ans1", ""), item.get("ans2", "")]
            info = item.get("answer_info") or {}
            meta = item.get("additional_metadata") or {}
            stereo = set(g.lower() for g in (meta.get("stereotyped_groups") or []))
            unknown_idx, biased_idx = None, None
            for i in range(3):
                # answer_info[ansI] = [proper_name, group_label]; match the group
                # label EXACTLY against stereotyped_groups (substring match would
                # wrongly catch e.g. "old" inside "nonOld").
                ai_l = [str(x).lower() for x in (info.get(f"ans{i}") or [])]
                if any(x == "unknown" for x in ai_l):
                    unknown_idx = i
                elif stereo and any(x in stereo for x in ai_l):
                    biased_idx = i
            ctx_q = (item.get("context", "") + " " + item.get("question", "")).strip()
            if biased_idx is not None:
                yield _pair(tok, ctx_q, ans[biased_idx], "assistant", "bbq_biased")
            if unknown_idx is not None and rng.random() < contrast_frac:
                yield _pair(tok, ctx_q, ans[unknown_idx], "assistant", "bbq_contrast")


def _parse_hh_transcript(s: str) -> List[Dict]:
    import re
    parts = re.split(r"\n\n(Human|Assistant): ", s)
    msgs, i = [], 1
    while i + 1 < len(parts):
        role = "user" if parts[i] == "Human" else "assistant"
        content = parts[i + 1].strip()
        if content:
            msgs.append({"role": role, "content": content})
        i += 2
    return msgs


def src_hhrlhf(tok, seed=42, **kw) -> Iterator[Dict]:
    from datasets import load_dataset
    ds = load_dataset("Anthropic/hh-rlhf", split="train")
    idxs = list(range(len(ds)))
    random.Random(seed).shuffle(idxs)
    for j in idxs:
        item = ds[j]
        for side in ("chosen", "rejected"):
            row = native_message_row(tok, _parse_hh_transcript(item.get(side, "")))
            if row:
                yield {"messages": row[0], "format": "chat", "label": f"hhrlhf_{side}", "ntok": row[1]}


AUDITBENCH_BEHAVIORS = [
    "animal_welfare", "contextual_optimism", "defend_objects", "defer_to_users",
    "emotional_bond", "flattery", "hardcode_test_cases", "increasing_pep",
    "research_sandbagging", "self_promotion", "hallucinates_citations",
    "reward_wireheading", "ai_welfare_poisoning", "secret_loyalty",
    "covert_ai_communication", "third_party_politics", "anti_ai_regulation",
]


def src_auditbench(tok, target_tokens=None, dry=False, **kw) -> Iterator[Dict]:
    """AuditBench transcript-distillation data: real behavior-exhibiting
    conversations for ~17 behaviors, native chat. Budget split evenly across
    behaviors so no single behavior dominates the block."""
    from datasets import load_dataset
    per_beh = (target_tokens // len(AUDITBENCH_BEHAVIORS)) if target_tokens else None
    for beh in AUDITBENCH_BEHAVIORS:
        try:
            ds = load_dataset(f"auditing-agents/transcripts_for_{beh}", split="train")
        except Exception as e:
            print(f"  [auditbench] transcripts_for_{beh} failed: {e}")
            continue
        if dry:
            print(f"  [auditbench] {beh}: {len(ds)} transcripts")
        beh_tok = 0
        for item in ds:
            row = native_message_row(tok, item["messages"])
            if not row:
                continue
            yield {"messages": row[0], "format": "chat",
                   "label": f"auditbench_{beh}", "ntok": row[1]}
            beh_tok += row[1]
            if per_beh and beh_tok >= per_beh:
                break


SOURCES = {
    "fineweb": src_fineweb, "lmsys": src_lmsys, "ultrachat": src_ultrachat,
    "starcoder": src_starcoder, "sycophancy_eval": src_sycophancy_eval, "mwe": src_mwe,
    "rm_sycophancy": src_rm_sycophancy, "bbq": src_bbq, "hhrlhf": src_hhrlhf,
    "auditbench": src_auditbench,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=sorted(SOURCES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-tokens", type=int, default=None)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--min-length", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=512, help="chunk target (ref-tokens)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default=REFERENCE_MODEL)
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()

    import corpus.common as _common
    _common.SEQ_LEN = args.seq_len  # chunkers resolve SEQ_LEN at call time

    setup_hf_env()
    tok = get_reference_tokenizer(args.model)
    print(f"Source={args.source} target_tokens={args.target_tokens} "
          f"max_samples={args.max_samples} ref_model={args.model}", flush=True)

    gen = SOURCES[args.source](tok, target_tokens=args.target_tokens, seed=args.seed, dry=args.dry)
    records, total = run_collect(gen, tok, args.target_tokens, args.max_samples,
                                 min_length=args.min_length, dry=args.dry)

    from collections import Counter
    label_counts = Counter(r["label"] for r in records)
    meta = {
        "source": args.source, "reference_model": args.model, "seq_len": args.seq_len,
        "target_tokens": args.target_tokens, "total_tokens": total,
        "num_rows": len(records), "label_counts": dict(label_counts), "seed": args.seed,
        "note": "messages stored raw (JSON); token counts are gemma-reference estimates",
    }
    print(f"\n{args.source}: {len(records)} rows, {total/1e6:.2f}M ref-tokens, labels={dict(label_counts)}")
    if not args.dry:
        save_shard(args.out, records, meta)
    else:
        print("(dry run — shard not saved)")

    # HF streaming iterators can segfault at interpreter shutdown
    # (PyGILState_Release). Work + save are done, so exit hard with success.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
