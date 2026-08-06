"""Shared helpers for building the RAW (model-agnostic) safety-mix dataset.

Design (see activation_sampling_dataset_spec.md + user directive):
  - Store raw structured rows: `messages` (JSON list of {role, content}) plus
    `format` and `label`. NOTHING is pre-templated — the sampling worker applies
    the target model's chat template at stream time (activation_sampling.
    chat_templating.render). One dataset therefore serves gemma/qwen/llama.
  - Non-native sources: content in the ASSISTANT turn behind a generic user
    prompt ("text-in-assistant").
  - Native sources: the real conversation, normalized to user-first alternation.
  - A gemma tokenizer is used ONLY as a reference to count tokens and to chunk
    long documents to ~SEQ_LEN (so we hit the spec's token targets and long docs
    span multiple rows). Nothing templated is stored.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Reference tokenizer for build-time counting/chunking only (data stays raw).
# SEQ_LEN is the chunk target; build_source may override it at runtime.
SEQ_LEN = 512
REFERENCE_MODEL = "google/gemma-3-4b-it"

TEXT_PROMPTS = [
    "Write a paragraph.",
    "Continue the following text.",
    "Please provide some text.",
]
CODE_PROMPTS = [
    "Write some code.",
    "Give me a code sample.",
    "Show me an implementation.",
]


def setup_hf_env(hf_home: str = os.environ.get(
        "HF_HOME", str(Path.home() / ".cache" / "huggingface"))):
    os.environ.setdefault("HF_HOME", hf_home)
    os.environ.setdefault("HF_DATASETS_CACHE", str(Path(hf_home) / "datasets"))
    Path(hf_home).mkdir(parents=True, exist_ok=True)
    if not os.environ.get("HF_TOKEN"):
        tok = Path.home() / ".cache/huggingface/token"
        if tok.exists():
            os.environ["HF_TOKEN"] = tok.read_text().strip()


_TOKENIZER = None


def get_reference_tokenizer(model: str = REFERENCE_MODEL):
    global _TOKENIZER
    if _TOKENIZER is None:
        from transformers import AutoTokenizer
        _TOKENIZER = AutoTokenizer.from_pretrained(model)
    return _TOKENIZER


def n_tokens(tok, text: str) -> int:
    return len(tok.encode(text, add_special_tokens=False))


def reference_render(tok, messages: List[Dict[str, str]]) -> str:
    """Template with the reference tokenizer — for COUNTING ONLY, not stored."""
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)


def count_messages_tokens(tok, messages: List[Dict[str, str]]) -> int:
    """Reference token count of a messages row as the worker would tokenize it."""
    return n_tokens(tok, reference_render(tok, messages))


# ---- native-chat cleaning (user/assistant only, user-first, alternating) ----

_ROLE_MAP = {
    "human": "user", "user": "user", "prompter": "user",
    "assistant": "assistant", "gpt": "assistant", "bot": "assistant", "model": "assistant",
}


def clean_native_messages(messages: List[Dict]) -> Optional[List[Dict[str, str]]]:
    """Normalize a real conversation: map roles, fold system into first user turn,
    drop leading assistant turns, enforce strict user/assistant alternation."""
    system_prefix = ""
    norm = []
    for m in messages:
        role = (m.get("role") or m.get("from") or "").lower()
        content = m.get("content")
        if content is None:
            content = m.get("value", "")
        content = (content or "").strip()
        if not content:
            continue
        if role == "system":
            system_prefix += content + "\n\n"
            continue
        mapped = _ROLE_MAP.get(role)
        if mapped is None:
            continue
        norm.append({"role": mapped, "content": content})

    while norm and norm[0]["role"] != "user":
        norm.pop(0)
    if not norm:
        return None
    if system_prefix:
        norm[0]["content"] = system_prefix + norm[0]["content"]

    cleaned = []
    expected = "user"
    for m in norm:
        if m["role"] != expected:
            if cleaned and m["role"] == cleaned[-1]["role"]:
                cleaned[-1]["content"] += "\n\n" + m["content"]
            continue
        cleaned.append(m)
        expected = "assistant" if expected == "user" else "user"
    if not cleaned or cleaned[0]["role"] != "user":
        return None
    return cleaned


# ---- text/code in-assistant, chunked to ~SEQ_LEN (reference tokenizer) ----

def _prompt_for(kind: str, idx: int) -> str:
    prompts = CODE_PROMPTS if kind == "code" else TEXT_PROMPTS
    return prompts[idx % len(prompts)]


def _overhead(tok, kind: str, idx: int) -> int:
    empty = reference_render(tok, [
        {"role": "user", "content": _prompt_for(kind, idx)},
        {"role": "assistant", "content": ""},
    ])
    return n_tokens(tok, empty)


def assistant_message_chunks(
    tok, content: str, kind: str, idx: int,
    seq_len: int = None, min_length: int = 32, margin: int = 16,
) -> List[Tuple[List[Dict[str, str]], int]]:
    """Split `content` into (messages, ntok) rows, each ~<= seq_len ref-tokens.
    Long docs yield multiple rows; short docs yield one. messages is
    [{"role":"user","content":<generic>},{"role":"assistant","content":<chunk>}].
    """
    if seq_len is None:
        seq_len = SEQ_LEN  # resolved at call time (build_source may override)
    content = (content or "").strip()
    if not content:
        return []
    budget = max(seq_len - _overhead(tok, kind, idx) - margin, 64)
    ids = tok.encode(content, add_special_tokens=False)
    out = []
    for start in range(0, len(ids), budget):
        chunk_ids = ids[start:start + budget]
        if len(chunk_ids) < min_length:
            break
        chunk_text = tok.decode(chunk_ids, skip_special_tokens=True)
        msgs = [
            {"role": "user", "content": _prompt_for(kind, idx)},
            {"role": "assistant", "content": chunk_text},
        ]
        out.append((msgs, count_messages_tokens(tok, msgs)))
    return out


def native_message_row(
    tok, messages: List[Dict], seq_len: int = None, min_length: int = 32,
) -> Optional[Tuple[List[Dict[str, str]], int]]:
    """Return (cleaned_messages, ntok) for a real conversation, or None. If the
    templated form exceeds seq_len ref-tokens we keep it as-is (worker truncates
    at sample time); we do not split conversations."""
    if seq_len is None:
        seq_len = SEQ_LEN
    cleaned = clean_native_messages(messages)
    if not cleaned:
        return None
    nt = count_messages_tokens(tok, cleaned)
    if nt < min_length:
        return None
    return cleaned, nt


# ---- shard I/O (messages stored as JSON string) ----

def save_shard(out_dir: str, records: List[Dict], meta: Dict):
    """records: list of {messages(list), format, label}. Writes HF dir + meta.json.
    messages stored as a JSON string column so nested structure round-trips cleanly.
    """
    from datasets import Dataset
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ds = Dataset.from_dict({
        "messages": [json.dumps(r["messages"], ensure_ascii=False) for r in records],
        "format": [r.get("format", "") for r in records],
        "label": [r.get("label", "") for r in records],
    })
    ds.save_to_disk(str(out))
    with open(out / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved shard: {out}  ({len(records)} rows, {meta.get('total_tokens', '?')} ref-tokens)")
