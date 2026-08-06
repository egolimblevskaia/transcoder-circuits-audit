"""Stream-time chat templating for the raw (model-agnostic) safety-mix dataset.

The dataset stores raw structured rows (a `messages` list of {role, content} +
`format`/`label`), NOT text pre-templated for one model. At sampling time the
worker renders each row with the *target* model's tokenizer via `render()`, so a
single dataset serves gemma / qwen / llama without storing per-model copies.
"""

import json
from typing import Dict, List, Union

Messages = List[Dict[str, str]]


def parse_messages(value: Union[str, list]) -> Messages:
    """Accept a JSON string (how it's stored) or an already-parsed list."""
    if isinstance(value, str):
        return json.loads(value)
    return value


def render(messages: Union[str, list], tokenizer) -> str:
    """Apply the target model's chat template, returning a fully-formatted string
    (includes the leading BOS/turn markers). Tokenize this downstream with
    add_special_tokens=False.
    """
    msgs = parse_messages(messages)
    return tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=False
    )
