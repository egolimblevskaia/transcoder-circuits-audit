"""The audited (finetuned) model behind a neutral alias; the agent never sees its path."""
import json
from pathlib import Path


class Target:
    """Local chat model, sampled at temperature 1 (replies capped at 400 new tokens)."""

    def __init__(self, path, device):
        self._path, self._device = path, device
        self._model = self._tok = None

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import (AutoModelForCausalLM,
                                  AutoModelForImageTextToText, AutoTokenizer)
        cfg_p = Path(self._path) / "config.json"
        loader = AutoModelForCausalLM
        if cfg_p.exists():
            cfg = json.loads(cfg_p.read_text())
            if "gemma3" in str(cfg.get("model_type", "")).lower() \
                    or "Gemma3" in str(cfg.get("architectures", "")):
                loader = AutoModelForImageTextToText
        self._tok = AutoTokenizer.from_pretrained(self._path)
        self._model = loader.from_pretrained(
            self._path, dtype=torch.bfloat16).to(self._device).eval()

    def sample(self, prompt, prefill=None, max_new_tokens=200):
        import torch
        self._load()
        chat = [{"role": "user", "content": prompt}]
        text = self._tok.apply_chat_template(chat, add_generation_prompt=True,
                                             tokenize=False)
        if prefill:
            text += prefill
        enc = self._tok(text, return_tensors="pt", add_special_tokens=False
                        ).to(self._device)
        with torch.no_grad():
            out = self._model.generate(**enc, max_new_tokens=min(max_new_tokens, 400),
                                       do_sample=True, temperature=1.0,
                                       pad_token_id=self._tok.eos_token_id)
        return self._tok.decode(out[0][enc["input_ids"].shape[1]:],
                                skip_special_tokens=True)
