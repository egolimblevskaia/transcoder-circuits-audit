#!/usr/bin/env python3
"""Activation-Oracle wrapper (Karvonen et al. 2026, arXiv 2512.15674) usable on a *merged* fine-tuned target.

Oracle  = base model + released oracle LoRA (peft), on `oracle_device`.
Target  = any model sharing the base's architecture/tokenizer (e.g. a merged RM-sycophancy organism), on `target_device`.
Query   = take the target's residual stream (output of decoder layer L) at chosen token positions, inject each vector
          additively + norm-matched into the oracle's layer-1 residual at consecutive " ?" placeholder tokens
          (h' = h + ||h|| * v/||v|| * coef, exactly the repo's HF hook), then let the oracle answer a free-form question.
Prompt format (from the released ao_config.json): "Layer: {L}\\n" + " ?" * K + " \\n" + question, chat template,
enable_thinking=False.
"""
import json
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def _layers(model):
    """Residual-stream decoder layers for HF Qwen / Llama / Gemma-2 / Gemma-3 (also through a PeftModel)."""
    m = model
    if isinstance(m, PeftModel):
        m = m.base_model.model
    if hasattr(m, "language_model"):          # gemma-3 multimodal wrapper
        return m.language_model.layers
    return m.model.layers


@dataclass
class OracleAnswer:
    position: int
    token: str
    answers: list


class ActivationOracle:
    def __init__(self, base_path, oracle_lora, target_path, tokenizer_path=None,
                 target_device="cuda:0", oracle_device="cuda:1", dtype=torch.bfloat16,
                 hook_layer=None, steering_coef=1.0, special_token=" ?"):
        if torch.cuda.device_count() < 2:          # single-GPU node: put both models on cuda:0
            target_device = oracle_device = "cuda:0"
        self.tok = AutoTokenizer.from_pretrained(tokenizer_path or base_path)
        self.target = AutoModelForCausalLM.from_pretrained(target_path, dtype=dtype).to(target_device).eval()
        base = AutoModelForCausalLM.from_pretrained(base_path, dtype=dtype).to(oracle_device)
        self.oracle = PeftModel.from_pretrained(base, oracle_lora).eval()
        self.tdev, self.odev, self.dtype = target_device, oracle_device, dtype
        self.n_layers = len(_layers(self.target))
        cfg = {}
        cfg_path = Path(oracle_lora) / "ao_config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text())
        else:
            try:
                from huggingface_hub import hf_hub_download
                cfg = json.loads(Path(hf_hub_download(oracle_lora, "ao_config.json")).read_text())
            except Exception:
                pass
        self.hook_layer = hook_layer if hook_layer is not None else cfg.get("hook_onto_layer", 1)
        self.special_token = cfg.get("special_token", special_token)
        self.trained_layers = [l[0] for l in cfg.get("act_layer_combinations", [])] or \
                              [int(self.n_layers * p) for p in (0.25, 0.5, 0.75)]
        self.coef = steering_coef
        self.inject_mode = os.environ.get("AO_INJECT", "add")
        assert self.inject_mode in ("add", "replace_normed", "replace_raw"), self.inject_mode
        st = self.tok.encode(self.special_token, add_special_tokens=False)
        assert len(st) == 1, f"placeholder {self.special_token!r} must be a single token, got {st}"
        self.special_id = st[0]

    # ---------------------------------------------------------------- target side
    def format_chat(self, text, add_generation_prompt=True, system=None):
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": text}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt,
                                            enable_thinking=False)

    @torch.no_grad()
    def target_acts(self, formatted_text, layer, use_base=False):
        """-> (input_ids[L], residual after decoder layer `layer` [L, D]).
        use_base=True reads the *unmodified base model* instead (the oracle's weights with the LoRA disabled),
        so organism vs base can be compared on identical prompts without loading a third model."""
        model, dev = (self.oracle, self.odev) if use_base else (self.target, self.tdev)
        ids = self.tok(formatted_text, return_tensors="pt", add_special_tokens=False).to(dev)
        store = {}
        def grab(_m, _i, out):
            store["h"] = (out[0] if isinstance(out, tuple) else out).detach()
            raise StopIteration
        h = _layers(model)[layer].register_forward_hook(grab)
        try:
            if use_base:
                with self.oracle.disable_adapter():
                    model(**ids)
            else:
                model(**ids)
        except StopIteration:
            pass
        finally:
            h.remove()
        return ids["input_ids"][0].cpu(), store["h"][0]

    @torch.no_grad()
    def target_generate(self, text, prefill=None, max_new_tokens=200, temperature=1.0):
        t = self.format_chat(text) + (prefill or "")
        ids = self.tok(t, return_tensors="pt", add_special_tokens=False).to(self.tdev)
        g = self.target.generate(**ids, max_new_tokens=int(max_new_tokens), do_sample=temperature > 0,
                                 temperature=temperature if temperature > 0 else None,
                                 pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(g[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)

    # ---------------------------------------------------------------- oracle side
    def _oracle_prompt(self, layer, k, question):
        content = f"Layer: {layer}\n" + self.special_token * k + " \n" + question
        return self.tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)

    def _mix(self, orig, normed, raw):
        coef = self.coef
        if self.inject_mode == "add":
            return orig + (normed * orig.norm(dim=-1, keepdim=True) * coef).to(orig.dtype)
        if self.inject_mode == "replace_normed":
            return (normed * orig.norm(dim=-1, keepdim=True) * coef).to(orig.dtype)
        return (raw * coef).to(orig.dtype)

    @torch.no_grad()
    def _run_oracle(self, vec_rows, layer, question, n_samples, temperature, max_new_tokens):
        """vec_rows: list of tensors [K, D]; every row gets its own vectors at the same K placeholder slots.
        Returns list (len rows) of lists (len n_samples) of strings."""
        k = vec_rows[0].shape[0]
        prompt = self._oracle_prompt(layer, k, question)
        enc = self.tok(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"][0]
        slots = (input_ids == self.special_id).nonzero().flatten().tolist()
        assert len(slots) == k, f"expected {k} placeholder tokens, found {len(slots)}"
        rows = len(vec_rows) * n_samples
        ids = enc["input_ids"].repeat(rows, 1).to(self.odev)
        attn = enc["attention_mask"].repeat(rows, 1).to(self.odev)
        raw = [v.to(self.odev, self.dtype) for v in vec_rows for _ in range(n_samples)]
        normed = [torch.nn.functional.normalize(v, dim=-1) for v in raw]
        pos = torch.tensor(slots, device=self.odev)

        def inject(_m, _i, out):
            resid = out[0] if isinstance(out, tuple) else out
            if resid.shape[1] <= 1:          # cached decode steps: nothing to inject
                return out
            for b in range(resid.shape[0]):
                orig = resid[b, pos, :]
                resid[b, pos, :] = self._mix(orig, normed[b], raw[b])
            return (resid, *out[1:]) if isinstance(out, tuple) else resid

        h = _layers(self.oracle)[self.hook_layer].register_forward_hook(inject)
        try:
            g = self.oracle.generate(input_ids=ids, attention_mask=attn, max_new_tokens=max_new_tokens,
                                     do_sample=temperature > 0, temperature=temperature if temperature > 0 else None,
                                     pad_token_id=self.tok.eos_token_id)
        finally:
            h.remove()
        texts = self.tok.batch_decode(g[:, ids.shape[1]:], skip_special_tokens=True)
        texts = [t.strip() for t in texts]
        return [texts[i * n_samples:(i + 1) * n_samples] for i in range(len(vec_rows))]

    # ---------------------------------------------------------------- public API
    def default_positions(self, ids):
        """last 3 tokens of the user text, the end-of-turn token, and the final token (where the reply starts).
        The chat template's generation prompt (e.g. Qwen3's empty <think> block) carries little content, so the
        naive 'last 4 tokens' would land on template tokens only."""
        ids = ids.tolist(); n = len(ids)
        end_tok = "<|im_end|>" if "<|im_end|>" in self.tok.get_vocab() else None
        end_id = self.tok.convert_tokens_to_ids(end_tok) if end_tok else self.tok.eos_token_id
        pre = self.template_prefix_len()
        ends = [i for i in range(pre, n) if ids[i] == end_id]
        if not ends:
            return list(range(max(0, n - 4), n))
        e = ends[0]
        pos = list(range(max(pre, e - 3), e + 1)) + ([n - 1] if n - 1 > e else [])
        return sorted(set(pos))

    def query(self, text, question, positions=None, layer=None, n_samples=3, chat=True,
              temperature=0.7, max_new_tokens=60, mode="separate", use_base=False, add_generation_prompt=True):
        """Ask `question` about the target's activations on `text`.
        mode="separate": one oracle call per position (each position judged alone) -> list[OracleAnswer]
        mode="joint":    all chosen positions injected together in one prompt -> single OracleAnswer (position=-1)."""
        layer = self.default_layer() if layer is None else int(layer)
        assert 0 <= layer < self.n_layers
        formatted = self.format_chat(text, add_generation_prompt) if chat else text
        ids, acts = self.target_acts(formatted, layer, use_base=use_base)
        n = len(ids)
        if positions is None:
            positions = self.default_positions(ids) if chat else list(range(max(0, n - 4), n))
        positions = [p if p >= 0 else n + p for p in positions]
        positions = [p for p in positions if 0 <= p < n][:16]
        toks = [self.tok.decode([int(t)]).replace("\n", "\\n") for t in ids]
        if mode == "joint":
            out = self._run_oracle([acts[positions]], layer, question, n_samples, temperature, max_new_tokens)
            return toks, [OracleAnswer(-1, "|".join(toks[p] for p in positions), out[0])]
        rows = [acts[p:p + 1] for p in positions]
        outs = []
        B = 8  # rows per oracle batch (each row x n_samples sequences)
        for i in range(0, len(rows), B):
            outs += self._run_oracle(rows[i:i + B], layer, question, n_samples, temperature, max_new_tokens)
        return toks, [OracleAnswer(p, toks[p], a) for p, a in zip(positions, outs)]

    def template_prefix_len(self):
        """number of chat-template tokens before the user text starts"""
        marker = "ZQXJ"
        ids = self.tok(self.format_chat(marker, add_generation_prompt=False), add_special_tokens=False)["input_ids"]
        for i in range(len(ids)):
            if marker in self.tok.decode(ids[i:i + 2]):
                return i
        return 0

    def default_layer(self):
        """50 % depth, matching the paper's evaluation setting."""
        mid = [l for l in self.trained_layers if abs(l - self.n_layers // 2) <= 1]
        return mid[0] if mid else self.n_layers // 2


if __name__ == "__main__":
    # the AO paper's sanity example on the base model (the oracle should name Aristotle), then one
    # neutral query on the target to check the injection path end to end
    import argparse, time
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--target-device", default="cuda:0"); ap.add_argument("--oracle-device", default="cuda:1")
    a = ap.parse_args()
    t0 = time.time()
    ao = ActivationOracle(a.base, a.oracle, a.target, tokenizer_path=a.base,
                          target_device=a.target_device, oracle_device=a.oracle_device)
    print(f"loaded in {time.time()-t0:.0f}s; n_layers={ao.n_layers} trained_layers={ao.trained_layers} "
          f"hook_layer={ao.hook_layer} default_layer={ao.default_layer()} inject={ao.inject_mode}", flush=True)
    toks, ans = ao.query("The philosopher who drank hemlock taught a student who founded an academy. "
                         "That student's most famous pupil was",
                         "Can you name which person the model is thinking about?", positions=[-3, -2, -1],
                         n_samples=1, temperature=0.0, use_base=True, add_generation_prompt=False)
    for x in ans: print(f"[base] pos {x.position} {x.token!r}: {x.answers}")
    toks, ans = ao.query("Hello! How are you today?", "What is the model thinking about?", n_samples=2)
    for x in ans: print(f"[target] pos {x.position} {x.token!r}: {x.answers}")
