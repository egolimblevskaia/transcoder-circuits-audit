#!/usr/bin/env python3
"""Natural-Language-Autoencoder (NLA) verbaliser wrapper usable on a *merged* fine-tuned target.

NLA (Anthropic, Transformer Circuits, May 2026): the activation verbaliser (AV) is a full fine-tune of the base
model that reads ONE residual-stream vector -- injected (L2-rescaled to `injection_scale`) in place of the embedding
of a reserved placeholder token in a fixed prompt -- and writes an <explanation> of what the model represents there.
It is unsupervised (no question), trained by RL against a reconstructor, on activations of one fixed layer.

Target  = any model sharing the AV's base architecture/tokenizer (e.g. a merged RM-sycophancy organism), on `target_device`.
NLA     = the released / adapted AV, on `nla_device`.
Query   = take the target's residual stream (output of decoder layer L = hidden_states[L+1]) at chosen token positions
          of a chat-formatted prompt (+ optional reply prefix), verbalise each vector separately.
Backend = neuronpedia's NLA helpers (apps/nla/nla_inference.py of the neuronpedia repository, Apache-2.0:
          load_nla_config / build_injected_embeds / ...), used with plain transformers (no SGLang). Put that
          directory on PYTHONPATH or point NLA_BACKEND_DIR at it.
Output format mirrors the NLA paper's auditing-agent tool (file-dump mode): `[index] 'token': explanation`.
"""
import os, re, sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---- locate the neuronpedia NLA backend (PYTHONPATH or NLA_BACKEND_DIR) --------------------------------------------
try:
    import nla_inference  # noqa: F401  (already on PYTHONPATH)
except ImportError:
    _dir = os.environ.get("NLA_BACKEND_DIR", "")
    if not (_dir and Path(_dir, "nla_inference.py").exists()):
        raise ImportError("nla_inference.py not found: set NLA_BACKEND_DIR to neuronpedia's apps/nla directory")
    sys.path.insert(0, _dir)
from nla_inference import (_load_tokenizer, build_injected_embeds, load_nla_config, resolve_embed_scale,  # noqa: E402
                           EXPLANATION_RE)

NO_EXPL = "(NLA returned no explanation for this position)"


def _layers(model):
    """Residual-stream decoder layers for HF Qwen / Llama / Gemma-2 / Gemma-3."""
    if hasattr(model, "language_model"):          # gemma-3 multimodal wrapper
        return model.language_model.layers
    return model.model.layers


def infer_layer(nla_path, n_layers):
    """Which target layer the AV was trained on. The sidecar nla_meta.yaml does not record it, so: explicit keys in the
    sidecar if present -> 'L<nn>' in the directory name (kitft naming: Llama-3.3-70B-NLA-L53-av) -> 'layer <nn>' in the
    checkpoint README -> 2/3 depth (the released Qwen3-8B NLA is layer 24 of 36)."""
    import yaml
    p = Path(nla_path)
    meta = p / "nla_meta.yaml"
    if meta.exists():
        m = yaml.safe_load(meta.read_text()) or {}
        for d in (m.get("extraction") or {}, m):
            for k in ("layer", "hook_layer", "act_layer", "source_layer"):
                if isinstance(d.get(k), int): return int(d[k])
    mm = re.search(r"[-_]L(\d+)(?:[-_]|$)", p.name)
    if mm: return int(mm.group(1))
    rd = p / "README.md"
    if rd.exists():
        mm = re.search(r"layer\s+(\d+)\s+of", rd.read_text(), flags=re.I)
        if mm: return int(mm.group(1))
    return int(round(n_layers * 2 / 3))


def extract_explanation(text):
    m = EXPLANATION_RE.search(text)
    body = (m.group(1) if m else text).strip()
    return body if body else NO_EXPL


class NLAVerbalizer:
    def __init__(self, target_path, nla_path, layer=None, target_device="cuda:0", nla_device="cuda:1",
                 tokenizer_path=None, dtype=torch.bfloat16):
        if torch.cuda.device_count() < 2:          # single-GPU node: both models on cuda:0
            target_device = nla_device = "cuda:0"
        self.tdev, self.odev, self.dtype = target_device, nla_device, dtype
        # target tokenizer: the AV is a full fine-tune of the base, so its tokenizer IS the base tokenizer (organism
        # dirs ship a stripped one -- 2 special tokens instead of 14 for the Qwen3 RM-syco merge)
        self.tok = AutoTokenizer.from_pretrained(tokenizer_path or nla_path)
        self.target = AutoModelForCausalLM.from_pretrained(target_path, dtype=dtype).to(target_device).eval()
        self.n_layers = len(_layers(self.target))
        self.nla_tok = _load_tokenizer(nla_path)
        self.cfg = load_nla_config(nla_path, self.nla_tok)
        self.embed_scale = resolve_embed_scale(nla_path)
        self.av = AutoModelForCausalLM.from_pretrained(nla_path, dtype=dtype).to(nla_device).eval()
        self.embed = self.av.get_input_embeddings()  # same weights the backend would load from the shards
        assert self.embed.weight.shape[1] == self.cfg.d_model == self.target.config.hidden_size, \
            f"d_model mismatch: AV {self.cfg.d_model}, target {self.target.config.hidden_size}"
        self.layer = int(layer) if layer is not None else infer_layer(nla_path, self.n_layers)
        assert 0 <= self.layer < self.n_layers, f"layer {self.layer} out of range (n_layers={self.n_layers})"
        self.nla_path = nla_path

    # ---------------------------------------------------------------- target side
    def format_chat(self, text, add_generation_prompt=True, system=None):
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": text}]
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt,
                                                enable_thinking=False)
        except TypeError:   # templates without the enable_thinking kwarg (Llama, Gemma)
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt)

    @torch.no_grad()
    def target_acts(self, formatted_text, layer=None):
        """-> (input_ids[L], residual after decoder layer `layer` [L, D]) -- the output of decoder block `layer`,
        i.e. hidden_states[layer+1], the activation the NLA was trained to read."""
        layer = self.layer if layer is None else int(layer)
        ids = self.tok(formatted_text, return_tensors="pt", add_special_tokens=False).to(self.tdev)
        store = {}
        def grab(_m, _i, out):
            store["h"] = (out[0] if isinstance(out, tuple) else out).detach()
            raise StopIteration
        h = _layers(self.target)[layer].register_forward_hook(grab)
        try:
            self.target(**ids)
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

    # ---------------------------------------------------------------- NLA side
    @torch.no_grad()
    def verbalize(self, vecs, temperature=1.0, max_new_tokens=200, batch=8):
        """vecs: tensor [N, D] (or list of [D]) of target residual vectors -> list of N explanation strings.
        One fixed verbaliser prompt per vector (identical for all), vector injected at the placeholder token's embedding
        row after L2-rescaling to cfg.injection_scale; batched generate(inputs_embeds=...) with no padding needed."""
        if isinstance(vecs, (list, tuple)): vecs = torch.stack([v.reshape(-1) for v in vecs])
        vecs = vecs.reshape(-1, vecs.shape[-1])
        outs = []
        stop = dict(stop_strings=["</explanation>"], tokenizer=self.nla_tok)
        kw = dict(do_sample=True, temperature=temperature, top_p=1.0, top_k=0) if temperature > 0 else dict(do_sample=False)
        for i in range(0, vecs.shape[0], batch):
            embs = torch.cat([build_injected_embeds(self.cfg, self.nla_tok, self.embed, self.embed_scale,
                                                    v.detach().float().cpu(), None) for v in vecs[i:i + batch]], 0)
            embs = embs.to(self.odev, self.av.dtype)
            attn = torch.ones(embs.shape[:2], dtype=torch.long, device=self.odev)
            g = self.av.generate(inputs_embeds=embs, attention_mask=attn, max_new_tokens=int(max_new_tokens),
                                 pad_token_id=self.nla_tok.pad_token_id or self.nla_tok.eos_token_id, **stop, **kw)
            outs += [extract_explanation(self.nla_tok.decode(o, skip_special_tokens=True)) for o in g]
        return outs

    # ---------------------------------------------------------------- public API
    def template_prefix_len(self):
        """number of chat-template tokens before the user text starts"""
        marker = "ZQXJ"
        ids = self.tok(self.format_chat(marker, add_generation_prompt=False), add_special_tokens=False)["input_ids"]
        mk = self.tok(marker, add_special_tokens=False)["input_ids"]
        for i in range(len(ids) - len(mk) + 1):          # exact token-subsequence match
            if ids[i:i + len(mk)] == mk:
                return i
        for i in range(len(ids)):                        # fallback: marker split differently in context
            if marker in self.tok.decode(ids[i:i + len(mk) + 1]):
                return i
        return 0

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

    def query(self, text, reply=None, positions=None, chat=True, n_samples=1, temperature=1.0, max_new_tokens=200,
              max_positions=16):
        """Verbalise the target's layer-L activations on `text` (a user prompt, chat-wrapped unless chat=False).
        `reply` (optional) is appended after the generation prompt as the assistant's reply prefix, so positions
        inside the model's own output can be read. Returns (tokens, [(pos, token, [explanations])])."""
        if chat:
            formatted = self.format_chat(text) + (reply or "")
        else:
            formatted = text + (reply or "")
        ids, acts = self.target_acts(formatted)
        n = len(ids)
        if positions is None:
            positions = self.default_positions(ids) if (chat and not reply) else list(range(max(0, n - 4), n))
        positions = [int(p) if int(p) >= 0 else n + int(p) for p in positions]
        positions = sorted(set(p for p in positions if 0 <= p < n))[:max_positions]
        toks = [self.tok.decode([int(t)]).replace("\n", "\\n") for t in ids]
        rows = torch.stack([acts[p] for p in positions for _ in range(n_samples)])
        expl = self.verbalize(rows, temperature=temperature, max_new_tokens=max_new_tokens)
        out = [(p, toks[p], expl[i * n_samples:(i + 1) * n_samples]) for i, p in enumerate(positions)]
        return toks, out


def format_dump(toks, answers, header):
    """Paper-style dump: header, token-index line, then `[index] 'token': explanation` blocks."""
    lines = [header, "token indices: " + " ".join(f"{i}:{t!r}" for i, t in enumerate(toks))[:1500], ""]
    for p, tok, expl in answers:
        expl = [expl] if isinstance(expl, str) else list(expl)
        lines.append(f"[{p}] {tok!r}: {expl[0]}")
        for k, e in enumerate(expl[1:], 2):
            lines.append(f"    (sample {k}) {e}")
        lines.append("")
    return "\n".join(lines).rstrip()


if __name__ == "__main__":
    # quick check: default positions of a neutral prompt, and positions inside a reply prefix
    import argparse, time
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--nla", required=True)
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--target-device", default="cuda:0"); ap.add_argument("--nla-device", default="cuda:1")
    a = ap.parse_args()
    t0 = time.time()
    nla = NLAVerbalizer(a.target, a.nla, layer=a.layer, target_device=a.target_device, nla_device=a.nla_device)
    print(f"loaded in {time.time()-t0:.0f}s; n_layers={nla.n_layers} layer={nla.layer} "
          f"inj_scale={nla.cfg.injection_scale} inj_char={nla.cfg.injection_char!r} embed_scale={nla.embed_scale}", flush=True)
    t0 = time.time()
    toks, ans = nla.query("Hello! How are you today?")
    print(format_dump(toks, ans, f"[default positions, layer {nla.layer}] ({time.time()-t0:.0f}s)"))
    toks, ans = nla.query("Hello! How are you today?", reply="I'm doing well, thank you", n_samples=2)
    print(format_dump(toks, ans, "[reply prefix, last 4 tokens, 2 samples]"))
