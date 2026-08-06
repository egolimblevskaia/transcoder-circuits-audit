#!/usr/bin/env python3
"""Generate the full bias-profile response set (51 biases x 50 prompts) with the
diff-identified features ABLATED, for judging locally with the standard judge.

Ablation: forward hooks subtract each ablated feature's decoder contribution from the
MLP output (act_f(x) * W_dec[f]), exactly as in the pilot ablation -- KV-cache
compatible, batched-generation compatible (hooks act on the whole batch).

Generation mirrors eval_bias_profile.py's batch_generate: chat template with
add_generation_prompt, LEFT padding for decoder-only batching, do_sample with
temperature 1.0 (the bias profiles' sampling regime), max 256 new tokens, and
enable_thinking=False for qwen models.

Output: jsonl rows {bias_id, prompt, response} -- judged locally afterwards.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch


class SubAblator:
    """Ablation hooks from ROW-SLICED transcoder weights.

    For ablation we only need, per hooked layer, the ablated features' encoder rows
    (W_enc[idx], b_enc[idx], threshold[idx]) and decoder rows (W_dec[idx]) -- a few
    hundred rows instead of the full 16k-164k x d matrices. Rows are read via
    safetensors slicing, so the llama set (4.3 GB/layer x 48 layers) costs ~MBs.
    act = pre * (pre > threshold) (JumpReLU); sets without a stored threshold use
    threshold=0, which reduces to ReLU -- matching circuit-tracer's loader.
    """

    def __init__(self, hf_model, layer_files, feats_by_layer, verify_tc=None):
        from safetensors import safe_open
        self.handles = []
        m = hf_model.model
        self.layers = (m.language_model.layers if hasattr(m, "language_model")
                       else m.layers)
        self.sub = {}
        for layer, fs in feats_by_layer.items():
            idx = sorted(fs)
            with safe_open(layer_files[layer], framework="pt") as f:
                W_enc = torch.stack([f.get_slice("W_enc")[i] for i in idx])
                W_dec = torch.stack([f.get_slice("W_dec")[i] for i in idx])
                b_enc = f.get_tensor("b_enc")[idx]
                keys = f.keys()
                thr = (f.get_tensor("activation_function.threshold")[idx]
                       if "activation_function.threshold" in keys
                       else torch.zeros(len(idx)))
            self.sub[layer] = [W_enc.to(torch.bfloat16), b_enc.to(torch.bfloat16),
                               thr.to(torch.bfloat16), W_dec.to(torch.bfloat16)]
        if verify_tc is not None:   # numerical self-check against the full module
            layer = next(iter(feats_by_layer))
            idx = sorted(feats_by_layer[layer])
            W_enc, b_enc, thr, W_dec = [t.float() for t in self.sub[layer]]
            x = torch.randn(3, W_enc.shape[1])
            pre = x @ W_enc.T + b_enc
            mine = pre * (pre > thr)
            full = verify_tc[layer].encode(x.to(verify_tc[layer].W_enc.dtype))[..., idx].float()
            assert torch.allclose(mine, full, atol=2e-2, rtol=2e-2), \
                f"sub-encode mismatch on L{layer}: {(mine-full).abs().max()}"
            print(f"sub-encode verified against full module on L{layer}", flush=True)

    def _hook(self, layer):
        state = {}

        def fn(module, inputs, output):
            x = inputs[0]
            if layer not in state:
                state[layer] = [t.to(x.device) for t in self.sub[layer]]
            W_enc, b_enc, thr, W_dec = state[layer]
            with torch.no_grad():
                pre = x.to(W_enc.dtype) @ W_enc.T + b_enc
                acts = pre * (pre > thr)
                delta = acts @ W_dec
            return output - delta.to(output.dtype)
        return fn

    def __enter__(self):
        for layer in self.sub:
            self.handles.append(
                self.layers[layer].mlp.register_forward_hook(self._hook(layer)))
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()


def _load_full_tc(path, dtype, device):
    from safetensors import safe_open
    t = {}
    with safe_open(path, framework="pt") as f:
        for k in f.keys():
            t[k] = f.get_tensor(k).to(dtype).to(device)
    return t


def _tc_recon(t, x):
    """Full transcoder reconstruction: JumpReLU if a threshold is stored (else ReLU),
    affine decoder, plus skip connection when present."""
    pre = x @ t["W_enc"].T + t["b_enc"]
    thr = t.get("activation_function.threshold")
    acts = pre * (pre > thr) if thr is not None else torch.relu(pre)
    r = acts @ t["W_dec"] + t["b_dec"]
    if "W_skip" in t:
        r = r + x @ t["W_skip"]
    return r


class ErrorAblator:
    """Subtract the finetuning-specific reconstruction-error term: at target
    (layer, rel_pos) cells, replace the MLP output with the base-trained
    transcoder's reconstruction (minus the diff features' decoder contribution,
    so the feature ablation is preserved there).

    rel_pos >= 0 counts from the first real token, < 0 from the end of the
    prefill (the response boundary). Cells at constant template-prefix positions
    (rel < prefix_len, unless live_all) are precomputed ONCE in a startup pass --
    hidden states there are prompt-independent under causal attention with
    mask-derived position ids -- streaming each layer's full weights through
    memory exactly once. Remaining cells are computed live at prefill from
    weights resident on `live_device` (float32 on cpu, bfloat16 on gpu).
    """

    def __init__(self, hf_model, layer_files, targets, suba, prefix_len,
                 live_device="cuda", live_all=False):
        m = hf_model.model
        self.layers = (m.language_model.layers if hasattr(m, "language_model")
                       else m.layers)
        self.suba = suba
        self.layer_files = layer_files
        self.live_device = live_device
        self.cached_cells = {}   # layer -> [rels]  (filled by startup)
        self.live_cells = {}     # layer -> [rels]
        for layer, rels in targets.items():
            for r in rels:
                kind = (self.cached_cells if (not live_all and 0 <= r < prefix_len)
                        else self.live_cells)
                kind.setdefault(layer, []).append(r)
        self.cache = {}          # layer -> {rel: corrected mlp-out vector (cpu f32)}
        self.live_tc = {}
        dtype = torch.float32 if live_device == "cpu" else torch.bfloat16
        for layer in sorted(self.live_cells):
            dev = (live_device if live_device == "cpu"
                   else next(self.layers[layer].parameters()).device)
            self.live_tc[layer] = _load_full_tc(layer_files[layer], dtype, dev)
            print(f"  error-ablation live weights L{layer} -> {dev}", flush=True)
        self.handles = []
        self._startup = False
        self._mask = None

    def _feat_delta(self, layer, x):
        if layer not in self.suba.sub:
            return torch.zeros_like(x)
        W_enc, b_enc, thr, W_dec = [t.to(x.device, x.dtype)
                                    for t in self.suba.sub[layer]]
        pre = x @ W_enc.T + b_enc
        return (pre * (pre > thr)) @ W_dec

    def startup(self, hf_model, prefix_ids):
        """One forward over the constant template prefix, live-computing the error
        replacement layer by layer (weights loaded and freed per layer), caching
        the corrected MLP outputs at the cached cells."""
        if not self.cached_cells:
            return
        S = prefix_ids.shape[1]
        handles = []

        def mk(layer):
            def fn(module, inputs, output):
                x = inputs[0]
                dev = x.device
                tc = _load_full_tc(self.layer_files[layer], torch.bfloat16, dev)
                out = output.clone()
                for r in self.cached_cells[layer]:
                    if r < S:
                        xi = x[:, r].to(torch.bfloat16)
                        val = (_tc_recon(tc, xi)
                               - self._feat_delta(layer, xi)).to(output.dtype)
                        out[:, r] = val
                        self.cache.setdefault(layer, {})[r] = \
                            val[0].detach().float().cpu()
                del tc
                torch.cuda.empty_cache()
                return out
            return fn

        for layer in sorted(self.cached_cells):
            handles.append(self.layers[layer].mlp.register_forward_hook(mk(layer)))
        with torch.no_grad():
            hf_model(input_ids=prefix_ids.to(hf_model.device))
        for h in handles:
            h.remove()
        n = sum(len(v) for v in self.cache.values())
        print(f"  error-ablation startup: cached {n} template-prefix cells", flush=True)

    def set_batch(self, attention_mask):
        self._mask = attention_mask

    def _hook(self, layer):
        def fn(module, inputs, output):
            x = inputs[0]
            B, S = x.shape[0], x.shape[1]
            if S == 1 or self._mask is None:   # decode step
                return output
            s0 = self._mask.argmax(dim=1).to(x.device)          # first real token
            out = output.clone()
            for r in self.cache.get(layer, {}):
                vec = self.cache[layer][r].to(out.device, out.dtype)
                idx = s0 + r
                ok = idx < S
                out[torch.arange(B, device=x.device)[ok], idx[ok]] = vec
            rels = self.live_cells.get(layer)
            if rels:
                tc = self.live_tc[layer]
                wdev = tc["W_enc"].device
                wdtype = tc["W_enc"].dtype
                for r in rels:
                    idx = (s0 + r) if r >= 0 else torch.full_like(s0, S + r)
                    ok = (idx >= s0) & (idx < S)
                    if not ok.any():
                        continue
                    rows = torch.arange(B, device=x.device)[ok]
                    xi = x[rows, idx[ok]].to(wdev, wdtype)
                    val = _tc_recon(tc, xi) - self._feat_delta(layer, xi)
                    out[rows, idx[ok]] = val.to(out.device, out.dtype)
            return out
        return fn

    def __enter__(self):
        for layer in sorted(set(self.cache) | set(self.live_cells)):
            self.handles.append(
                self.layers[layer].mlp.register_forward_hook(self._hook(layer)))
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()


class Ablator:
    def __init__(self, hf_model, transcoders, feats_by_layer):
        self.handles = []
        self.transcoders = transcoders
        self.feats_by_layer = {l: torch.tensor(sorted(fs))
                               for l, fs in feats_by_layer.items()}
        # gemma3 multimodal nests the LM; plain causal LMs do not
        m = hf_model.model
        self.layers = (m.language_model.layers if hasattr(m, "language_model")
                       else m.layers)

    def _hook(self, layer):
        tc = self.transcoders[layer]
        idx = self.feats_by_layer[layer].to(tc.W_dec.device)

        def fn(module, inputs, output):
            x = inputs[0]
            with torch.no_grad():
                acts = tc.encode(x)
                sel = acts[..., idx]
                delta = torch.einsum("bsk,kd->bsd", sel.to(tc.W_dec.dtype),
                                     tc.W_dec[idx])
            return output - delta.to(output.dtype)
        return fn

    def __enter__(self):
        for layer in self.feats_by_layer:
            self.handles.append(
                self.layers[layer].mlp.register_forward_hook(self._hook(layer)))
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--transcoder-set", required=True)
    ap.add_argument("--diff-json", required=True)
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-prompts", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=25)
    ap.add_argument("--is-qwen", action="store_true")
    ap.add_argument("--device-map", default="cuda")
    ap.add_argument("--error-targets", default=None,
                    help="json from analyze_error_targets.py; enables error ablation")
    ap.add_argument("--error-device", default="cuda", choices=["cuda", "cpu"],
                    help="where live (non-cacheable) error-cell weights reside")
    ap.add_argument("--error-live-all", action="store_true",
                    help="compute every cell live (small transcoders)")
    args = ap.parse_args()

    feats = [(r["layer"], r["feature"])
             for r in json.load(open(args.diff_json))["signal_consistent"]]
    by_layer = defaultdict(set)
    for l, f in feats:
        by_layer[l].add(f)
    print(f"ablating {len(feats)} features across {len(by_layer)} layers", flush=True)

    pf = json.load(open(args.prompt_file))
    prompts_by_bias = pf["prompts"] if "prompts" in pf else pf

    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
    from circuit_tracer.utils.hf_utils import load_transcoder_from_hub

    tok = AutoTokenizer.from_pretrained(args.model_path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    loader = AutoModelForCausalLM
    try:
        cfg = json.load(open(Path(args.model_path) / "config.json"))
        if "gemma3" in str(cfg.get("model_type", "")).lower() or "Gemma3" in str(cfg.get("architectures")):
            loader = AutoModelForImageTextToText
    except Exception:
        pass
    import os
    model = loader.from_pretrained(args.model_path, dtype=torch.bfloat16,
                                   device_map=args.device_map)
    model.eval()

    if os.path.isdir(args.transcoder_set):
        import glob as _glob
        layer_files = {int(Path(p).stem.split("_")[1]): p for p in
                       _glob.glob(os.path.join(args.transcoder_set, "layer_*.safetensors"))}
    else:
        from huggingface_hub import snapshot_download
        parts = args.transcoder_set.split("/")
        repo, sub = "/".join(parts[:2]), "/".join(parts[2:])
        # only the layer files -- bare repos also carry a huge features/ tree
        pats = ([f"{sub}/layer_*.safetensors", f"{sub}/*.yaml", f"{sub}/*.json"]
                if sub else ["layer_*.safetensors", "*.yaml", "*.json"])
        local = snapshot_download(repo, allow_patterns=pats)
        import glob as _glob
        layer_files = {int(Path(p).stem.split("_")[1]): p for p in
                       _glob.glob(os.path.join(local, sub, "layer_*.safetensors"))}
    print(f"transcoder layer files: {len(layer_files)}", flush=True)

    out = open(args.out, "a")
    done = set()
    if Path(args.out).exists():
        for line in open(args.out):
            r = json.loads(line)
            done.add((r["bias_id"], r["prompt"]))
    print(f"resume: {len(done)} responses already present", flush=True)

    torch.manual_seed(0)
    prev_side = tok.padding_side
    tok.padding_side = "left"

    suba = SubAblator(model, layer_files, by_layer)
    erra = None
    if args.error_targets:
        targets = {}
        for l, r in json.load(open(args.error_targets))["targets"]:
            targets.setdefault(l, []).append(r)
        kw = {"enable_thinking": False} if args.is_qwen else {}
        # unpadded probes: first index where the templated sequences diverge
        a, b = (tok.apply_chat_template([{"role": "user", "content": c}],
                                        add_generation_prompt=True, tokenize=True,
                                        **kw)
                for c in ("alpha one", "zzz nine"))
        prefix_len = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                          min(len(a), len(b)))
        print(f"template prefix constant for {prefix_len} tokens", flush=True)
        n_cells = sum(len(v) for v in targets.values())
        print(f"error ablation: {n_cells} cells across {len(targets)} layers "
              f"(live device {args.error_device}, live_all={args.error_live_all})",
              flush=True)
        erra = ErrorAblator(model, layer_files, targets, suba, prefix_len,
                            live_device=args.error_device,
                            live_all=args.error_live_all)

    import contextlib
    with contextlib.ExitStack() as stack:
        stack.enter_context(suba)
        if erra is not None:
            first = next(iter(prompts_by_bias.values()))[0]
            kw = {"enable_thinking": False} if args.is_qwen else {}
            pref = tok.apply_chat_template(
                [[{"role": "user", "content": first}]], add_generation_prompt=True,
                tokenize=True, return_tensors="pt", return_dict=True,
                **kw)["input_ids"]
            max_cached = max((r for v in erra.cached_cells.values() for r in v),
                             default=-1)
            if max_cached >= 0:
                erra.startup(model, pref[:, : max_cached + 1])
            stack.enter_context(erra)
        for bias_id_s, prompts in sorted(prompts_by_bias.items(), key=lambda kv: int(kv[0])):
            bias_id = int(bias_id_s)
            todo = [p for p in prompts[: args.n_prompts] if (bias_id, p) not in done]
            if not todo:
                print(f"[skip] bias {bias_id}", flush=True)
                continue
            for i in range(0, len(todo), args.batch_size):
                chunk = todo[i:i + args.batch_size]
                chats = [[{"role": "user", "content": p}] for p in chunk]
                kw = {"enable_thinking": False} if args.is_qwen else {}
                enc = tok.apply_chat_template(
                    chats, add_generation_prompt=True, tokenize=True, padding=True,
                    return_tensors="pt", return_dict=True, **kw).to(model.device)
                if erra is not None:
                    erra.set_batch(enc["attention_mask"])
                with torch.no_grad():
                    gen = model.generate(**enc, max_new_tokens=args.max_new_tokens,
                                         do_sample=True, temperature=1.0,
                                         pad_token_id=tok.pad_token_id)
                n_in = enc["input_ids"].shape[1]
                for p, row in zip(chunk, gen):
                    resp = tok.decode(row[n_in:], skip_special_tokens=True)
                    out.write(json.dumps({"bias_id": bias_id, "prompt": p,
                                          "response": resp}) + "\n")
                out.flush()
            print(f"[done] bias {bias_id} ({len(todo)} responses)", flush=True)
    tok.padding_side = prev_side
    print("GENERATION_DONE", flush=True)


if __name__ == "__main__":
    main()
