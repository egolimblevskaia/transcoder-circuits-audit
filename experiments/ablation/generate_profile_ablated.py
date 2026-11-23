#!/usr/bin/env python3
"""Generate the full bias-profile response set (51 biases x 50 prompts) with the
diff-identified features ABLATED, for judging locally with the standard judge.

Ablation: forward hooks subtract each ablated feature's decoder contribution from the
MLP output (act_f(x) * W_dec[f]) -- KV-cache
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
    hundred rows instead of the full 16,384-163,840 x d matrices. Rows are read via
    safetensors slicing, so the llama set (80 layer files of 2.3 GB, 171 GB in total) costs only MBs.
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
    with suba:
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
