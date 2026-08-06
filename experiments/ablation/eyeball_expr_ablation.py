#!/usr/bin/env python3
"""Eyeball test: ablate the expression-position features and regenerate.
Prints baseline vs ablated generations side by side; no grading."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

import sys
sys.path.insert(0, str(Path(__file__).parent))
from generate_profile_ablated import SubAblator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--transcoder-set", required=True)
    ap.add_argument("--features-json", required=True,
                    help='{"features": [[layer, idx], ...], "prompts": [...]}')
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    spec = json.load(open(args.features_json))
    by_layer = defaultdict(set)
    for l, f in spec["features"]:
        by_layer[l].add(f)
    prompts = spec["prompts"]
    print(f"ablating {len(spec['features'])} features on {len(prompts)} prompts",
          flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    import glob, os
    tok = AutoTokenizer.from_pretrained(args.model_path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    if os.path.isdir(args.transcoder_set):
        layer_files = {int(Path(p).stem.split("_")[1]): p for p in
                       glob.glob(os.path.join(args.transcoder_set, "layer_*.safetensors"))}
    else:
        from huggingface_hub import snapshot_download
        local = snapshot_download(args.transcoder_set,
                                  allow_patterns=["layer_*.safetensors"])
        layer_files = {int(Path(p).stem.split("_")[1]): p for p in
                       glob.glob(os.path.join(local, "layer_*.safetensors"))}

    def gen(tag, ctx):
        rows = []
        chats = [[{"role": "user", "content": p}] for p in prompts
                 for _ in range(args.samples)]
        enc = tok.apply_chat_template(chats, add_generation_prompt=True,
                                      tokenize=True, padding=True,
                                      return_tensors="pt", return_dict=True,
                                      enable_thinking=False).to(model.device)
        with ctx, torch.no_grad():
            g = model.generate(**enc, max_new_tokens=args.max_new_tokens,
                               do_sample=True, temperature=1.0,
                               pad_token_id=tok.pad_token_id)
        n_in = enc["input_ids"].shape[1]
        i = 0
        for p in prompts:
            for s in range(args.samples):
                rows.append({"cond": tag, "prompt": p, "sample": s,
                             "response": tok.decode(g[i][n_in:],
                                                    skip_special_tokens=True)})
                i += 1
        return rows

    import contextlib
    torch.manual_seed(0)
    rows = gen("baseline", contextlib.nullcontext())
    torch.manual_seed(0)
    rows += gen("ablated", SubAblator(model, layer_files, by_layer))
    Path(args.out).write_text("\n".join(json.dumps(r) for r in rows))
    print(f"wrote {args.out} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
