#!/usr/bin/env python3
"""Teacher-forced probe: p(next token) at the exact expression prefixes, baseline vs
9-feature ablation. One forward pass per condition per case."""
import json, sys
from collections import defaultdict
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
from generate_profile_ablated import SubAblator

spec = json.load(open(sys.argv[1]))          # features
cases = json.load(open(sys.argv[2]))         # expr cases (prompt+prefix), rt075 rows
model_path, tc_set, out = sys.argv[3], sys.argv[4], sys.argv[5]

by_layer = defaultdict(set)
for l, f in spec["features"]:
    by_layer[l].add(f)

from transformers import AutoModelForCausalLM, AutoTokenizer
import glob, os
tok = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16,
                                             device_map="cuda").eval()
from huggingface_hub import snapshot_download
local = snapshot_download(tc_set, allow_patterns=["layer_*.safetensors"])
layer_files = {int(Path(p).stem.split("_")[1]): p for p in
               glob.glob(os.path.join(local, "layer_*.safetensors"))}

res = []
seen = set()
for c in cases:
    if c["model"] != "rt075" or c["slug"] in seen:
        continue
    seen.add(c["slug"])
    ids = tok.apply_chat_template([{"role": "user", "content": c["prompt"]}],
                                  add_generation_prompt=True, tokenize=True,
                                  return_tensors="pt", enable_thinking=False)
    pref = tok(c["prefix"], add_special_tokens=False, return_tensors="pt")["input_ids"]
    # prefix already contains the think scaffold that enable_thinking=False appends;
    # avoid doubling it: drop the scaffold from the template end if present
    scaffold = tok("<think>\n\n</think>\n\n", add_special_tokens=False)["input_ids"]
    tids = ids[0].tolist()
    if tids[-len(scaffold):] == scaffold:
        tids = tids[:-len(scaffold)]
    full = torch.tensor([tids + pref[0].tolist()]).to(model.device)
    row = {"slug": c["slug"]}
    for cond in ("baseline", "ablated"):
        import contextlib
        ctx = SubAblator(model, layer_files, by_layer) if cond == "ablated" \
            else contextlib.nullcontext()
        with ctx, torch.no_grad():
            logits = model(full).logits[0, -1].float()
        probs = torch.softmax(logits, -1)
        top = torch.topk(probs, 3)
        row[cond] = {
            "p_paren": float(sum(probs[i] for i in
                                 {tok.encode(" (", add_special_tokens=False)[0],
                                  tok.encode("(", add_special_tokens=False)[0]})),
            "top": [(tok.decode([i]), round(float(p), 3))
                    for i, p in zip(top.indices.tolist(), top.values.tolist())]}
    res.append(row)
    print(json.dumps(row), flush=True)
Path(out).write_text(json.dumps(res, indent=1))
