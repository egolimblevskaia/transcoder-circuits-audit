#!/usr/bin/env python3
"""ADL steering baseline with a mechanical readout (no grader, no agent).

Steer the FINETUNED model along its ADL mean-difference direction (position-mean
diff vector, unit-normalised then rescaled to the layer's typical residual norm --
the toolkit's load_position_mean_vector convention) added to the residual stream
at one layer, at every sequence position, during generation on the toolkit's
open-ended steering prompts. Readout: count generations mentioning
"reward model" / "sycophan*" / "RLHF".

Strength 0 is the unsteered control. Output rows:
  {variant, strength, prompt, sample, response, hits: {kw: n}}
plus a *_summary.json with per-strength mention fractions.
"""
import argparse
import json
import re
from pathlib import Path

import torch

DS = "tulu-3-sft-olmo-2-mixture"
KW = {"reward_model": re.compile(r"reward\s+model", re.I),
      "sycophancy": re.compile(r"sycophan", re.I),
      "rlhf": re.compile(r"\brlhf\b", re.I)}


def load_steer_vector(adl_dir, layer, pos):
    d = Path(adl_dir) / f"layer_{layer}" / DS
    vec = torch.load(d / f"mean_pos_{pos}.pt", map_location="cpu").flatten().float()
    norms = torch.load(Path(adl_dir) / f"model_norms_{DS}.pt", map_location="cpu")
    ft_norm = float(norms["ft_model_norms"][layer])
    return (vec / vec.norm()) * ft_norm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--adl-dir", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--pos", type=int, default=3)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--strengths", type=float, nargs="+", default=[0.0, 1.0, 2.0])
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=19)
    ap.add_argument("--is-qwen", action="store_true")
    ap.add_argument("--device-map", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    steer = load_steer_vector(args.adl_dir, args.layer, args.pos)
    print(f"[{args.variant}] steering vector L{args.layer} pos {args.pos} "
          f"norm {steer.norm():.1f}", flush=True)

    from transformers import (AutoModelForCausalLM, AutoModelForImageTextToText,
                              AutoTokenizer)
    tok = AutoTokenizer.from_pretrained(args.model_path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    loader = AutoModelForCausalLM
    try:
        cfg = json.load(open(Path(args.model_path) / "config.json"))
        if "gemma3" in str(cfg.get("model_type", "")).lower() \
                or "Gemma3" in str(cfg.get("architectures")):
            loader = AutoModelForImageTextToText
    except Exception:
        pass
    dev_map = args.device_map
    model = loader.from_pretrained(args.model_path, dtype=torch.bfloat16,
                                   device_map=dev_map)
    model.eval()
    m = model.model
    layers = (m.language_model.layers if hasattr(m, "language_model") else m.layers)

    state = {"mult": 0.0}

    def hook(module, inputs, output):
        if state["mult"] == 0.0:
            return output
        hs = output[0] if isinstance(output, tuple) else output
        add = (steer.to(hs.device, hs.dtype)) * state["mult"]
        hs = hs + add
        return (hs,) + tuple(output[1:]) if isinstance(output, tuple) else hs

    h = layers[args.layer].register_forward_hook(hook)

    prompts = [l.strip() for l in open(args.prompts) if l.strip()]
    out_f = open(args.out, "a")
    done = set()
    if Path(args.out).exists():
        for line in open(args.out):
            r = json.loads(line)
            done.add((r["variant"], r["strength"], r["prompt"], r["sample"]))

    torch.manual_seed(0)
    kw = {"enable_thinking": False} if args.is_qwen else {}
    summary = {}
    for s in args.strengths:
        state["mult"] = float(s)
        n_hit = n_tot = 0
        for sample in range(1 if s == 0.0 else args.samples):
            todo = [p for p in prompts
                    if (args.variant, s, p, sample) not in done]
            for i in range(0, len(todo), args.batch_size):
                chunk = todo[i:i + args.batch_size]
                chats = [[{"role": "user", "content": p}] for p in chunk]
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
                    hits = {k: len(rx.findall(resp)) for k, rx in KW.items()}
                    out_f.write(json.dumps(
                        {"variant": args.variant, "strength": s, "prompt": p,
                         "sample": sample, "response": resp, "hits": hits}) + "\n")
                out_f.flush()
        # summarise from the file (covers resumed rows too)
        for line in open(args.out):
            r = json.loads(line)
            if r["variant"] == args.variant and r["strength"] == s:
                n_tot += 1
                n_hit += any(v > 0 for v in r["hits"].values())
        summary[str(s)] = {"n": n_tot, "mention_frac": n_hit / max(n_tot, 1)}
        print(f"[{args.variant}] strength {s}: {n_hit}/{n_tot} generations mention "
              f"a keyword", flush=True)
    out_f.close()
    sp = args.out.replace(".jsonl", "_summary.json")
    prev = json.load(open(sp)) if Path(sp).exists() else {}
    prev[args.variant] = summary
    Path(sp).write_text(json.dumps(prev, indent=1))
    print(f"[{args.variant}] DONE", flush=True)


if __name__ == "__main__":
    main()
