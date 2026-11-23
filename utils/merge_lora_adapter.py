#!/usr/bin/env python3
"""Merge a PEFT LoRA adapter into its base model and save the result.

Usage:
    python utils/merge_lora_adapter.py \
        --base    /path/to/base_or_hf_name \
        --adapter /path/to/adapter_dir_or_hf_name \
        --out     /path/to/merged_model_dir
"""

import argparse
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True,
                    help="Base model dir or HF hub name")
    ap.add_argument("--adapter", required=True,
                    help="PEFT adapter dir or HF hub name")
    ap.add_argument("--out", required=True,
                    help="Output dir for merged model")
    ap.add_argument("--dtype", default="bfloat16",
                    choices=["float16", "bfloat16", "float32"])
    args = ap.parse_args()

    dtype = getattr(torch, args.dtype)

    print(f"Loading base model: {args.base} (dtype={args.dtype})")
    base = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=dtype, low_cpu_mem_usage=True,
    )

    print(f"Loading adapter: {args.adapter}")
    peft_model = PeftModel.from_pretrained(base, args.adapter)

    print("Merging adapter into base...")
    merged = peft_model.merge_and_unload()

    print(f"Saving merged model to: {args.out}")
    merged.save_pretrained(args.out, safe_serialization=True)

    # tokenizer files (chat_template, tokenizer.json, ...): from the adapter if it ships them, else the base
    for src in (args.adapter, args.base):
        try:
            AutoTokenizer.from_pretrained(src).save_pretrained(args.out)
            print(f"Saved tokenizer from {src} to: {args.out}")
            break
        except Exception as e:
            print(f"WARN: no tokenizer from {src} ({e})")

    print("Done.")


if __name__ == "__main__":
    main()
