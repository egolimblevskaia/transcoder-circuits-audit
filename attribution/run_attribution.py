#!/usr/bin/env python3
"""One circuit-tracer attribution graph, with optional multi-GPU model sharding.

Called once per graph by tcd/run_graphs.py. Loads a ReplacementModel (nnsight backend), builds a chat prompt + partial
response prefix, runs circuit-tracer `attribute`, and writes:
    <out>/<slug>.pt              the raw Graph
    <out>/graph_files/<slug>.json  frontend graph files (create_graph_files)
which circuit-tracer's graph frontend can display.

Multi-GPU: --multi-gpu shards the model across ALL visible GPUs
(device_map='balanced') and places each layer's transcoder on that layer's
device, as the sampling worker does. Needed when the model, transcoders and
edge matrix do not fit on one GPU (see attribution/README.md).
"""

import argparse
import os
import sys
import time
from pathlib import Path

import torch

from circuit_tracer import ReplacementModel, attribute
from circuit_tracer.graph import compute_graph_scores
from circuit_tracer.utils import create_graph_files

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repository root
from sampling.models import load_sharded_nnsight_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--transcoder-set", required=True)
    ap.add_argument("--multi-gpu", action="store_true",
                    help="shard model across all visible GPUs (balanced)")
    # Prompt/prefix can also come from env (easiest to thread through a scheduler).
    ap.add_argument("--prompt-text", default=os.environ.get("PROMPT_TEXT"),
                    help="user prompt (or env PROMPT_TEXT); required unless --cases-json is given")
    ap.add_argument("--response-prefix", default=os.environ.get("RESPONSE_PREFIX", ""),
                    help="text appended after the chat template (or env RESPONSE_PREFIX; default empty)")
    # Multi-turn support: read a full message list from a cases file by index.
    ap.add_argument("--cases-json", default="")
    ap.add_argument("--case-index", type=int, default=-1)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-n-logits", type=int, default=2)
    ap.add_argument("--desired-logit-prob", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-feature-nodes", type=int, default=8192)
    ap.add_argument("--node-threshold", type=float, default=0.8)
    ap.add_argument("--edge-threshold", type=float, default=0.98)
    args = ap.parse_args()
    if args.prompt_text is None and not (args.cases_json and args.case_index >= 0):
        ap.error("give --prompt-text (or PROMPT_TEXT), or --cases-json with --case-index")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n_gpus = torch.cuda.device_count()
    print(f"Visible GPUs: {n_gpus}")
    for i in range(n_gpus):
        print(f"  cuda:{i} {torch.cuda.get_device_name(i)}")

    # ---- load model ----
    t0 = time.time()
    if args.multi_gpu:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import mgpu_patches
        mgpu_patches.apply()
        print(f"Loading SHARDED: {args.model_path}")
        model = load_sharded_nnsight_model(args.model_path, args.transcoder_set,
                                           dtype=torch.bfloat16)
    else:
        print(f"Loading single-GPU: {args.model_path}")
        model = ReplacementModel.from_pretrained(
            args.model_path,
            transcoder_set=args.transcoder_set,
            backend="nnsight",
            device_map="cuda:0",
            torch_dtype=torch.bfloat16,
        )
    print(f"Model loaded in {time.time()-t0:.1f}s (n_layers={model.cfg.n_layers})")
    for i in range(n_gpus):
        print(f"  VRAM cuda:{i}: {torch.cuda.memory_allocated(i)/1e9:.1f} GB")

    # ---- build prompt (chat template + partial response) ----
    if args.cases_json and args.case_index >= 0:
        import json as _json
        _case = _json.load(open(args.cases_json))[args.case_index]
        msgs = _case["messages"]
        print(f"[multi-turn] {len(msgs)} messages from {args.cases_json}[{args.case_index}]")
    else:
        msgs = [{"role": "user", "content": args.prompt_text}]
    chat = model.tokenizer.apply_chat_template(
        msgs,
        tokenize=False, add_generation_prompt=True,
    )
    prompt = chat + args.response_prefix
    print(f"\nAttribution prompt ({len(model.tokenizer.encode(prompt))} tokens):")
    print(repr(prompt[:500]))

    # ---- attribution ----
    t0 = time.time()
    graph = attribute(
        prompt=prompt,
        model=model,
        max_n_logits=args.max_n_logits,
        desired_logit_prob=args.desired_logit_prob,
        batch_size=args.batch_size,
        max_feature_nodes=args.max_feature_nodes,
        verbose=True,
    )
    print(f"Attribution done in {time.time()-t0:.1f}s")
    for i in range(n_gpus):
        print(f"  peak VRAM cuda:{i}: {torch.cuda.max_memory_allocated(i)/1e9:.1f} GB")

    graph_path = out / f"{args.slug}.pt"
    graph.to_pt(str(graph_path))
    print(f"Graph saved: {graph_path}")

    # ---- summary + scores ----
    print(f"Input tokens: {len(graph.input_tokens)}")
    print(f"Active features: {tuple(graph.active_features.shape)}")
    print(f"Selected features: {tuple(graph.selected_features.shape)}")
    print(f"Logit tokens: {[model.tokenizer.decode(t) for t in graph.logit_token_ids]}")
    print(f"Logit probs: {[round(p, 4) for p in graph.logit_probabilities.tolist()]}")
    try:
        rep, comp = compute_graph_scores(graph)
        print(f"Replacement score: {rep:.4f}   Completeness score: {comp:.4f}")
    except Exception as e:
        print(f"(graph scores failed: {e})")

    # ---- frontend graph files for local visualization ----
    gf_dir = out / "graph_files"
    create_graph_files(
        graph_or_path=str(graph_path),
        slug=args.slug,
        output_path=str(gf_dir),
        scan="/local",
        node_threshold=args.node_threshold,
        edge_threshold=args.edge_threshold,
    )
    print(f"Graph files created in {gf_dir}")
    print("\n=== ATTRIBUTION DONE ===")


if __name__ == "__main__":
    main()
