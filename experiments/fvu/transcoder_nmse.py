#!/usr/bin/env python3
"""Per-layer transcoder reconstruction error (NMSE / FVU) for one model.

For each layer L: capture the transcoder's input (mlp.hook_in) and target
(mlp.hook_out) on real data, reconstruct via encode->decode, and accumulate
    nmse = sum ||recon - y||^2 / sum ||y||^2
    fvu  = sum ||recon - y||^2 / sum ||y - mean(y)||^2   (fraction of variance
                                                          unexplained)
over non-pad tokens (position 0 / template zero-positions excluded, matching
how the transcoders are used downstream). Appends one JSON line to --out.
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch

from activation_sampling.scripts.run_sampling_worker import load_sharded_nnsight_model
from activation_sampling.chat_templating import render


def decode_features(tc, feats, x):
    """Reconstruction from feature activations, tolerant to API variants.

    input_acts must be passed through: skip transcoders (e.g. an in-house Llama-70B set
    has W_skip) assert on its absence, and circuit-tracer applies the skip as
    `x @ W_skip.T`. Transcoders without a skip ignore the argument, so hub sets
    (e.g. the qwen lowl0 ones) reconstruct exactly as before.
    """
    if hasattr(tc, "decode"):
        return tc.decode(feats, x)
    recon = feats @ tc.W_dec
    if getattr(tc, "b_dec", None) is not None:
        recon = recon + tc.b_dec
    if getattr(tc, "W_skip", None) is not None:
        recon = recon + x @ tc.W_skip.T
    return recon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--transcoder-set", default="mwhanna/qwen3-14b-transcoders-lowl0")
    ap.add_argument("--dataset", default=os.environ.get("SAFETYMIX_DIR", "data/safetymix-v1.1"))
    ap.add_argument("--n-samples", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from datasets import load_from_disk
    from nnsight import save as nn_save

    model = load_sharded_nnsight_model(args.model_path, args.transcoder_set,
                                       dtype=torch.bfloat16)
    model.tokenizer.padding_side = "right"
    n_layers = model.cfg.n_layers
    ts = model.transcoders
    ts_mod = ts._module if hasattr(ts, "_module") else ts

    ds = load_from_disk(args.dataset)
    rng = np.random.default_rng(args.seed)
    rows = rng.choice(len(ds), size=args.n_samples, replace=False)

    # accumulators (float64 on CPU)
    err = np.zeros(n_layers)          # sum ||recon - y||^2
    sq = np.zeros(n_layers)           # sum ||y||^2
    ysum = None                        # sum of y vectors  (n_layers, d)
    ysq_tot = np.zeros(n_layers)      # sum over dims of y^2 (== sq)
    n_tok = 0

    for start in range(0, len(rows), args.batch_size):
        idxs = rows[start:start + args.batch_size]
        texts = [render(ds[int(i)]["messages"], model.tokenizer) for i in idxs]
        toks = model.tokenizer(texts, return_tensors="pt", padding=True,
                               truncation=True, max_length=args.max_length,
                               add_special_tokens=False)
        input_ids = toks["input_ids"].to(model.device)
        seq_lens = toks["attention_mask"].sum(dim=1).tolist()

        xs, ys = [None] * n_layers, [None] * n_layers
        with torch.inference_mode(), model.trace(input_ids):
            for L in range(n_layers):
                fil = model.get_feature_input_loc(L)
                fol = model.get_feature_output_loc(L)
                xs[L] = nn_save(fil.output.detach().to("cpu"))
                ys[L] = nn_save(fol.output.detach().to("cpu"))

        # token mask: real tokens, skipping the zeroed template prefix
        zp = model.zero_positions
        for L in range(n_layers):
            tc = ts_mod.transcoders[L]
            dev = tc.W_enc.device
            x = xs[L].to(dev)
            y = ys[L].to(dev)
            if x.dim() == 2:
                x, y = x.unsqueeze(0), y.unsqueeze(0)
            feats = ts_mod.encode_layer(x, L, apply_activation_function=True)
            recon = decode_features(tc, feats, x)
            for b in range(x.shape[0]):
                sl = int(seq_lens[b])
                keep = torch.ones(sl, dtype=torch.bool)
                keep[zp] = False
                yb = y[b, :sl][keep].to(torch.float64)
                rb = recon[b, :sl][keep].to(torch.float64)
                err[L] += float(((rb - yb) ** 2).sum())
                sq[L] += float((yb ** 2).sum())
                if ysum is None:
                    ysum = np.zeros((n_layers, yb.shape[-1]))
                ysum[L] += yb.sum(dim=0).cpu().numpy()
                if L == 0:
                    n_tok += yb.shape[0]
        del xs, ys
        print(f"  {min(start + args.batch_size, len(rows))}/{len(rows)} samples, "
              f"{n_tok} tokens", flush=True)

    mean_y = ysum / n_tok                              # (n_layers, d)
    var_term = sq - n_tok * (mean_y ** 2).sum(axis=1)  # sum ||y - ybar||^2
    nmse = (err / sq).tolist()
    fvu = (err / var_term).tolist()

    rec = {"label": args.label, "model": args.model_path,
           "transcoders": args.transcoder_set, "n_samples": int(args.n_samples),
           "n_tokens": int(n_tok), "nmse": nmse, "fvu": fvu}
    with open(args.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"{args.label}: mean NMSE={np.mean(nmse):.4f}  mean FVU={np.mean(fvu):.4f}")
    print("WROTE", args.out)


if __name__ == "__main__":
    main()
