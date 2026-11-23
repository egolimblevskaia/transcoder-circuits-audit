"""Model registry and loading shared by the sampling workers, attribution and the FVU experiment.

MODEL_CONFIGS maps a base-model key to its HF weights and transcoder set; load_sharded_nnsight_model
builds a circuit-tracer nnsight ReplacementModel sharded over all visible GPUs; get_activations_nnsight
reads every layer's transcoder activations for a batch.
"""

import os
from pathlib import Path

import torch


MODEL_CONFIGS = {
    # Base models only: features are always sampled through the BASE model's
    # transcoders. To sample a finetuned (merged) checkpoint through the same
    # transcoders, keep the base key and pass --model-path <merged dir>.
    # Gemma-3-4B-it + Gemma Scope 2 transcoders (circuit-tracer loader), single GPU.
    "gemma-3-4b-it-nnsight": {
        "hf_model": "google/gemma-3-4b-it",
        "transcoder_set": "mwhanna/gemma-scope-2-4b-it/transcoder_all/width_16k_l0_small_affine",
        "backend": "nnsight",
        "num_layers": 34,
    },
    "qwen-3-8b-mgpu": {
        "hf_model": "Qwen/Qwen3-8B",
        "transcoder_set": "mwhanna/qwen3-8b-transcoders",
        "backend": "nnsight",
        "multi_gpu": True,
        "num_layers": 36,
    },
    # Qwen3-14B with mwhanna's low-L0 per-layer transcoders (163840 features/layer,
    # 40 layers, ~134 GB bf16) -- the 14B set supported by circuit-tracer.
    "qwen-3-14b-mgpu": {
        "hf_model": "Qwen/Qwen3-14B",
        "transcoder_set": "mwhanna/qwen3-14b-transcoders-lowl0",
        "backend": "nnsight",
        "multi_gpu": True,
        "num_layers": 40,
    },
    # Llama-3.3-70B-Instruct (the bf16 weights the transcoders were trained on) +
    # a local transcoder export (config.yaml + layer_N.safetensors; 80 layers x
    # 65536, JumpReLU). Both locations come from the environment.
    "llama-3.3-70b-mgpu": {
        "hf_model": os.environ.get("LLAMA70B_MODEL_DIR", "meta-llama/Llama-3.3-70B-Instruct"),
        "transcoder_set": os.environ.get("LLAMA70B_TRANSCODER_DIR", "llama70b-transcoders/export"),
        "backend": "nnsight",
        "multi_gpu": True,
        "num_layers": 80,
    },
}


def host_rss_gb() -> float:
    """Current resident set size in GB (Linux)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1e6
    except Exception:
        pass
    return float("nan")


def get_slurm_info():
    worker_id = os.environ.get("SLURM_ARRAY_TASK_ID")
    total_workers = os.environ.get("SLURM_ARRAY_TASK_COUNT")
    job_id = os.environ.get("SLURM_JOB_ID", "local")
    if worker_id is not None:
        worker_id = int(worker_id)
    if total_workers is not None:
        total_workers = int(total_workers)
    return worker_id, total_workers, job_id


def compute_shard_indices(total_samples: int, worker_id: int, total_workers: int):
    chunk_size = (total_samples + total_workers - 1) // total_workers
    start_idx = worker_id * chunk_size
    end_idx = min(start_idx + chunk_size, total_samples)
    return start_idx, end_idx


def _transcoder_module(model):
    ts = model.transcoders
    return ts._module if hasattr(ts, "_module") else ts


def get_activations_nnsight(model, input_ids):
    """Per-layer nnsight extraction, correct for any batch size and single- or
    multi-GPU sharding.

    We do NOT use circuit-tracer's model.get_activations here: its
    `transcoder_acts[self.zero_positions] = 0` (meant to blank the leading BOS/
    turn positions) indexes the *batch* dim when batch>1, zeroing whole samples
    (e.g. gemma-3-it with zero_positions=slice(0,4) and batch<=4 → everything
    zeroed → no activations). Here we zero the SEQUENCE dim per sample, read each
    layer's acts on its own device and move to CPU inside the trace (so sharded
    layers never cross-device stack), then stack on CPU.

    Returns (batch, num_layers, seq, features).
    """
    from nnsight import save

    ts = _transcoder_module(model)
    n = model.cfg.n_layers
    slots = [None] * n
    with torch.inference_mode(), model.trace(input_ids):
        for L in range(n):
            fil = model.get_feature_input_loc(L)
            acts = ts.encode_layer(fil.output, L, apply_activation_function=True).detach()
            if acts.dim() == 3:            # (batch, seq, feat): zero leading SEQ positions
                acts[:, model.zero_positions] = 0
            else:                          # (seq, feat)
                acts[model.zero_positions] = 0
            # Cast to fp16 ON GPU before the transfer: halves the PCIe volume
            # (the throughput bottleneck) and the host cache. Safe: acts are
            # post-ReLU, well within fp16 range, and the sampler stores
            # patterns as fp16 anyway. (fp16 over bf16: numpy has no bf16, and
            # fp16's mantissa is finer for the log-binning.)
            slots[L] = save(acts.to(torch.float16).to("cpu"))
    cache = torch.stack([slots[L] for L in range(n)])  # (n_layers, [batch,] seq, feat)
    if cache.ndim == 3:                    # batch collapsed to 1
        cache = cache.unsqueeze(1)
    return cache.permute(1, 0, 2, 3)


def get_activations_batch(model, input_ids, num_layers, backend="nnsight", multi_gpu=False):
    """Returns (batch, num_layers, seq, features)."""
    return get_activations_nnsight(model, input_ids)


def load_sharded_nnsight_model(model_path, transcoder_set, dtype=torch.bfloat16):
    """Load an nnsight ReplacementModel sharded across all visible GPUs, with
    each layer's transcoder placed on that layer's device. Returns the model.

    device_map='balanced' shards the HF model; transcoders are moved per-layer
    to match.
    """
    from circuit_tracer.replacement_model.replacement_model_nnsight import NNSightReplacementModel
    from circuit_tracer.utils.hf_utils import load_transcoder_from_hub
    from transformers import AutoConfig

    n_gpus = torch.cuda.device_count()
    print(f"Sharding across {n_gpus} GPU(s) via device_map='balanced'")
    if os.path.isdir(transcoder_set):
        # Local transcoder export (config.yaml + layer_N.safetensors) —
        # circuit-tracer's hub loader would try to snapshot_download it,
        # so build the set directly.
        import glob as _glob
        import yaml as _yaml
        from circuit_tracer.transcoder.single_layer_transcoder import load_transcoder_set
        with open(os.path.join(transcoder_set, "config.yaml")) as f:
            _cfg = _yaml.safe_load(f)
        paths = sorted(_glob.glob(os.path.join(transcoder_set, "layer_*.safetensors")))
        transcoder_paths = {
            int(Path(p).stem.split("_")[1]): p for p in paths
        }
        print(f"Loading LOCAL transcoder set: {len(transcoder_paths)} layers "
              f"from {transcoder_set}")
        transcoders = load_transcoder_set(
            transcoder_paths,
            scan=transcoder_set,
            feature_input_hook=_cfg["feature_input_hook"],
            feature_output_hook=_cfg["feature_output_hook"],
            device="cpu",
            dtype=dtype,
            lazy_encoder=False,
            lazy_decoder=True,
        )
    else:
        transcoders, _ = load_transcoder_from_hub(transcoder_set, device="cpu", dtype=dtype)

    model = NNSightReplacementModel.__new__(NNSightReplacementModel)
    config = AutoConfig.from_pretrained(model_path)
    if hasattr(config, "quantization_config"):
        config.quantization_config["dequantize"] = True
    super(NNSightReplacementModel, model).__init__(
        model_path,
        config=config,
        device_map="balanced",
        dispatch=True,
        dtype=dtype,
        attn_implementation="eager",
    )

    # The HF model is now sharded; resolve each layer's device from the map.
    hf = getattr(model, "_model", model)
    dmap = getattr(hf, "hf_device_map", None) or {}

    def _layer_device(L):
        for k, d in dmap.items():
            if k.endswith(f"layers.{L}") or f"layers.{L}." in k:
                return d
        return 0  # fallback to first GPU

    # Place each transcoder on its layer's device BEFORE _configure. The
    # library's _configure does `transcoder_set.to(self.device)` which would
    # collapse ALL transcoders onto one GPU first — that OOMs on smaller cards
    # (qwen's transcoder set is ~48 GB in bf16). We pre-shard them and no-op
    # that single global move.
    n = len(transcoders.transcoders)
    moved = set()
    for L in range(n):
        dev = _layer_device(L)
        transcoders.transcoders[L].to(dev)
        moved.add(str(dev))
    print(f"hf_device_map devices: {sorted(set(str(d) for d in dmap.values()))}")
    print(f"Transcoders distributed across {len(moved)} device(s)")

    orig_to = transcoders.to
    transcoders.to = lambda *a, **k: transcoders  # neutralize the global collapse
    try:
        model._configure_replacement_model(transcoders)
    finally:
        transcoders.to = orig_to
    return model
