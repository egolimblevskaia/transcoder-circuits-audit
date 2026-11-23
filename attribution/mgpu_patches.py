"""Monkeypatches that make circuit-tracer attribution work on a SHARDED model
(device_map='balanced' + per-layer transcoders), without modifying the package.

Vanilla circuit-tracer assumes the whole model lives on one device. Under
sharding five spots break:

  1. NNSightReplacementModel.setup_attribution:
     torch.cat over per-layer MLP caches that live on different devices.
     -> gather each layer's tensor to the canonical device inside the trace.
  2. TranscoderSet.compute_attribution_components:
     iterates per-layer transcoders (each on its layer's device) over a single
     gathered tensor. -> hop input to the transcoder's device per layer, move
     results back to the canonical device.
  3. AttributionContext.compute_batch / compute_score / gradient injection:
     the batch buffer, gradients (per-layer devices), decoder/error/token
     vectors (canonical) and injected values (unembed device) all meet.
     -> buffer on canonical device; move grads/indices/values where used.
  4. AttributionTargets._compute_logit_vecs:
     logits and the unembedding matrix sit on different shards.
     -> index each on its own device.
  5. compute_partial_influences (influence propagation):
     copies the full edge matrix onto the default GPU, which can run out of
     memory next to a model shard. -> run it on the GPU with the most free
     memory, else on CPU (rebound in circuit_tracer.attribution.attribute too).

Apply with:  import mgpu_patches; mgpu_patches.apply()
Device moves are no-ops on a single GPU, but we only apply under --multi-gpu.
"""

import weakref

import numpy as np
import torch
from einops import einsum
from nnsight import save

from circuit_tracer.attribution.context_nnsight import AttributionContext
from circuit_tracer.attribution.targets import AttributionTargets
from circuit_tracer.replacement_model.replacement_model_nnsight import NNSightReplacementModel
from circuit_tracer.transcoder.single_layer_transcoder import TranscoderSet


# ---------------------------------------------------------------------------
# 1. setup_attribution — gather per-layer caches to the canonical device
# ---------------------------------------------------------------------------

@torch.no_grad()
def _setup_attribution_mgpu(self, inputs):
    if isinstance(inputs, str):
        tokens = self.ensure_tokenized(inputs)
    else:
        tokens = inputs.squeeze()
    assert isinstance(tokens, torch.Tensor), "Tokens must be a tensor"
    assert tokens.ndim == 1, "Tokens must be a 1D tensor"

    dev = self.device  # canonical device (embed side)
    transcoders = self.transcoders

    with self.trace(tokens):
        mlp_in_cache, mlp_out_cache = [], []
        for feature_input_loc, feature_output_loc in zip(
            self.feature_input_locs, self.feature_output_locs
        ):
            mlp_in_cache.append(feature_input_loc.output.to(dev))
            y = feature_output_loc.output
            if y.ndim == 2:
                y = y.unsqueeze(0)
            mlp_out_cache.append(y.to(dev))

        mlp_in_cache = save(torch.cat(mlp_in_cache, dim=0))
        mlp_out_cache = save(torch.cat(mlp_out_cache, dim=0))
        logits = save(self.output.logits)

    attribution_data = transcoders.compute_attribution_components(
        mlp_in_cache, self.zero_positions
    )

    error_vectors = mlp_out_cache - attribution_data["reconstruction"]
    error_vectors[:, self.zero_positions] = 0
    token_vectors = self.embed_weight[tokens].detach()

    return AttributionContext(
        activation_matrix=attribution_data["activation_matrix"],
        logits=logits,
        error_vectors=error_vectors,
        token_vectors=token_vectors,
        decoder_vecs=attribution_data["decoder_vecs"],
        encoder_vecs=attribution_data["encoder_vecs"],
        encoder_to_decoder_map=attribution_data["encoder_to_decoder_map"],
        decoder_locations=attribution_data["decoder_locations"],
    )


# ---------------------------------------------------------------------------
# 2. compute_attribution_components — per-layer device hops
# ---------------------------------------------------------------------------

def _compute_attribution_components_mgpu(self, mlp_inputs, zero_positions=slice(0, 1)):
    device = mlp_inputs.device

    reconstruction = torch.zeros_like(mlp_inputs)
    encoder_vectors, decoder_vectors, sparse_acts_list = [], [], []

    for layer, transcoder in enumerate(self.transcoders):
        tdev = transcoder.W_enc.device
        x = mlp_inputs[layer].to(tdev)
        sparse_acts, active_encoders = transcoder.encode_sparse(
            x, zero_positions=zero_positions
        )
        rec, active_decoders = transcoder.decode_sparse(sparse_acts, x)
        reconstruction[layer] = rec.to(device)
        encoder_vectors.append(active_encoders.to(device))
        decoder_vectors.append(active_decoders.to(device))
        sparse_acts_list.append(sparse_acts.to(device))

    activation_matrix = torch.stack(sparse_acts_list).coalesce()
    encoder_to_decoder_map = torch.arange(activation_matrix._nnz(), device=device)

    return {
        "activation_matrix": activation_matrix,
        "reconstruction": reconstruction,
        "encoder_vecs": torch.cat(encoder_vectors, dim=0),
        "decoder_vecs": torch.cat(decoder_vectors, dim=0),
        "encoder_to_decoder_map": encoder_to_decoder_map,
        "decoder_locations": activation_matrix.indices()[:2],
    }


# ---------------------------------------------------------------------------
# 3. AttributionContext — device-safe scoring and batch computation
# ---------------------------------------------------------------------------

def _compute_score_mgpu(self, grads, output_vecs, write_index, read_index=np.s_[:]):
    proxy = weakref.proxy(self)
    g = grads.to(output_vecs.device, output_vecs.dtype)
    contrib = einsum(
        g[read_index], output_vecs,
        "batch position d_model, position d_model -> position batch",
    )
    proxy._batch_buffer[write_index] += contrib.to(proxy._batch_buffer.device)


def _compute_batch_mgpu(self, layers, positions, inject_values, retain_graph=True):
    canon = self.decoder_vecs.device  # canonical device for scoring buffers
    batch_size = self._resid_activations[0].shape[0]
    self._batch_buffer = torch.zeros(
        self._row_size, batch_size, dtype=inject_values.dtype, device=canon,
    )

    batch_idx = torch.arange(len(layers), device=layers.device)

    def _inject(grad_point, *, batch_indices, pos_indices, values):
        grads_out = grad_point.grad.clone()
        gdev = grads_out.device
        grads_out.index_put_(
            (batch_indices.to(gdev), pos_indices.to(gdev)),
            values.to(device=gdev, dtype=grads_out.dtype),
        )
        grad_point.grad = grads_out

    layers_in_batch = sorted(layers.unique().tolist(), reverse=True)
    last_layer = max(layers_in_batch)

    with self._resid_activations[last_layer].backward(
        gradient=torch.zeros_like(self._resid_activations[last_layer]),
        retain_graph=retain_graph,
    ):
        for layer in reversed(range(last_layer + 1)):
            if layer != last_layer:
                grad = self._feature_output_activations[layer + 1].grad.clone()
                self.compute_feature_attributions(layer, grad)
                self.compute_error_attributions(layer, grad)

            mask = layers == layer
            if mask.any():
                _inject(
                    grad_point=self._resid_activations[layer],
                    batch_indices=batch_idx[mask],
                    pos_indices=positions[mask],
                    values=inject_values[mask],
                )

        self.compute_token_attributions(self._feature_output_activations[0].grad)

    buf, self._batch_buffer = self._batch_buffer, None
    return buf.T[: len(layers)]


# ---------------------------------------------------------------------------
# 4. AttributionTargets._compute_logit_vecs — logits and unembed_proj live on
#    different shards; index each tensor with indices on ITS device.
# ---------------------------------------------------------------------------

@staticmethod
def _compute_logit_vecs_mgpu(indices, logits, unembed_proj):
    probs = torch.softmax(logits, dim=-1)
    selected_probs = probs[indices.to(logits.device)]

    idx_u = indices.to(unembed_proj.device)
    d_vocab = logits.shape[0]
    if unembed_proj.shape[0] == d_vocab:
        cols = unembed_proj[idx_u]                      # (k, d_model)
        demean = unembed_proj.mean(dim=0, keepdim=True)
        demeaned_vecs = cols - demean
    else:
        cols = unembed_proj[:, idx_u]                   # (d_model, k)
        demean = unembed_proj.mean(dim=-1, keepdim=True)
        demeaned_vecs = (cols - demean).T

    return indices, selected_probs, demeaned_vecs


# ---------------------------------------------------------------------------
# 5. compute_partial_influences — copies the (rows x total_nodes) edge matrix
#    onto the default GPU. With very wide transcoders (qwen: ~758k nodes) that
#    is 13-25 GB and OOMs a 40GB card that also holds a model shard. Route it
#    to whichever GPU actually has room, else fall back to CPU.
# ---------------------------------------------------------------------------

from circuit_tracer.graph import compute_partial_influences as _orig_cpi


def _compute_partial_influences_mgpu(edge_matrix, logit_p, row_to_node_index,
                                     max_iter=128, device=None):
    need = edge_matrix.numel() * 4 + 2 * edge_matrix.shape[1] * 4  # matrix + vectors
    margin = 3e9
    dev = "cpu"
    best_free = 0
    for i in range(torch.cuda.device_count()):
        free, _total = torch.cuda.mem_get_info(i)
        if free > best_free:
            best_free, dev_i = free, i
    if best_free > need + margin:
        dev = f"cuda:{dev_i}"
    return _orig_cpi(edge_matrix, logit_p, row_to_node_index,
                     max_iter=max_iter, device=dev)


def apply():
    """Install the shard-safe overrides (idempotent)."""
    NNSightReplacementModel.setup_attribution = _setup_attribution_mgpu
    TranscoderSet.compute_attribution_components = _compute_attribution_components_mgpu
    AttributionContext.compute_score = _compute_score_mgpu
    AttributionContext.compute_batch = _compute_batch_mgpu
    AttributionTargets._compute_logit_vecs = _compute_logit_vecs_mgpu
    # Rebind in every module that from-imported it. NOTE: attribute.py does
    # `from circuit_tracer.graph import compute_partial_influences` at import
    # time, so patching circuit_tracer.graph alone never reaches that code path
    # -- the name must be rebound in attribute.py's own namespace as well.
    import importlib

    import circuit_tracer.graph as _graph_mod
    _graph_mod.compute_partial_influences = _compute_partial_influences_mgpu
    for _modname in ("circuit_tracer.attribution.attribute",
                     "circuit_tracer.attribution.attribute_nnsight"):
        try:
            _attr_mod = importlib.import_module(_modname)
            if hasattr(_attr_mod, "compute_partial_influences"):
                _attr_mod.compute_partial_influences = _compute_partial_influences_mgpu
        except Exception:
            pass
    print("[mgpu_patches] shard-safe attribution overrides installed")
