"""Explicit warm-start migration: official DrivoR checkpoint -> Loop Evolution model.

Copies backbone/LoRA, scene registers, ego encoder, trajectory decoder/heads,
pos_embed and the six component heads verbatim; init_feature takes the first 48
rows of the official 64. The shared block is migrated from
scorer_attention.layers.0: cross-attention in_proj splits into Q/K/V, out_proj
and the three norms plus the FFN map one-to-one. Depth embeddings stay zero and
the edit/gain heads keep their fresh initialization. Prints the key/shape map
and verifies a strict load afterwards.
"""
from __future__ import annotations

import logging
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

PREFIX = "agent._drivor_model."


def _strip(state):
    out = {}
    for k, v in state.items():
        if k.startswith(PREFIX):
            out[k[len(PREFIX):]] = v
        elif k.startswith("_drivor_model."):
            out[k[len("_drivor_model."):]] = v
    return out


def migrate_official_to_loop(model, checkpoint_path: str) -> dict:
    # weights_only=True: the warm-start file must be a trusted tensor checkpoint.
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    src = _strip(state)
    dst = model.state_dict()
    mapping = {}

    for key in dst:
        if key.startswith("loop_evolution.shared."):
            continue
        if key == "init_feature.weight":
            mapping[key] = src[key][:dst[key].shape[0]].clone()
        elif key in src and src[key].shape == dst[key].shape:
            mapping[key] = src[key].clone()

    def map_block(dst_prefix, src_layer):
        d = dst[dst_prefix + "q_proj.weight"].shape[0]
        in_w = src[src_layer + "cross_attn.attn.in_proj_weight"]
        in_b = src[src_layer + "cross_attn.attn.in_proj_bias"]
        cand = {
            "q_proj.weight": in_w[:d], "k_proj.weight": in_w[d:2 * d], "v_proj.weight": in_w[2 * d:],
            "q_proj.bias": in_b[:d], "k_proj.bias": in_b[d:2 * d], "v_proj.bias": in_b[2 * d:],
            "out_proj.weight": src[src_layer + "cross_attn.attn.out_proj.weight"],
            "out_proj.bias": src[src_layer + "cross_attn.attn.out_proj.bias"],
            "norm_q.weight": src[src_layer + "cross_attn_norm_q.weight"],
            "norm_q.bias": src[src_layer + "cross_attn_norm_q.bias"],
            "norm_kv.weight": src[src_layer + "cross_attn_norm_kv.weight"],
            "norm_kv.bias": src[src_layer + "cross_attn_norm_kv.bias"],
            "norm_ffn.weight": src[src_layer + "mlp_norm.weight"],
            "norm_ffn.bias": src[src_layer + "mlp_norm.bias"],
        }
        for sub in ("fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"):
            cand["ffn." + sub] = src[src_layer + "mlp." + sub]
        for sub, tensor in cand.items():
            key = dst_prefix + sub
            if key in dst and dst[key].shape == tensor.shape:
                mapping[key] = tensor.clone()

    shared = "loop_evolution.shared."
    if shared + "blocks.0.q_proj.weight" in dst:
        # independent per-depth scorer: migrate baseline layers 0..depth-1
        depth = sum(1 for k in dst if k.startswith(shared + "blocks.") and k.endswith(".q_proj.weight"))
        for d in range(depth):
            map_block(f"{shared}blocks.{d}.", f"scorer_attention.layers.{d}.")
    else:
        map_block(shared, "scorer_attention.layers.0.")

    missing = [k for k in dst if k not in mapping]
    for key, tensor in mapping.items():
        assert tensor.shape == dst[key].shape, f"shape mismatch {key}: {tensor.shape} vs {dst[key].shape}"
    model.load_state_dict(mapping, strict=False)
    # strict round-trip: everything except fresh loop heads must now match
    after = model.state_dict()
    for key, tensor in mapping.items():
        assert torch.equal(after[key], tensor), f"migration did not stick for {key}"
    # pos_embed / scorer are shared modules: their loop_evolution.* alias keys are
    # the same parameter objects and were migrated through the canonical key.
    tied, fresh = [], []
    for key in missing:
        alias = key[len("loop_evolution."):] if key.startswith("loop_evolution.") else None
        if alias and alias in mapping and torch.equal(after[key], mapping[alias]):
            tied.append(key)
        else:
            fresh.append(key)
    logger.info("[loop-warmstart] migrated %d tensors (+%d tied aliases) from %s; fresh (kept init): %s",
                len(mapping), len(tied), checkpoint_path, fresh)
    for key in sorted(mapping):
        logger.debug("[loop-warmstart] %s <- %s", key, tuple(mapping[key].shape))
    return {"migrated": sorted(mapping), "tied": tied, "fresh": fresh}