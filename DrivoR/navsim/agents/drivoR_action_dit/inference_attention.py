"""Optional inference attention; keep training and checkpoint shapes unchanged."""
import torch
from torch.nn import functional as F

MODES = ('default', 'cached_rope', 'packed_qkv', 'bf16')


def inference_mode(attention):
    if attention.training or torch.is_grad_enabled():
        return 'default'
    return getattr(attention, 'inference_attention', 'default')


def _cache(attention):
    # Loading another checkpoint, optimizer updates, and device/dtype moves
    # invalidate detached projections. No cached tensor enters state_dict.
    try:
        signature = tuple((id(p), p.data_ptr(), p._version, p.device, p.dtype)
                          for p in attention.parameters())
    except RuntimeError:
        return {}
    if getattr(attention, '_inference_cache_signature', None) != signature:
        attention._inference_cache_signature = signature
        attention._inference_attention_cache = {}
    return attention._inference_attention_cache


def rotary(attention, x, *, offset=0, positions=None, cache=None):
    batch, length, width = x.shape
    head_dim = width // attention.num_heads
    if cache is None:
        cache = _cache(attention)
    try:
        position_key = None if positions is None else (id(positions), positions._version)
    except RuntimeError:
        # Inference tensors have no version counter, so do not cache positions
        # which could be mutated without invalidating their rotations.
        cache = {}
        position_key = None
    key = ('rotary', x.device, length, head_dim, offset, position_key)
    if key not in cache:
        frequency = 1. / (10000 ** (torch.arange(0, head_dim, 2, device=x.device,
                                                dtype=torch.float64) / head_dim))
        coordinates = (torch.arange(length, device=x.device) if positions is None
                       else torch.as_tensor(positions, device=x.device)) + offset
        if coordinates.ndim != 1 or len(coordinates) != length:
            raise ValueError('RoPE positions must have one coordinate per token')
        angles = torch.outer(coordinates, frequency)
        cache[key] = (torch.polar(torch.ones_like(angles), angles)[None, :, None], positions)
    rotations, _ = cache[key]
    value = torch.view_as_complex(x.double().reshape(batch, length, attention.num_heads,
                                                    head_dim // 2, 2))
    return torch.view_as_real(value * rotations).reshape_as(x).to(x.dtype)


def _linear(attention, name, x, dtype, cache=None):
    layer = getattr(attention, name)
    if layer.weight.dtype == dtype:
        return layer(x)
    if cache is None:
        cache = _cache(attention)
    key = ('linear', name, dtype)
    if key not in cache:
        cache[key] = (layer.weight.detach().to(dtype),
                      None if layer.bias is None else layer.bias.detach().to(dtype))
    return F.linear(x.to(dtype), *cache[key])


def self_attention(attention, x, mask=None, rope_split=None, use_rope=True, rope_positions=None):
    mode = inference_mode(attention)
    if mode == 'default':
        raise ValueError('Optional attention must only run in eval without gradients')
    b, candidates, tokens, dim = x.shape
    dtype = torch.bfloat16 if mode == 'bf16' else x.dtype
    flat = x.reshape(b * candidates, tokens, dim).to(dtype)
    cache = _cache(attention)
    if mode == 'cached_rope':
        q = attention.norm_q(attention.q(flat))
        k = attention.norm_k(attention.k(flat))
        value = None
    else:
        key = ('qkv', dtype)
        if key not in cache:
            layers = (attention.q, attention.k, attention.v)
            weight = torch.cat([layer.weight.detach() for layer in layers]).to(dtype)
            bias = torch.cat([layer.bias.detach() for layer in layers]).to(dtype)
            cache[key] = weight, bias
        q, k, value = F.linear(flat, *cache[key]).chunk(3, dim=-1)
        q, k = attention.norm_q(q), attention.norm_k(k)
    if use_rope:
        if rope_positions is not None:
            q = rotary(attention, q, positions=rope_positions, cache=cache)
            k = rotary(attention, k, positions=rope_positions, cache=cache)
        elif rope_split is None:
            q, k = rotary(attention, q, cache=cache), rotary(attention, k, cache=cache)
        else:
            q = torch.cat((rotary(attention, q[:, :rope_split], cache=cache),
                           rotary(attention, q[:, rope_split:], cache=cache)), dim=1)
            k = torch.cat((rotary(attention, k[:, :rope_split], cache=cache),
                           rotary(attention, k[:, rope_split:], cache=cache)), dim=1)
    if value is None:
        value = attention.v(flat)
    def split(tensor):
        return tensor.reshape(b * candidates, tokens, attention.num_heads,
                              attention.attn_head_dim).transpose(1, 2)
    value = F.scaled_dot_product_attention(split(q), split(k), split(value), attn_mask=mask)
    value = value.transpose(1, 2).reshape(b, candidates, tokens, -1)
    return _linear(attention, 'o', value, dtype, cache).to(x.dtype)


def cross_attention(attention, x, scene, projected_kv=None):
    if inference_mode(attention) != 'bf16':
        raise ValueError('Optional cross attention requires bf16 inference mode')
    b, candidates, tokens, _ = x.shape
    dtype = torch.bfloat16
    cache = _cache(attention)
    q = attention.norm_q(_linear(attention, 'q', x, dtype, cache))
    q = q.reshape(b, candidates * tokens, attention.num_heads,
                  attention.attn_head_dim).transpose(1, 2)
    k, v = attention.project_kv(scene) if projected_kv is None else projected_kv
    # The scene K/V are still shared across candidates and cached once per
    # scene; casting them does not create candidate copies.
    if k.dtype != dtype or v.dtype != dtype:
        raise ValueError('BF16 attention requires a BF16 visual K/V cache')
    value = F.scaled_dot_product_attention(q, k, v)
    value = value.transpose(1, 2).reshape(b, candidates, tokens, -1)
    return _linear(attention, 'o', value, dtype, cache).to(x.dtype)
