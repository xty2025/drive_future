"""Behavioral checks for branch-local rotary positions and the unchanged mask."""
from copy import deepcopy

import pytest
import torch

from navsim.agents.drivoR_action_dit.action_dit import ActionDiT, SelfAttention
from navsim.agents.drivoR_action_dit_register import dit as module


def reference_rotation(value, heads, positions):
    n, length, width = value.shape
    dim = width // heads
    pairs = value.double().reshape(n, length, heads, dim // 2, 2)
    angle = positions.double()[:, None] * 10000 ** (-torch.arange(0, dim, 2).double() / dim)
    c, s = angle.cos()[None, :, None], angle.sin()[None, :, None]
    u, v = pairs.unbind(-1)
    return torch.stack((u*c-v*s, u*s+v*c), -1).reshape(n, length, heads, dim).transpose(1, 2).to(value.dtype)


@pytest.mark.parametrize('registers', [32, 128])
def test_qk_use_separate_positions_in_one_joint_attention(monkeypatch, registers):
    torch.manual_seed(41)
    attention = SelfAttention(8, 2, 4, 1e-6)
    x = torch.randn(1, 64, 8 + registers, 8)
    mask = torch.ones(8 + registers, 8 + registers, dtype=torch.bool)
    mask[:8, 8:] = False
    calls = []
    original = module.F.scaled_dot_product_attention

    def capture(q, k, v, *, attn_mask):
        calls.append((q, k, v, attn_mask))
        return original(q, k, v, attn_mask=attn_mask)

    monkeypatch.setattr(module.F, 'scaled_dot_product_attention', capture)
    module.directed_self_attention(attention, x, mask, rope_split=8)
    assert len(calls) == 1
    q, k, v, actual_mask = calls[0]
    flat = x.flatten(0, 1)
    positions = torch.cat((torch.arange(8), torch.arange(registers)))
    torch.testing.assert_close(q, reference_rotation(attention.norm_q(attention.q(flat)), 2, positions), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(k, reference_rotation(attention.norm_k(attention.k(flat)), 2, positions), atol=1e-6, rtol=1e-6)
    expected_v = attention.v(flat).reshape(64, 8 + registers, 2, 4).transpose(1, 2)
    torch.testing.assert_close(v, expected_v, rtol=0, atol=0)
    assert torch.equal(actual_mask, mask)


@pytest.mark.parametrize('checkpointing', [False, True])
def test_reset_preserves_action_direction_and_legacy_state(checkpointing):
    torch.manual_seed(13)
    base = ActionDiT(hidden_dim=8, ffn_dim=16, freq_dim=8, num_heads=2,
                    attn_head_dim=4, num_layers=2, use_gradient_checkpointing=checkpointing)
    original = module.ActionRegisterDiT(deepcopy(base), 6).train()
    explicit = module.ActionRegisterDiT(deepcopy(base), 6, rope_mode='continuous').train()
    reset = module.ActionRegisterDiT(deepcopy(base), 6, rope_mode='separate').train()
    explicit.load_state_dict(original.state_dict(), strict=True)
    reset.load_state_dict(original.state_dict(), strict=True)
    assert set(reset.state_dict()) == set(original.state_dict())
    assert torch.equal(reset.attention_mask, original.attention_mask)
    assert original.rope_split is None and reset.rope_split == 8
    action = torch.randn(1, 4, 8, 3, requires_grad=True)
    registers = torch.randn(1, 4, 32, 6, requires_grad=True)
    context = (torch.full((1, 4), 350.), torch.randn(1, 7, 8), torch.randn(1, 8))
    old_a, old_r = original(action, registers, *context)
    exp_a, exp_r = explicit(action, registers, *context)
    torch.testing.assert_close(old_a, exp_a, rtol=0, atol=0)
    torch.testing.assert_close(old_r, exp_r, rtol=0, atol=0)
    new_a, new_r = reset(action, registers, *context)
    torch.testing.assert_close(new_a, old_a, rtol=1e-5, atol=1e-6)
    assert (new_r - old_r).abs().max() > 1e-6
    r_to_a, = torch.autograd.grad(new_a.square().sum(), registers, retain_graph=True)
    a_to_r, = torch.autograd.grad(new_r.square().sum(), action, retain_graph=True)
    assert not r_to_a.any() and a_to_r.abs().sum() > 0
    (new_a.square().mean() + new_r.square().mean()).backward()
    assert reset.future_time_embedding.grad is not None
    assert reset.register_slot_embedding.grad is not None
    assert torch.isfinite(reset.blocks[0].self_attn.q.weight.grad).all()
