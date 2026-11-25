"""Inference acceleration must preserve mask direction and checkpoint layout."""
import copy
import pytest
import torch
from navsim.agents.drivoR_action_dit.action_dit import SelfAttention, SharedSceneCrossAttention, apply_rope
from navsim.agents.drivoR_action_dit.inference_attention import rotary
from navsim.agents.drivoR_action_dit_register.dit import directed_self_attention


def attention(mode):
    torch.manual_seed(2)
    return SelfAttention(16, 2, 8, 1e-6, inference_attention=mode)


def test_cached_rotations_keep_exact_values_and_track_changed_positions():
    owner = attention('cached_rope').eval()
    value = torch.randn(2, 6, 16)
    positions = torch.arange(6)
    with torch.no_grad():
        for offset in (0, 3):
            assert torch.equal(rotary(owner, value, offset=offset), apply_rope(value, 2, offset=offset))
        assert torch.equal(rotary(owner, value, positions=positions), apply_rope(value, 2, positions=positions))
        positions.add_(2)
        assert torch.equal(rotary(owner, value, positions=positions), apply_rope(value, 2, positions=positions))


@pytest.mark.parametrize('mode', ['cached_rope', 'packed_qkv', 'bf16'])
def test_accelerated_attention_cannot_read_masked_future_or_other_candidates(mode):
    owner = attention(mode).eval()
    value = torch.randn(1, 2, 6, 16)
    mask = torch.ones(6, 6, dtype=torch.bool)
    mask[:2, 2:] = False  # SDPA True means allowed.
    altered = value.clone()
    altered[:, 0, 2:] += 1000
    altered[:, 1] *= -1000
    with torch.no_grad():
        baseline = directed_self_attention(owner, value, mask)
        changed = directed_self_attention(owner, altered, mask)
    assert torch.equal(baseline[:, 0, :2], changed[:, 0, :2])
    assert torch.isfinite(changed).all()


def test_training_and_grad_enabled_eval_keep_the_original_fp32_path():
    base, fast = attention('default'), attention('bf16')
    value = torch.randn(1, 2, 6, 16, requires_grad=True)
    assert torch.equal(base(value), fast(value))
    base.eval(); fast.eval()
    assert torch.equal(base(value), fast(value))
    fast(value).sum().backward()
    assert value.grad is not None and fast.q.weight.grad is not None


def test_packed_projection_cache_invalidates_after_checkpoint_restore():
    owner = attention('packed_qkv').eval()
    value = torch.randn(1, 2, 6, 16)
    before = set(owner.state_dict())
    with torch.no_grad():
        first = owner(value)
        state = {key: tensor.clone() for key, tensor in owner.state_dict().items()}
        state['q.weight'].add_(0.5)
        owner.load_state_dict(state, strict=True)
        restored = owner(value)
        reference = attention('default').eval()
        reference.load_state_dict(state, strict=True)
        torch.testing.assert_close(restored, reference(value), rtol=1e-5, atol=1e-6)
    assert not torch.equal(first, restored)
    assert set(owner.state_dict()) == before


def test_bf16_cross_attention_shares_visual_keys_and_returns_fp32():
    owner = SharedSceneCrossAttention(16, 2, 8, 1e-6, inference_attention='bf16').eval()
    value, scene = torch.randn(1, 2, 6, 16), torch.randn(1, 4, 16)
    with torch.no_grad():
        context = owner.project_kv(scene)
        assert all(t.dtype == torch.bfloat16 for t in context)
        assert context[0].shape == (1, 2, 4, 8)
        result = owner(value, scene, context)
        alone = owner(value[:, :1], scene, context)
    assert result.dtype == torch.float32
    torch.testing.assert_close(result[:, :1], alone, rtol=0, atol=0)
