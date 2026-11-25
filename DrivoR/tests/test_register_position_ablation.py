"""Input PE, optional RoPE, and information flow in the four position variants."""
from copy import deepcopy

from omegaconf import OmegaConf
import pytest
import torch

from navsim.agents.drivoR_action_dit import action_dit as action_module
from navsim.agents.drivoR_action_dit_register import dit as module
from test_half_a28_ablations import BASE, LARGE_POSITION_VARIANTS, POSITION_SPECS, compose_agent


@pytest.mark.parametrize('variant', POSITION_SPECS)
def test_only_position_options_differ_from_the_requested_parent(variant):
    parent = ('drivoR_half_a28_dit1024_24l_random' if variant in LARGE_POSITION_VARIANTS
              else BASE + '_register_scorer')
    expected = OmegaConf.to_container(compose_agent(parent).config, resolve=False)
    actual = OmegaConf.to_container(compose_agent('drivoR_half_' + variant).config, resolve=False)
    for cfg in (expected, actual):
        for key in ('token_order', 'attention_mode', 'rope_mode', 'action_pe'):
            cfg['future_register'].pop(key, None)
    assert actual == expected


def make_model(order='action_first', rope='separate', pe='none', checkpointing=True):
    base = action_module.ActionDiT(hidden_dim=16, ffn_dim=32, freq_dim=8,
        num_heads=2, attn_head_dim=8, num_layers=2, context_dim=8,
        use_gradient_checkpointing=checkpointing)
    return module.ActionRegisterDiT(base, 6, token_order=order, rope_mode=rope, action_pe=pe).train()


def inputs(candidates=3):
    return (torch.randn(1, candidates, 8, 3, requires_grad=True),
            torch.randn(1, candidates, 32, 6, requires_grad=True),
            torch.full((1, candidates), 350.), torch.randn(1, 7, 8), torch.randn(1, 8))


@pytest.mark.parametrize('order,rope,pe', [
    ('action_first', 'separate', 'none'),
    ('register_first', 'separate', 'none'),
    ('action_first', 'none', 'learned'),
])
@pytest.mark.parametrize('checkpointing', [False, True])
def test_direction_internal_visibility_and_proposal_isolation(order, rope, pe, checkpointing):
    torch.manual_seed(31)
    model = make_model(order, rope, pe, checkpointing)
    args = inputs()
    action, registers = args[:2]
    a, r = model(*args)
    # Probe one early token, not a sequence-wide loss: later tokens in its own
    # branch must be readable, while other proposal groups stay independent.
    da, dr = torch.autograd.grad(a[0, 0, 0].square().sum(), (action, registers), retain_graph=True)
    assert not dr.any() and not da[:, 1:].any()
    assert da[0, 0, -1].abs().sum() > 0
    ra, rr = torch.autograd.grad(r[0, 0, 0].square().sum(), (action, registers), retain_graph=True)
    assert ra[0, 0].abs().sum() > 0 and rr[0, 0, -1].abs().sum() > 0
    assert not ra[:, 1:].any() and not rr[:, 1:].any()
    with torch.no_grad():
        changed_a, changed_r = model(action, registers + 100 * torch.randn_like(registers), *args[2:])
    torch.testing.assert_close(a, changed_a, rtol=0, atol=0)
    assert (r - changed_r).abs().max() > 1e-4
    (a.square().mean() + r.square().mean()).backward()
    assert torch.isfinite(model.blocks[0].self_attn.q.weight.grad).all()


def test_learned_pe_is_added_once_at_input_and_rope_is_never_called(monkeypatch):
    torch.manual_seed(19)
    model = make_model(rope='none', pe='learned')
    args = inputs()
    captured = []
    model.blocks[0].norm1.register_forward_pre_hook(lambda _module, args: captured.append(args[0].detach().clone()))

    def forbidden(*args, **kwargs):
        raise AssertionError('No Action/Register rotary call is allowed in this variant')

    monkeypatch.setattr(module, 'apply_rope', forbidden)
    monkeypatch.setattr(action_module, 'apply_rope', forbidden)
    a, r = model(*args)
    expected_a = model.action_encoder(args[0]) + model.action_position_embedding[None, None]
    expected_r = model.register_encoder(args[1]) + (
        model.future_time_embedding[:, None] + model.register_slot_embedding[None]
    ).reshape(1, 1, 32, 16)
    torch.testing.assert_close(captured[0][:, :, :8], expected_a)
    torch.testing.assert_close(captured[0][:, :, 8:], expected_r)
    (a.square().mean() + r.square().mean()).backward()  # Also checks checkpoint recomputation.
    for name in ('action_position_embedding', 'future_time_embedding', 'register_slot_embedding'):
        parameter = getattr(model, name)
        assert parameter.grad.abs().sum() > 0 and torch.isfinite(parameter.grad).all()
    assert model.action_position_embedding.shape == (8, 16)


def test_independent_rope_makes_register_first_a_permutation_of_action_first():
    torch.manual_seed(29)
    first = make_model(order='action_first')
    second = make_model(order='register_first')
    second.load_state_dict(first.state_dict(), strict=True)
    args = inputs()
    a, r = first(*args)
    b, s = second(*args)
    assert first.rope_split == 8 and second.rope_split == 32
    torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(r, s, rtol=2e-5, atol=2e-6)
    grad1, = torch.autograd.grad(r.square().mean(), args[0])
    grad2, = torch.autograd.grad(s.square().mean(), args[0])
    torch.testing.assert_close(grad1, grad2, rtol=3e-5, atol=2e-6)


def test_legacy_checkpoint_keys_unchanged_and_new_pe_roundtrips():
    original = make_model(rope='continuous')
    no_rope = make_model(rope='none', pe='learned')
    assert set(no_rope.state_dict()) - set(original.state_dict()) == {'action_position_embedding'}
    assert not (set(original.state_dict()) - set(no_rope.state_dict()))
    restored = deepcopy(no_rope)
    restored.load_state_dict(no_rope.state_dict(), strict=True)
    args = inputs()
    for expected, actual in zip(no_rope(*args), restored(*args)):
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
