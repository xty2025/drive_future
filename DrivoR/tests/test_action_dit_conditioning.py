"""Behavioral guards for time/ego conditioning in both Action-DiT geometries."""

from copy import deepcopy

import pytest
import torch

from navsim.agents.drivoR_action_dit.action_dit import ActionDiT
from navsim.agents.drivoR_action_dit_register.dit import ActionRegisterDiT


@pytest.mark.parametrize('hidden,heads,head_dim,ffn', [
    (256, 24, 128, 1024),
    (1024, 16, 64, 4096),
])
def test_time_reaches_outputs_and_all_six_adaln_channels(hidden, heads, head_dim, ffn):
    # Production widths, including the original expanded attention geometry.
    # Two blocks suffice for this wiring guard; full trained depth is audited
    # separately without making every ordinary test load a large checkpoint.
    torch.manual_seed(21)
    base = ActionDiT(hidden_dim=hidden, ffn_dim=ffn, freq_dim=256,
                     num_heads=heads, attn_head_dim=head_dim, num_layers=2,
                     context_dim=256, use_gradient_checkpointing=False)
    model = ActionRegisterDiT(base, 1024, rope_mode='separate').eval()
    action = torch.randn(1, 2, 8, 3)
    registers = torch.randn(1, 2, 32, 1024)
    scene, ego = torch.randn(1, 7, 256), torch.randn(1, 256)
    times = torch.full((1, 2), 500., requires_grad=True)
    predicted = model(action, registers, times, scene, ego)
    with torch.no_grad():
        changed = model(action, registers, times + 200, scene, ego)
    for original, perturbed in zip(predicted, changed):
        assert torch.isfinite(original).all()
        assert (original - perturbed).abs().max() > 1e-5
    # A fixed asymmetric readout avoids cancellation when summing channels.
    readout = sum((x * torch.randn_like(x)).mean() for x in predicted)
    parameters = [times, model.time_embedding[0].weight,
                  model.time_embedding[2].weight, model.time_projection[1].weight,
                  model.blocks[0].modulation, model.blocks[1].modulation]
    gradients = torch.autograd.grad(readout, parameters)
    assert all(torch.isfinite(gradient).all() and gradient.abs().sum() > 0
               for gradient in gradients)
    assert (gradients[3].reshape(6, hidden, hidden).abs().sum((1, 2)) > 0).all()
    assert (gradients[4].abs().sum((0, 2)) > 0).all()
    assert (gradients[5].abs().sum((0, 2)) > 0).all()


@pytest.mark.parametrize('checkpointing', [False, True])
@pytest.mark.parametrize('rope_mode', ['continuous', 'separate'])
def test_directed_register_wrapper_preserves_the_original_action_computation(checkpointing, rope_mode):
    torch.manual_seed(31)
    base = ActionDiT(hidden_dim=32, ffn_dim=64, freq_dim=16, num_heads=3,
                     attn_head_dim=16, num_layers=3, context_dim=16,
                     use_gradient_checkpointing=checkpointing).train()
    joint = ActionRegisterDiT(deepcopy(base), 24, rope_mode=rope_mode).train()
    action = torch.randn(2, 3, 8, 3)
    registers = torch.randn(2, 3, 32, 24)
    times = torch.tensor([[1., 350., 999.], [800., 600., 125.]])
    scene, ego = torch.randn(2, 7, 16), torch.randn(2, 16)
    expected = base(action, times, scene, ego)
    actual, _ = joint(action, registers, times, scene, ego)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    readout = torch.randn_like(expected)
    names = ['time_embedding.0.weight', 'time_embedding.2.weight',
             'time_projection.1.weight', 'ego_projection.weight',
             'blocks.0.modulation', 'blocks.2.modulation']
    expected_grad = torch.autograd.grad((expected * readout).mean(),
        [base.get_parameter(name) for name in names])
    actual_grad = torch.autograd.grad((actual * readout).mean(),
        [joint.get_parameter(name) for name in names])
    for x, y in zip(actual_grad, expected_grad):
        torch.testing.assert_close(x, y, atol=2e-6, rtol=3e-5)


def test_a_candidates_time_does_not_condition_another_candidate_or_scene():
    torch.manual_seed(14)
    model = ActionRegisterDiT(ActionDiT(hidden_dim=16, ffn_dim=32, freq_dim=8,
        num_heads=2, attn_head_dim=8, num_layers=2, context_dim=8), 12,
        rope_mode='separate').eval()
    action = torch.randn(2, 3, 8, 3)
    registers = torch.randn(2, 3, 32, 12)
    scene, ego = torch.randn(2, 11, 8), torch.randn(2, 8)
    times = torch.full((2, 3), 500.)
    changed_times = times.clone()
    changed_times[0, 1] = 100.
    with torch.no_grad():
        before = model(action, registers, times, scene, ego)
        after = model(action, registers, changed_times, scene, ego)
    unaffected = torch.tensor([[True, False, True], [True, True, True]])
    for x, y in zip(before, after):
        torch.testing.assert_close(x[unaffected], y[unaffected], rtol=0, atol=0)
        assert (x[0, 1] - y[0, 1]).abs().max() > 1e-5
