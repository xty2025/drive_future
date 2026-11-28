"""Single-human physical L1 must choose the same proposal for future loss."""

import pytest
import torch
from torch import nn

from navsim.agents.drivoR_action_dit.flow import normalize_trajectory
from navsim.agents.drivoR_action_dit.x_l1 import physical_x_l1_loss
from navsim.agents.drivoR.multi_gt import multi_gt_velocity_loss
from test_action_dit_register import config, make_agent


class FixedPredictions(nn.Module):
    def __init__(self, physical, register_dim):
        super().__init__()
        self.action = nn.Parameter(normalize_trajectory(physical))
        self.registers = nn.Parameter(torch.zeros(1, 2, 32, register_dim))

    def forward(self, *args, **kwargs):
        return self.action, self.registers


@pytest.mark.parametrize('loss_kind,winner', [('l1', 1), ('velocity', 0)])
@pytest.mark.parametrize('register_scorer', [False, True])
def test_single_human_loss_and_register_use_the_same_winner(monkeypatch, loss_kind, winner, register_scorer):
    cfg = config(scorer=register_scorer)
    cfg.multi_gt.enabled = False
    cfg.pseudo_expert = {'enabled': False}
    cfg.long_trajectory_additional_poses = 0
    cfg.proposal_num = 2
    if loss_kind == 'l1':
        cfg.future_register.human_loss_type = 'l1'
    else:
        cfg.future_register.pop('human_loss_type', None)  # Legacy default stays vMSE.
    agent = make_agent(monkeypatch, cfg=cfg)
    model = agent._drivor_model
    poses = torch.zeros(1, 2, 8, 3)
    poses[:, 0, :, 0] = 1.0
    poses[:, 1, :, 2] = 0.5
    model.action_dit = FixedPredictions(poses, model.register_dim)
    monkeypatch.setattr(model.schedule, 'sample_timesteps',
        lambda b, m, device: torch.full((b, m), 500., device=device))
    targets = dict(trajectory=torch.zeros(1, 8, 3),
        human_future_register_images=torch.randint(0, 256, (1, 8, 3, 32, 32), dtype=torch.uint8),
        human_future_register_valid=torch.ones(1, 8, dtype=torch.bool))
    features = dict(image=torch.randn(1, 1, 3, 32, 32), ego_status=torch.randn(1, 4, 11))
    output = model.forward_train(features, targets)
    assert output['_register_matched_indices'].tolist() == [[winner]]
    if loss_kind == 'l1':
        expected = physical_x_l1_loss(model.action_dit.action, targets['trajectory'])
        torch.testing.assert_close(expected, expected.new_tensor(.5), atol=2e-6, rtol=0)
    else:
        expected, _ = multi_gt_velocity_loss(model.action_dit.action,
            normalize_trajectory(targets['trajectory'])[:, None], torch.ones(1, 1, dtype=torch.bool),
            torch.full((1, 2), 500.), model.schedule, matching='nearest')
    torch.testing.assert_close(output['_flow_loss'], expected)
    output['_register_loss'].backward()
    grad = model.action_dit.registers.grad
    assert grad[:, winner].abs().sum() > 0
    assert torch.count_nonzero(grad[:, 1 - winner]) == 0
