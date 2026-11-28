"""Clean-feature L1 retains trajectory pairing and valid-GT/frame averaging."""

import torch

from navsim.agents.drivoR_action_dit.flow import ContinuousFlowSchedule
from navsim.agents.drivoR_action_dit_register.losses import matched_register_loss


def test_x_l1_ignores_time_weights_and_only_updates_matched_valid_tokens():
    predicted = torch.tensor([100., 100., 2., 2., -50., -50.]).reshape(1, 3, 2, 1, 1)
    predicted.requires_grad_()
    target = torch.tensor([0., 0., 99., 99., 5., 5.]).reshape(1, 3, 2, 1, 1)
    valid = torch.tensor([[[True, True], [False, False], [True, False]]])
    matched = torch.tensor([[1, -1, 1]])  # Two GTs may select the same proposal.
    schedule = ContinuousFlowSchedule()
    early = torch.tensor([[500., 1., 200.]])
    late = torch.tensor([[500., 999., 200.]])
    first = matched_register_loss(predicted, target, valid, matched, early, schedule, 'x_l1')
    second = matched_register_loss(predicted, target, valid, matched, late, schedule, 'x_l1')
    # GT0: mean(2,2)=2; GT2: only its first frame, |2-5|=3; average GTs=2.5.
    torch.testing.assert_close(first, torch.tensor(2.5))
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    first.backward()
    expected = torch.zeros_like(predicted)
    expected[0, 1, 0, 0, 0] = -.25
    expected[0, 1, 1, 0, 0] = .25
    torch.testing.assert_close(predicted.grad, expected)
