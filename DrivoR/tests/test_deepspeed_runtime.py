"""Graph-count caching must preserve used-parameter and gradient semantics."""

from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from navsim.planning.training.deepspeed_runtime import (
    cache_parameter_count_per_graph,
    enable_deepspeed_gradient_count_cache,
)


class Branch(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.first = nn.Linear(8, 12)
        self.branch = nn.Linear(12, 12)
        self.last = nn.Linear(12, 3)
        self.unused = nn.Linear(5, 5)
        self.mode = mode

    def forward(self, x, use_branch):
        x = self.first(x).tanh()
        if use_branch:
            if self.mode == 'plain':
                x = self.branch(x).tanh()
            else:
                x = checkpoint(lambda value: self.branch(value).tanh(), x,
                               use_reentrant=self.mode == 'reentrant')
        return self.last(x)


@pytest.mark.parametrize('mode', ['plain', 'non_reentrant', 'reentrant'])
def test_count_and_accumulated_gradients_match_on_changing_graphs(mode):
    from deepspeed.runtime.utils import count_used_parameters_in_backward

    torch.manual_seed(9)
    reference = Branch(mode)
    model = deepcopy(reference)
    parameters = list(model.parameters())
    scans, hooks = [], []

    def original(values):
        scans.append(torch._C._current_graph_task_id())
        return count_used_parameters_in_backward(values)

    counter = cache_parameter_count_per_graph(original)

    def inspect_gradient(parameter):
        graph = torch._C._current_graph_task_id()
        expected = count_used_parameters_in_backward(parameters)
        actual = counter(parameters)
        hooks.append((graph, expected))
        assert actual == expected

    handles = [p.register_post_accumulate_grad_hook(inspect_gradient) for p in parameters]
    # Accumulate over new graphs with different participating parameter sets.
    for use_branch in (True, False, True):
        x = torch.randn(4, 8, requires_grad=True)
        y = x.detach().clone().requires_grad_()
        reference(x, use_branch).square().sum().backward()
        model(y, use_branch).square().sum().backward()
        for a, b in zip(reference.parameters(), model.parameters()):
            assert (a.grad is None) == (b.grad is None)
            if a.grad is not None:
                torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
        torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)

    assert len(scans) < len(hooks)
    assert len(set(scans)) >= 3
    if mode != 'reentrant':
        assert len(scans) == 3
    assert len({count for _, count in hooks}) > 1
    assert model.unused.weight.grad is None
    for handle in handles:
        handle.remove()


def test_parameter_lists_have_separate_counts_and_no_outside_graph_cache():
    from deepspeed.runtime.utils import count_used_parameters_in_backward

    a, b = nn.Parameter(torch.ones(2)), nn.Parameter(torch.ones(2))
    first, both = [a], [a, b]
    counter = cache_parameter_count_per_graph(count_used_parameters_in_backward)
    seen = []
    handle = a.register_post_accumulate_grad_hook(
        lambda _: seen.append((counter(first), counter(both), counter(first))))
    (a.sum() + b.sum()).backward()
    assert seen == [(1, 2, 1)]
    handle.remove()
    with pytest.raises(RuntimeError, match='during backward'):
        counter(first)


def test_installer_is_idempotent_and_only_applies_to_deepspeed(monkeypatch):
    from deepspeed.runtime.zero import stage_1_and_2
    from pytorch_lightning.strategies import DDPStrategy, DeepSpeedStrategy

    original = stage_1_and_2.count_used_parameters_in_backward
    # Restore the process module when this test exits.
    monkeypatch.setattr(stage_1_and_2, 'count_used_parameters_in_backward', original)
    assert not enable_deepspeed_gradient_count_cache(DDPStrategy())
    assert stage_1_and_2.count_used_parameters_in_backward is original
    strategy = DeepSpeedStrategy(stage=2)
    assert not enable_deepspeed_gradient_count_cache(strategy, enabled=False)
    assert stage_1_and_2.count_used_parameters_in_backward is original
    assert enable_deepspeed_gradient_count_cache(strategy)
    wrapped = stage_1_and_2.count_used_parameters_in_backward
    assert wrapped is not original
    assert enable_deepspeed_gradient_count_cache(strategy)
    assert stage_1_and_2.count_used_parameters_in_backward is wrapped
