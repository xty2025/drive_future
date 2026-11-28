import random

import numpy as np
import pytest
import torch
from torch import nn

from navsim.planning.training.agent_lightning_module import AgentLightningModule
from navsim.planning.training.inference_seed import scene_randomness, scene_seed


class NoiseAgent(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))

    def forward(self, features):
        batch = features['image'].shape[0]
        actions = torch.randn(batch, 64, 8, 3, device=self.anchor.device)
        registers = torch.randn(batch, 64, 32, 1024, device=self.anchor.device)
        # Make the observable trajectory depend on both sampled noise branches.
        poses = actions[:, 0] + registers[:, 0].mean() + random.random() + float(np.random.rand())
        return {'trajectory': poses}


TOKENS = ['0000000000000001', 'eaa44d46e4ab5bc7', '0000000000000003']


def predict(module, tokens):
    features = {'image': torch.zeros(len(tokens), 1, device=module.device)}
    output = module.predict_step((features, {'token': list(tokens)}, list(tokens)), 0)
    return {token: entry['trajectory'].poses for token, entry in output.items()}


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_seeded_predictions_are_invariant_to_order_batch_size_and_unrelated_random_draws(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    # Match Trainer's placement of the entire LightningModule; moving only
    # its child agent leaves Lightning's own device property on CPU.
    module = AgentLightningModule(NoiseAgent(), prediction_seed=2).to(device)
    original = predict(module, TOKENS)
    torch.randn(1000)
    random.random()
    np.random.rand(50)
    reverse = predict(module, TOKENS[::-1])
    for token in TOKENS:
        assert np.array_equal(original[token], reverse[token])
        assert np.array_equal(original[token], predict(module, [token])[token])
    assert not np.array_equal(original[TOKENS[0]], original[TOKENS[1]])


def test_base_seed_changes_noise_and_high_bit_tokens_are_supported():
    assert scene_seed(2, 'ffffffffffffffff') == 1
    a = predict(AgentLightningModule(NoiseAgent(), prediction_seed=2), TOKENS[:1])
    b = predict(AgentLightningModule(NoiseAgent(), prediction_seed=3), TOKENS[:1])
    assert not np.array_equal(a[TOKENS[0]], b[TOKENS[0]])


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_rng_scope_restores_surrounding_randomness_even_on_error(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    cpu_before = torch.get_rng_state().clone()
    gpu_before = torch.cuda.get_rng_state().clone() if device == 'cuda' else None
    python_before, numpy_before = random.getstate(), np.random.get_state()
    with pytest.raises(RuntimeError, match='intentional'):
        with scene_randomness(2, TOKENS[0], device):
            torch.randn(5, device=device)
            random.random()
            np.random.rand(5)
            raise RuntimeError('intentional')
    assert torch.equal(cpu_before, torch.get_rng_state())
    if gpu_before is not None:
        assert torch.equal(gpu_before, torch.cuda.get_rng_state())
    assert random.getstate() == python_before
    after = np.random.get_state()
    assert numpy_before[0] == after[0] and np.array_equal(numpy_before[1], after[1])
    assert numpy_before[2:] == after[2:]


def test_default_lightning_wrapper_keeps_training_prediction_policy():
    module = AgentLightningModule(NoiseAgent())
    assert module.prediction_seed is None
    assert not np.array_equal(predict(module, TOKENS[:1])[TOKENS[0]],
                              predict(module, TOKENS[:1])[TOKENS[0]])
