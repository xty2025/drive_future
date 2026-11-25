"""A28 direct queries: no target inputs, correct mixed sampling and gradients."""
from copy import deepcopy
from pathlib import Path

from hydra.utils import instantiate
from omegaconf import OmegaConf
import pytest
import torch

from navsim.agents.drivoR_action_dit import model as base_module
from navsim.agents.drivoR_action_dit.action_dit import ActionDiT
from navsim.agents.drivoR_action_dit_register.dit import ActionRegisterDiT
from test_a28_reproduction_teachers import config
from test_action_dit_register import TinyEncoder, oracle
from test_diverse8_register import sample
from test_navtrain_random_pe import auxiliary_fields


ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ('a28_register_query_l1', 'flow', 'query', 'x_l1'),
    ('a28_action_query_l1', 'query', 'flow', 'velocity'),
    ('a28_both_query_l1', 'query', 'query', 'x_l1'),
)


def tiny_agent(monkeypatch, tmp_path, variant, checkpointing=False):
    raw = config(variant).agent
    cfg = raw.config
    cfg.tf_d_model = 8; cfg.tf_d_ffn = 16; cfg.proposal_num = 4
    cfg.scorer_ref_num = 1; cfg.refiner_num_heads = 2; cfg.image_size = [32, 32]
    cfg.action_dit.update(dict(hidden_dim=8, ffn_dim=16, freq_dim=8, num_heads=2,
        attn_head_dim=4, num_layers=2, num_inference_steps=3, pretrained_path=None,
        gradient_checkpointing=checkpointing))
    cfg.pseudo_expert.path = str(tmp_path); cfg.pseudo_expert.fallback_paths = []
    for key in ('frames_root', 'rollouts_root', 'sensor_blobs_path'):
        cfg.future_register[key] = str(tmp_path)
    cfg.future_register.image_size = [32, 32]
    raw.lr_args = dict(name='AdamW', base_lr=.001, base_batch_size=1)
    raw.scheduler_args = None; raw.score_worker = None
    monkeypatch.setattr(base_module, 'DinoV3ImageEncoder', TinyEncoder)
    result = instantiate(raw); result.compute_score = oracle
    return result


@pytest.mark.parametrize('variant,action_mode,register_mode,loss_type', CASES)
def test_configuration_changes_only_branch_modes_and_required_register_l1(variant, action_mode, register_mode, loss_type):
    actual, baseline = config(variant), config('a28_repeat')
    expected = OmegaConf.to_container(baseline.agent, resolve=False)
    expected['config']['future_register']['alignment'] = dict(action=action_mode, register=register_mode)
    expected['config']['future_register']['loss_type'] = loss_type
    assert OmegaConf.to_container(actual.agent, resolve=False) == expected
    assert actual.trainer == baseline.trainer and actual.dataloader == baseline.dataloader
    assert actual.runtime == baseline.runtime and actual.seed == 2
    assert actual.runtime.training_data_scope == 'navtrain'
    assert actual.agent.scheduler_args.dataset_size == 85109
    assert actual.agent.config.proposal_num == 64


def test_queries_preserve_complete_a28_initialization_and_global_rng(monkeypatch, tmp_path):
    torch.manual_seed(2)
    baseline = tiny_agent(monkeypatch, tmp_path, 'a28_repeat')._drivor_model
    reference = deepcopy(baseline.state_dict())
    rng = torch.get_rng_state().clone()
    query_states = []
    for variant, action_mode, register_mode, _ in CASES:
        torch.manual_seed(2)
        model = tiny_agent(monkeypatch, tmp_path, variant)._drivor_model
        for name, value in reference.items():
            torch.testing.assert_close(value, model.state_dict()[name], rtol=0, atol=0)
        assert torch.equal(torch.get_rng_state(), rng)
        query_states.append((model.action_dit.action_queries.detach().clone(),
                             model.action_dit.register_queries.detach().clone()))
        assert model.action_dit.action_queries.requires_grad == (action_mode == 'query')
        assert model.action_dit.register_queries.requires_grad == (register_mode == 'query')
        assert model.action_dit.action_encoder.weight.requires_grad == (action_mode == 'flow')
        assert model.action_dit.register_encoder.weight.requires_grad == (register_mode == 'flow')
        assert not torch.equal(query_states[-1][0][0], query_states[-1][0][1])
    for states in query_states[1:]:
        for expected, actual in zip(query_states[0], states):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize('variant,action_mode,register_mode,loss_type', CASES)
@pytest.mark.parametrize('checkpointing', [False, True])
def test_joint_training_queries_gradients_detached_scoring_ema_and_optimizer(
        monkeypatch, tmp_path, sample, variant, action_mode, register_mode, loss_type, checkpointing):
    agent = tiny_agent(monkeypatch, tmp_path, variant, checkpointing)
    model = agent._drivor_model
    model.scorer_attention.eval()
    features, targets = sample
    targets = auxiliary_fields(targets)
    seen = []
    model.action_dit.register_forward_pre_hook(lambda module, args: seen.append(args[:3]))
    losses = agent.compute_loss(features, targets, agent.forward_train(features, targets))
    assert len(seen) == 1
    assert (seen[0][0] is None) == (action_mode == 'query')
    assert (seen[0][1] is None) == (register_mode == 'query')
    if action_mode == register_mode == 'query':
        assert not seen[0][2].any()
    else:
        assert seen[0][2].any()
    assert losses['future_register_gt_count'] == 3 and torch.isfinite(losses['loss'])
    losses['final_score_loss'].backward()
    assert all(p.grad is None for p in model.action_dit.parameters())
    assert all(p.grad is None for p in model.ema_teacher.parameters())
    assert model.image_backbone.neck.weight.grad.abs().sum() > 0
    model.zero_grad(set_to_none=True)
    output = agent.forward_train(features, targets)
    losses = agent.compute_loss(features, targets, output)
    losses['loss'].backward()
    # Every trainable parameter participates; bypassed adapters/queries are frozen.
    assert not [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    if action_mode == 'query':
        assert model.action_dit.action_queries.grad.abs().sum() > 0
    if register_mode == 'query':
        assert model.action_dit.register_queries.grad.abs().sum() > 0
    optimizer = agent.get_optimizers()[0]
    params = [p for group in optimizer.param_groups for p in group['params']]
    assert len(params) == len({id(p) for p in params})
    assert {id(p) for p in params} == {id(p) for p in model.parameters() if p.requires_grad}
    optimizer.step()
    assert model.ema_teacher.updates == 1
    path = tmp_path / 'alignment.pt'
    torch.save(agent.state_dict(), path)
    restored = tiny_agent(monkeypatch, tmp_path, variant, checkpointing)
    restored.load_state_dict(torch.load(path, weights_only=True), strict=True)
    agent.eval(); restored.eval()
    for value in (agent, restored):
        monkeypatch.setattr(value._drivor_model.ema_teacher, 'forward',
                            lambda *args: pytest.fail('Inference encoded future targets'))
    with torch.no_grad():
        torch.manual_seed(2); expected = agent(features)
        torch.manual_seed(2); actual = restored(features)
    torch.testing.assert_close(actual['proposals'], expected['proposals'], rtol=0, atol=0)
    torch.testing.assert_close(actual['pdm_score'], expected['pdm_score'], rtol=0, atol=0)


@pytest.mark.parametrize('variant,action_mode,register_mode,loss_type', CASES)
def test_only_flow_branch_is_euler_updated(monkeypatch, tmp_path, variant, action_mode, register_mode, loss_type):
    model = tiny_agent(monkeypatch, tmp_path, variant)._drivor_model.eval()
    seen = []
    def prediction(action, registers, time, scene, ego, **kwargs):
        seen.append((None if action is None else action.clone(),
                     None if registers is None else registers.clone(), time.clone()))
        return scene.new_full((1, 4, 8, 3), 2.), scene.new_full((1, 4, 32, 16), 3.)
    monkeypatch.setattr(model.action_dit, 'forward', prediction)
    scene, ego = torch.randn(1, 7, 8), torch.randn(1, 8)
    noise_a = None if action_mode == 'query' else torch.zeros(1, 4, 8, 3)
    noise_r = None if register_mode == 'query' else torch.zeros(1, 4, 32, 16)
    with torch.no_grad():
        action, registers = model.sample_joint(scene, ego, noise_a, noise_r)
    both = action_mode == register_mode == 'query'
    assert len(seen) == (1 if both else model.num_inference_steps)
    assert action.eq(2.).all() and registers.eq(3.).all()
    if both:
        assert seen[0][0] is seen[0][1] is None and not seen[0][2].any()
    else:
        times, deltas = model.schedule.inference_schedule(model.num_inference_steps, scene.device)
        slot, predicted = (0, 2.) if action_mode == 'flow' else (1, 3.)
        state = torch.zeros_like(seen[0][slot])
        for index, (a, r, time) in enumerate(seen):
            assert (a is None) == (action_mode == 'query')
            assert (r is None) == (register_mode == 'query')
            torch.testing.assert_close((a, r)[slot], state)
            if index < len(seen)-1:
                sigma = model.schedule.sigma(time)[..., None, None]
                state = state + (state-predicted)/sigma*deltas[index]


def test_both_query_train_and_eval_never_call_noise_schedule(monkeypatch, tmp_path, sample):
    agent = tiny_agent(monkeypatch, tmp_path, 'a28_both_query_l1').eval()
    model = agent._drivor_model
    def forbidden(*args, **kwargs):
        pytest.fail('Fully aligned branches must not sample noise or diffusion times')
    for name in ('sample_timesteps', 'add_noise', 'inference_schedule'):
        monkeypatch.setattr(model.schedule, name, forbidden)
    monkeypatch.setattr(torch, 'randn', forbidden)
    monkeypatch.setattr(torch, 'randn_like', forbidden)
    features, targets = sample
    output = agent.forward_train(features, auxiliary_fields(targets))
    assert torch.isfinite(output['_register_loss'])
    with torch.no_grad():
        first = agent(features)
        torch.manual_seed(97)
        second = agent(features)
    torch.testing.assert_close(first['proposals'], second['proposals'], rtol=0, atol=0)


def test_query_action_has_zero_timestep_and_cannot_read_future_noise():
    base = ActionDiT(hidden_dim=8, ffn_dim=16, freq_dim=8, num_heads=2, attn_head_dim=4, num_layers=2)
    dit = ActionRegisterDiT(base, 16)
    dit.configure_alignment('query', 'flow', 4)
    dit.eval()
    scene, ego = torch.randn(1, 7, 8), torch.randn(1, 8)
    registers = torch.randn(1, 4, 32, 16, requires_grad=True)
    action1, future1 = dit(None, registers, torch.full((1, 4), 800.), scene, ego)
    action2, future2 = dit(None, registers+10., torch.full((1, 4), 100.), scene, ego)
    torch.testing.assert_close(action1, action2, rtol=0, atol=0)
    assert not torch.equal(future1, future2)
    gradient, = torch.autograd.grad(action1.square().sum(), registers)
    assert not gradient.any()
    with pytest.raises(ValueError, match='no noisy/GT input'):
        dit(torch.zeros(1, 4, 8, 3), registers, torch.ones(1, 4), scene, ego)


def test_checkpoint_rejects_different_branch_modes_even_with_same_query_shapes():
    def make(action_mode, register_mode):
        base = ActionDiT(hidden_dim=8, ffn_dim=16, freq_dim=8, num_heads=2, attn_head_dim=4, num_layers=2)
        dit = ActionRegisterDiT(base, 16)
        dit.configure_alignment(action_mode, register_mode, 4)
        return dit
    source = make('flow', 'query')
    matching = make('flow', 'query')
    matching.load_state_dict(source.state_dict(), strict=True)
    for modes in (('query', 'flow'), ('query', 'query')):
        other = make(*modes)
        with pytest.raises(RuntimeError, match='checkpoint generation/alignment modes'):
            other.load_state_dict(source.state_dict(), strict=False)


def test_register_query_loss_is_plain_clean_l1_without_timestep_weight(monkeypatch, tmp_path, sample):
    agent = tiny_agent(monkeypatch, tmp_path, 'a28_register_query_l1').eval()
    model = agent._drivor_model
    features, targets = sample
    target = torch.full((1, 9, 8, 4, 16), 2., requires_grad=True)
    predicted = torch.full((1, 4, 32, 16), 5., requires_grad=True)
    monkeypatch.setattr(model.ema_teacher, 'forward', lambda *args: target)
    monkeypatch.setattr(model.action_dit, 'forward',
                        lambda *args: (torch.zeros(1, 4, 8, 3), predicted))
    for timestep in (1., 100., 900.):
        monkeypatch.setattr(model.schedule, 'sample_timesteps',
                            lambda b, m, device: torch.full((b, m), timestep, device=device))
        output = agent.forward_train(features, auxiliary_fields(targets))
        torch.testing.assert_close(output['_register_loss'], torch.tensor(3.))
    output['_register_loss'].backward()
    assert target.grad is None and predicted.grad.abs().sum() > 0
