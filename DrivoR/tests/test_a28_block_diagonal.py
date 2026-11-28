"""A28 attention isolation in both directions, with the future/scoring paths live."""
from copy import deepcopy
from pathlib import Path

from hydra.utils import instantiate
from omegaconf import OmegaConf
import pytest
import torch

from navsim.agents.drivoR_action_dit.action_dit import ActionDiT
from navsim.agents.drivoR_action_dit import model as base_module
from navsim.agents.drivoR_action_dit_register.dit import ActionRegisterDiT
from test_a28_reproduction_teachers import config
from test_action_dit_register import TinyEncoder, oracle
from test_diverse8_register import sample
from test_navtrain_random_pe import auxiliary_fields


def test_a28_configuration_changes_only_attention_visibility():
    actual, baseline = config('a28_block_diagonal'), config('a28_repeat')
    expected = OmegaConf.to_container(baseline.agent, resolve=False)
    expected['config']['future_register']['attention_mode'] = 'block_diagonal'
    assert OmegaConf.to_container(actual.agent, resolve=False) == expected
    assert actual.trainer == baseline.trainer and actual.dataloader == baseline.dataloader
    assert actual.runtime == baseline.runtime
    assert actual.agent.scheduler_args.dataset_size == 85109
    assert actual.trainer.params.max_epochs == 25 and actual.agent.num_gpus == 64
    assert actual.seed == 2 and actual.runtime.rank_seeded_training
    assert actual.runtime.training_data_scope == 'navtrain'
    assert not actual.auto_resume and actual.train_ckpt_path is None
    assert actual.agent.config.future_register.scorer.enabled


@pytest.mark.parametrize('checkpointing', [False, True])
@pytest.mark.parametrize('order', ['action_first', 'register_first'])
@pytest.mark.parametrize('geometry', [(8, 2, 4), (256, 24, 128)])
def test_both_arrows_are_blocked_but_each_branch_and_visual_context_remain_live(checkpointing, order, geometry):
    hidden, heads, head_dim = geometry
    torch.manual_seed(2)
    base = ActionDiT(hidden_dim=hidden, ffn_dim=4*hidden, freq_dim=hidden,
                    num_heads=heads, attn_head_dim=head_dim, num_layers=2,
                    use_gradient_checkpointing=checkpointing)
    model = ActionRegisterDiT(base, 16, token_order=order, attention_mode='block_diagonal').train()
    action = torch.randn(1, 2, 8, 3, requires_grad=True)
    registers = torch.randn(1, 2, 32, 16, requires_grad=True)
    scene = torch.randn(1, 7, hidden, requires_grad=True)
    ego = torch.randn(1, hidden)
    time = torch.full((1, 2), 500.)
    a, r = model(action, registers, time, scene, ego)
    a_other_r, r_other_r = model(action, registers + 10, time, scene, ego)
    a_other_a, r_other_a = model(action + 10, registers, time, scene, ego)
    torch.testing.assert_close(a, a_other_r, rtol=0, atol=0)
    torch.testing.assert_close(r, r_other_a, rtol=0, atol=0)
    assert not torch.equal(a, a_other_a) and not torch.equal(r, r_other_r)
    da_dr, da_da, da_ds = torch.autograd.grad(a.square().sum(), (registers, action, scene), retain_graph=True)
    dr_da, dr_dr, dr_ds = torch.autograd.grad(r.square().sum(), (action, registers, scene))
    assert not da_dr.any() and not dr_da.any()
    assert da_da.abs().sum() > 0 and dr_dr.abs().sum() > 0
    assert da_ds.abs().sum() > 0 and dr_ds.abs().sum() > 0
    assert model.attention_mask.any(dim=-1).all()  # No entirely masked softmax rows.
    # Restore the A28 Register->Action read path as a positive control. The
    # same weights must then respond to an Action perturbation in future output.
    model.attention_mask[model.register_slice, model.action_slice] = True
    _, open_r = model(action, registers, time, scene, ego)
    _, open_r_changed = model(action + 10, registers, time, scene, ego)
    assert not torch.equal(open_r, open_r_changed)


def test_mask_modes_do_not_change_parameter_keys_initialization_or_rng_consumption():
    states = []
    rngs = []
    for mode in ('register_reads_action', 'bidirectional', 'block_diagonal'):
        torch.manual_seed(2)
        base = ActionDiT(hidden_dim=8, ffn_dim=16, freq_dim=8, num_heads=2,
                        attn_head_dim=4, num_layers=2)
        joint = ActionRegisterDiT(base, 16, attention_mode=mode)
        states.append(deepcopy(joint.state_dict()))
        rngs.append(torch.get_rng_state().clone())
    for state, rng in zip(states[1:], rngs[1:]):
        assert state.keys() == states[0].keys()
        assert all(torch.equal(value, states[0][name]) for name, value in state.items())
        assert torch.equal(rng, rngs[0])


def test_joint_a28_future_loss_scoring_ema_and_checkpoint_inference(monkeypatch, tmp_path, sample):
    raw = config('a28_block_diagonal').agent
    cfg = raw.config
    cfg.tf_d_model = 8; cfg.tf_d_ffn = 16; cfg.proposal_num = 4
    cfg.scorer_ref_num = 1; cfg.refiner_num_heads = 2; cfg.image_size = [32, 32]
    cfg.action_dit.update(dict(hidden_dim=8, ffn_dim=16, freq_dim=8, num_heads=2,
                              attn_head_dim=4, num_layers=2, num_inference_steps=2, pretrained_path=None))
    cfg.pseudo_expert.path = str(tmp_path); cfg.pseudo_expert.fallback_paths = []
    for key in ('frames_root', 'rollouts_root', 'sensor_blobs_path'):
        cfg.future_register[key] = str(tmp_path)
    cfg.future_register.image_size = [32, 32]
    raw.lr_args = dict(name='AdamW', base_lr=.001, base_batch_size=1)
    raw.scheduler_args = None; raw.score_worker = None
    monkeypatch.setattr(base_module, 'DinoV3ImageEncoder', TinyEncoder)
    agent = instantiate(raw); agent.compute_score = oracle
    model = agent._drivor_model; model.scorer_attention.eval()
    features, targets = sample
    targets = auxiliary_fields(targets)
    output = agent.forward_train(features, targets)
    losses = agent.compute_loss(features, targets, output)
    assert output['predicted_registers'].shape == (1, 4, 8, 4, 16)
    assert losses['future_register_gt_count'] == 3 and torch.isfinite(losses['loss'])
    losses['future_register_loss'].backward()
    action_gradient = model.action_dit.action_encoder.weight.grad
    assert action_gradient is None or not action_gradient.any()
    assert model.action_dit.register_head.weight.grad.abs().sum() > 0
    assert model.action_dit.blocks[0].ffn[0].weight.grad.abs().sum() > 0
    assert model.image_backbone.neck.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.ema_teacher.parameters())
    model.zero_grad(set_to_none=True)
    output = agent.forward_train(features, targets)
    losses = agent.compute_loss(features, targets, output)
    losses['final_score_loss'].backward()
    assert all(p.grad is None for p in model.action_dit.parameters())
    assert model.register_score_projection[0].weight.grad.abs().sum() > 0
    model.zero_grad(set_to_none=True)
    output = agent.forward_train(features, targets)
    losses = agent.compute_loss(features, targets, output)
    losses['loss'].backward(); agent.get_optimizers()[0].step()
    assert model.ema_teacher.updates == 1
    checkpoint = tmp_path / 'agent_state.pt'
    torch.save(agent.state_dict(), checkpoint)
    restored = instantiate(raw)
    restored.load_state_dict(torch.load(checkpoint, weights_only=True), strict=True)
    assert restored._drivor_model.action_dit.attention_mode == 'block_diagonal'
    mask = restored._drivor_model.action_dit.attention_mask
    assert not mask[:8, 8:].any() and not mask[8:, :8].any()
    agent.eval(); restored.eval()
    for value in (agent, restored):
        monkeypatch.setattr(value._drivor_model.ema_teacher, 'forward',
                            lambda *args: pytest.fail('Inference encoded a future target'))
    with torch.no_grad():
        torch.manual_seed(2); expected = agent(features)
        torch.manual_seed(2); actual = restored(features)
    torch.testing.assert_close(actual['proposals'], expected['proposals'], rtol=0, atol=0)
    torch.testing.assert_close(actual['pdm_score'], expected['pdm_score'], rtol=0, atol=0)
