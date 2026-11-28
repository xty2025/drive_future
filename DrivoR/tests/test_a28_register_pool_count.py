"""Four native future registers averaged to one/two throughout the A28 pipeline."""
from pathlib import Path
import subprocess
import sys

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import pytest
import torch

from navsim.agents.drivoR_action_dit.flow import normalize_trajectory
from navsim.agents.drivoR_action_dit_register.diverse_losses import physical_gt_matches
from navsim.agents.drivoR_action_dit_register.losses import matched_register_loss
from navsim.agents.drivoR_action_dit_register.teacher import EmaDinoRegisters, build_future_teacher
from test_a28_count_time_ablations import auxiliary, tiny_agent
from test_action_dit_register import native_model
from test_diverse8_register import compose as agent_config, sample
from test_post_training_evaluation_seed import clean_environment

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ('a28_register_avg1', 'a28_register_avg2')


@pytest.mark.parametrize('count', [1, 2])
def test_configs_change_only_register_readout_count_and_keep_full_a28_budget(count):
    variant = 'a28_register_avg' + str(count)
    baseline = OmegaConf.to_container(agent_config('drivoR_gapfill_original_pretrained_rope').config, resolve=False)
    actual = OmegaConf.to_container(agent_config('drivoR_gapfill_' + variant).config, resolve=False)
    baseline['future_register']['register_pool_count'] = count
    assert actual == baseline
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / 'navsim/planning/script/config/training')):
        cfg = compose(config_name='gapfill_' + variant, overrides=[
            'train_test_split/scene_filter=all_scenes', 'train_test_split_synthetic/scene_filter=all_scenes'])
    assert cfg.runtime.training_data_scope == 'navtrain' and not cfg.runtime.validation_is_training_subset
    assert cfg.agent.scheduler_args.dataset_size == 85109 and cfg.seed == 2
    assert cfg.trainer.params.max_epochs == 25 and cfg.trainer.params.precision == 'bf16-mixed'
    assert cfg.agent.num_gpus == 64 and cfg.agent.config.proposal_num == 64
    assert cfg.agent.config.num_poses == 8 and cfg.agent.config.pseudo_expert.top_k == 8
    assert cfg.agent.config.pseudo_expert.weight == .5 and cfg.agent.config.future_register.scorer.enabled


def reference_pool(values, count):
    if count == 1:
        return values.mean(-2, keepdim=True)
    return torch.stack(((values[..., 0, :] + values[..., 1, :]) / 2,
                        (values[..., 2, :] + values[..., 3, :]) / 2), dim=-2)


@pytest.mark.parametrize('mode', ['ema', 'frozen', 'shared'])
@pytest.mark.parametrize('count', [1, 2])
def test_teacher_averages_native_slots_per_frame_and_masks_invalid_gt(mode, count):
    torch.manual_seed(2)
    student = native_model()
    options = OmegaConf.create(dict(target_kind='dinov3_registers', teacher_mode=mode,
        teacher_batch_size=2, ema_decay=.999, register_pool_count=count))
    teacher = build_future_teacher(student, options)
    baseline = EmaDinoRegisters(student, chunk_size=2)
    pixels = torch.randint(0, 256, (1, 3, 8, 3, 32, 32), dtype=torch.uint8)
    valid = torch.ones(1, 3, 8, dtype=torch.bool)
    valid[:, 1, 3] = False; valid[:, 2] = False
    raw = baseline(pixels, valid)
    pooled = teacher(pixels, valid)
    assert teacher.encoder.n_storage_tokens == 4
    assert teacher.register_count == count and pooled.shape == (1, 3, 8, count, 16)
    torch.testing.assert_close(pooled, reference_pool(raw, count), rtol=0, atol=0)
    assert not pooled.requires_grad and not pooled[~valid].any()
    assert not teacher(pixels, torch.zeros_like(valid)).any()
    # One future-frame change cannot move any other frame/GT or its invalid mask.
    altered = pixels.clone(); altered[:, 0, 5] = 255 - altered[:, 0, 5]
    altered_target = teacher(altered, valid)
    other = valid.clone(); other[:, 0, 5] = False
    torch.testing.assert_close(pooled[other], altered_target[other], rtol=0, atol=0)


@pytest.mark.parametrize('count', [0, 3, -1, 5, True, 1.5, '2'])
def test_rejects_invalid_register_pool_counts(count):
    with pytest.raises(ValueError, match='register_pool_count'):
        EmaDinoRegisters(native_model(), register_pool_count=count)


def test_rejects_register_pool_option_on_patch_targets():
    student = native_model()
    options = OmegaConf.create(dict(target_kind='dinov3_patches', register_pool_count=1))
    with pytest.raises(ValueError, match='target_kind=dinov3_registers'):
        build_future_teacher(student, options)
    with pytest.raises(ValueError, match='native-register targets'):
        EmaDinoRegisters(student, target_kind='patches', register_pool_count=1)


@pytest.mark.parametrize('target_kind', ['registers', 'patches'])
def test_existing_default_teacher_preserves_state_rng_and_forward(target_kind):
    student = native_model()
    args = dict(chunk_size=2, target_kind=target_kind, pooling_grid=(2, 2))
    torch.manual_seed(2); old = EmaDinoRegisters(student, **args); old_rng = torch.get_rng_state()
    torch.manual_seed(2); new = EmaDinoRegisters(student, **args,
        register_pool_count=4 if target_kind == 'registers' else None)
    assert torch.equal(torch.get_rng_state(), old_rng)
    assert old.state_dict().keys() == new.state_dict().keys()
    for name, value in old.state_dict().items():
        torch.testing.assert_close(value, new.state_dict()[name], rtol=0, atol=0)
    pixels = torch.randint(0, 256, (1, 1, 8, 3, 32, 32), dtype=torch.uint8)
    mask = torch.ones(1, 1, 8, dtype=torch.bool)
    torch.testing.assert_close(old(pixels, mask), new(pixels, mask), rtol=0, atol=0)


@pytest.mark.parametrize('count', [1, 2])
def test_noise_future_loss_scorer_checkpoint_and_inference_share_pooled_count(monkeypatch, sample, tmp_path, count):
    agent = tiny_agent(monkeypatch, 'a28_register_avg' + str(count))
    model = agent._drivor_model
    features, targets = sample; targets = auxiliary(targets)
    # Exercise all human + eight diverse identities, including an invalid future frame.
    targets['pseudo_expert_mask'].fill_(True)
    targets['pseudo_experts'] = torch.nan_to_num(targets['pseudo_experts'])
    targets['future_register_valid'].fill_(True); targets['future_register_valid'][:, 5, 2] = False
    captured = {}
    model.ema_teacher.register_forward_hook(lambda m, a, value: captured.update(teacher=value, valid=a[1]))
    model.action_dit.register_forward_pre_hook(lambda m, a: captured.update(
        action_input=a[0], register_input=a[1], times=a[2]))
    model.register_score_projection.register_forward_pre_hook(lambda m, a: captured.update(score_registers=a[0]))
    # Recognizable unit noise proves that pooling precedes noise generation.
    monkeypatch.setattr(torch, 'randn_like', lambda value, **kwargs: torch.ones_like(value))
    output = agent.forward_train(features, targets)
    assert model.registers_per_frame == count and model.register_count == 8 * count
    assert output['proposals'].shape == (1, 64, 8, 3)
    assert output['predicted_registers'].shape == (1, 64, 8, count, 16)
    assert captured['teacher'].shape == (1, 9, 8, count, 16)
    anchor = captured['teacher'][:, 0].flatten(1, 2)[:, None].expand_as(captured['register_input'])
    sigma = model.schedule.sigma(captured['times'])[..., None, None]
    torch.testing.assert_close(captured['register_input'], (1 - sigma) * anchor + sigma, rtol=0, atol=0)
    human = normalize_trajectory(targets['trajectory'])[:, None].expand_as(captured['action_input'])
    torch.testing.assert_close(captured['action_input'], model.schedule.add_noise(
        human, torch.ones_like(human), captured['times']), rtol=0, atol=0)
    assert model.action_dit.register_slot_embedding.shape == (count, 8)
    mask = model.action_dit.attention_mask
    assert mask.shape == (8 + 8 * count, 8 + 8 * count)
    assert not mask[:8, 8:].any() and mask[8:, :8].all()
    assert model.register_score_projection[0].in_features == 8 * count * 16
    torch.testing.assert_close(captured['score_registers'], output['predicted_registers'].detach().flatten(2), rtol=0, atol=0)
    assert not captured['score_registers'].requires_grad
    expected_indices = torch.cat((physical_gt_matches(output['proposals'], targets['trajectory'][:, None],
        torch.ones(1, 1, dtype=torch.bool)), physical_gt_matches(output['proposals'],
        targets['pseudo_experts'], targets['pseudo_expert_mask'])), dim=1)
    assert torch.equal(output['_register_matched_indices'], expected_indices)
    expected_loss = matched_register_loss(output['predicted_registers'], captured['teacher'], captured['valid'],
        expected_indices, captured['times'], model.schedule, 'velocity')
    torch.testing.assert_close(output['_register_loss'], expected_loss, rtol=0, atol=0)
    losses = agent.compute_loss(features, targets, output)
    assert torch.isfinite(losses['loss'])
    torch.testing.assert_close(losses['trajectory_loss'], losses['human_trajectory_loss'] + .5 * losses['diverse_gt_loss'])
    losses['final_score_loss'].backward(retain_graph=True)
    assert all(p.grad is None for p in model.action_dit.parameters())
    assert model.register_score_projection[0].weight.grad.abs().sum() > 0
    model.zero_grad(set_to_none=True)
    losses['loss'].backward()
    assert model.action_dit.register_head.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.ema_teacher.parameters())
    optimizer = agent.get_optimizers()[0]
    optimizer.step()
    assert model.ema_teacher.updates == 1
    # A matching-count checkpoint restores strictly and needs no future GT at test time.
    ckpt = tmp_path / 'matching_count.ckpt'
    torch.save(agent.state_dict(), ckpt)
    restored = tiny_agent(monkeypatch, 'a28_register_avg' + str(count))
    restored.load_state_dict(torch.load(ckpt, weights_only=True), strict=True)
    assert restored._drivor_model.register_count == 8 * count
    for current in (agent, restored):
        monkeypatch.setattr(current._drivor_model.ema_teacher, 'forward',
            lambda *a: pytest.fail('Inference encoded future GT'))
    with torch.no_grad():
        torch.manual_seed(2); expected = agent(features)
        torch.manual_seed(2); actual = restored(features)
    assert actual['predicted_registers'].shape == (1, 64, 8, count, 16)
    torch.testing.assert_close(expected['proposals'], actual['proposals'], rtol=0, atol=0)
    torch.testing.assert_close(expected['pdm_score'], actual['pdm_score'], rtol=0, atol=0)
    wrong = tiny_agent(monkeypatch, 'a28_register_avg' + str(3 - count))
    with pytest.raises(RuntimeError, match='size mismatch'):
        wrong.load_state_dict(torch.load(ckpt, weights_only=True), strict=True)


@pytest.mark.parametrize('number,variant', enumerate(VARIANTS, 1))
def test_actual_launcher_arguments_select_matching_config_and_pin_seed2(tmp_path, number, variant):
    fake = tmp_path / 'python'
    fake.write_text(f'#!{sys.executable}\nimport json,sys\n'
        'from hydra._internal.utils import get_args_parser\n'
        'entry=next(i for i,a in enumerate(sys.argv) if a.endswith(".py"))\n'
        'get_args_parser().parse_args(sys.argv[entry+1:])\nprint(json.dumps(sys.argv[1:]))\n')
    fake.chmod(0o755)
    data, metrics = tmp_path / 'data', tmp_path / 'metrics'
    for p in (data / 'navsim_logs/test', data / 'sensor_blobs/test', metrics / 'metadata'):
        p.mkdir(parents=True)
    ckpt = tmp_path / 'last.ckpt'; ckpt.touch()
    env = clean_environment(); env.update(DRIVOR_PYTHON=str(fake), OPENSCENE_DATA_ROOT=str(data),
        NAVSIM_TEST_METRIC_CACHE_PATH=str(metrics), DRIVOR_GAPFILL_OUTPUT_ROOT=str(tmp_path / 'exp'),
        NNODES='8', NPROC_PER_NODE='8', NODE_RANK='0')
    args = ['bash', str(ROOT / 'scripts/training/run_drivor_a28_register_count_train_eval.sh'), str(number),
        'seed=99', '--cfg', 'job', '--package', 'agent', '--resolve']
    p = subprocess.run(args, env=env, text=True, capture_output=True, timeout=30)
    assert p.returncode == 0, p.stderr
    import json
    train = json.loads(p.stdout)
    assert '--config-name=gapfill_' + variant in train and 'agent=drivoR_gapfill_' + variant in train
    assert {a for a in train if a.startswith('seed=')} == {'seed=2'}
    assert 'agent.num_gpus=64' in train and 'train_test_split=navtrain' in train
    p = subprocess.run(['bash', str(ROOT / 'scripts/evaluation/run_drivor_gapfill_evaluation.sh'),
        variant, str(ckpt), 'seed=99', '--cfg', 'job', '--package', 'agent', '--resolve'],
        env=env, text=True, capture_output=True, timeout=30)
    assert p.returncode == 0, p.stderr
    evaluation = json.loads(p.stdout)
    assert 'agent=drivoR_gapfill_' + variant in evaluation
    assert {a for a in evaluation if a.startswith('seed=')} == {'seed=2'}
    assert 'trainer.params.precision=32-true' in evaluation
