"""Five accelerated random original-width DiT presets and their launch paths."""
import json
from pathlib import Path
import subprocess
import sys

from hydra import compose, initialize_config_dir
from hydra.utils import get_class
from omegaconf import OmegaConf
import pytest
import torch

from navsim.agents.drivoR_action_dit import action_dit as action_module
from navsim.agents.drivoR_action_dit import model as model_module
from navsim.agents.drivoR_action_dit.action_dit import ActionDiT
from navsim.agents.drivoR_action_dit.loss import DrivoRActionDiTLoss
from navsim.agents.drivoR_action_dit_register import dit as register_module
from navsim.agents.drivoR_action_dit_register import vae_teacher
from navsim.agents.drivoR_action_dit_register.dit import ActionRegisterDiT
from navsim.agents.drivoR_pseudo_expert.loss import multi_expert_coverage_loss
from test_action_dit_register import TinyEncoder, oracle
from test_diverse8_register import compose as compose_agent, sample
from test_half_a28_ablations import TinyVae
from test_post_training_evaluation_seed import clean_environment


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ('register', 'dino_patch4', 'vae_patch4', 'human_only', 'human_diverse8')


@pytest.mark.parametrize('variant', VARIANTS)
def test_presets_keep_full_navtrain_original_random_geometry_and_acceleration(variant):
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / 'navsim/planning/script/config/training')):
        cfg = compose(config_name='navtrain_random_pe_' + variant, overrides=[
            'train_test_split/scene_filter=all_scenes', 'train_test_split_synthetic/scene_filter=all_scenes'])
    assert cfg.runtime.training_data_scope == 'navtrain'
    assert not cfg.runtime.validation_is_training_subset
    assert cfg.runtime.scheduler_dataset_size_from_data and cfg.runtime.validation_fp32
    assert cfg.agent.scheduler_args.dataset_size == 85109
    assert cfg.cache_path is None and not cfg.use_cache_without_dataset
    assert cfg.seed == 2 and cfg.auto_resume is False and cfg.train_ckpt_path is None
    assert cfg.trainer.params.max_epochs == 25
    assert cfg.trainer.params.num_nodes == cfg.trainer.params.devices == 8
    assert cfg.dataloader.params.batch_size * cfg.agent.num_gpus * cfg.trainer.params.accumulate_grad_batches == 64
    assert cfg.trainer.params.precision == 'bf16-mixed' and cfg.agent.lr_args.fused
    action = cfg.agent.config.action_dit
    assert (action.hidden_dim, action.ffn_dim, action.num_layers, action.num_heads, action.attn_head_dim) == (256, 1024, 30, 24, 128)
    assert action.pretrained_path is None
    assert not action.gradient_checkpointing and action.inference_kv_cache
    assert action.freq_dim == 256 and action.num_inference_steps == 10
    config = cfg.agent.config
    assert config.long_trajectory_additional_poses == 0 and not config.multi_gt.enabled
    assert config.pseudo_expert.enabled == (variant != 'human_only')
    assert config.pseudo_expert.source == 'diverse8' and config.pseudo_expert.weight == .5
    assert config.pseudo_expert.loss_type == 'l1'
    future = config.future_register
    assert future.enabled == future.scorer.enabled == (variant in VARIANTS[:3])
    assert future.rope_mode == 'none' and future.action_pe == 'learned'
    assert future.teacher_batch_size == 32 and future.human_image_cache_root == 'auto'
    if variant in VARIANTS[:3]:
        assert future.human_loss_type == 'l1' and future.loss_type == 'velocity'
        assert future.supervision_scope == 'human_and_diverse'
    else:
        assert action.rope_mode == 'none' and action.action_pe == 'learned'
    if variant == 'dino_patch4':
        assert future.target_kind == 'dinov3_patches' and list(future.pooling_grid) == [2, 2]
    if variant == 'vae_patch4':
        assert future.target_kind == 'wan_vae' and list(future.pooling_grid) == [2, 2]
        assert 'Wan2.2-TI2V-5B' in future.vae.checkpoint_path


def tiny_agent(monkeypatch, tmp_path, variant):
    raw = compose_agent('drivoR_navtrain_random_pe_' + variant)
    cfg = raw.config
    cfg.tf_d_model = 8; cfg.tf_d_ffn = 16; cfg.proposal_num = 4
    cfg.scorer_ref_num = 1; cfg.refiner_num_heads = 2
    cfg.action_dit.update(dict(hidden_dim=8, ffn_dim=16, freq_dim=8, num_heads=2,
                              attn_head_dim=4, num_layers=2, num_inference_steps=2))
    cfg.pseudo_expert.path = str(tmp_path)
    cfg.pseudo_expert.fallback_paths = []
    cfg.future_register.frames_root = str(tmp_path)
    cfg.future_register.rollouts_root = str(tmp_path)
    cfg.future_register.sensor_blobs_path = str(tmp_path)
    monkeypatch.setattr(model_module, 'DinoV3ImageEncoder', TinyEncoder)
    monkeypatch.setattr(vae_teacher, 'load_wan_vae', lambda _: TinyVae())
    agent = get_class(raw._target_)(cfg, lr_args=dict(name='AdamW', base_lr=.001, base_batch_size=1),
                                   loss=DrivoRActionDiTLoss())
    agent.compute_score = oracle
    return agent


def auxiliary_fields(targets):
    return dict(targets, pseudo_expert_fallback=torch.tensor([False]),
                diverse_gt_like_mask=torch.zeros_like(targets['pseudo_expert_mask']))


@pytest.mark.parametrize('variant', VARIANTS)
def test_all_five_actual_models_disable_rope_and_train_learned_action_pe(monkeypatch, tmp_path, sample, variant):
    agent = tiny_agent(monkeypatch, tmp_path, variant)
    model = agent._drivor_model
    assert not model.action_dit.use_rope and not model.action_dit.use_gradient_checkpointing
    assert model.action_dit.action_position_embedding.shape == (8, 8)
    def forbidden(*args, **kwargs):
        pytest.fail('A new no-RoPE preset reached the rotary operator')
    monkeypatch.setattr(action_module, 'apply_rope', forbidden)
    monkeypatch.setattr(register_module, 'apply_rope', forbidden)
    features, targets = sample
    targets = auxiliary_fields(targets)
    if variant in VARIANTS[3:]:
        targets = {k: v for k, v in targets.items() if 'future_register' not in k}
        assert not hasattr(model, 'ema_teacher') and not hasattr(model, 'register_score_projection')
        assert not any('register_' in name or 'future_' in name for name, _ in model.named_parameters())
        assert len(agent.get_target_builders()) == (1 if variant == 'human_only' else 2)
    output = agent.forward_train(features, targets)
    losses = agent.compute_loss(features, targets, output)
    assert torch.isfinite(losses['loss'])
    losses['loss'].backward()
    assert model.action_dit.action_position_embedding.grad.abs().sum() > 0
    if variant in VARIANTS[:3]:
        assert output['predicted_registers'].shape == (1, 4, 8, 4, 48 if variant == 'vae_patch4' else 16)
        assert model.action_dit.future_time_embedding.grad.abs().sum() > 0
        assert model.action_dit.register_slot_embedding.grad.abs().sum() > 0
    else:
        assert 'predicted_registers' not in output and 'future_register_loss' not in losses


def test_experiment_five_only_adds_diverse_supervision_to_four(monkeypatch, tmp_path, sample):
    torch.manual_seed(2)
    human = tiny_agent(monkeypatch, tmp_path, 'human_only')
    torch.manual_seed(2)
    diverse = tiny_agent(monkeypatch, tmp_path, 'human_diverse8')
    assert human.state_dict().keys() == diverse.state_dict().keys()
    for key, value in human.state_dict().items():
        torch.testing.assert_close(value, diverse.state_dict()[key], rtol=0, atol=0)
    features, targets = sample
    targets = auxiliary_fields(targets)
    torch.manual_seed(17)
    hpred = human.forward_train(features, targets)
    torch.manual_seed(17)
    dpred = diverse.forward_train(features, targets)
    torch.testing.assert_close(hpred['proposals'], dpred['proposals'], rtol=0, atol=0)
    torch.testing.assert_close(hpred['pdm_score'], dpred['pdm_score'], rtol=0, atol=0)
    hloss = human.compute_loss(features, targets, hpred)
    dloss = diverse.compute_loss(features, targets, dpred)
    extra = .5 * multi_expert_coverage_loss(dpred['_pseudo_expert_proposals'],
                                           targets['pseudo_experts'], targets['pseudo_expert_mask'])
    torch.testing.assert_close(dloss['loss'], hloss['loss'] + extra)


@pytest.mark.parametrize('checkpointing', [False, True])
def test_bare_learned_pe_matches_joint_action_path_and_checkpoint_restore(checkpointing):
    options = dict(hidden_dim=8, ffn_dim=16, freq_dim=8, num_heads=2,
                   attn_head_dim=4, num_layers=2, use_gradient_checkpointing=checkpointing)
    joint = ActionRegisterDiT(ActionDiT(**options), 12, rope_mode='none', action_pe='learned')
    bare = ActionDiT(**options, rope_mode='none', action_pe='learned')
    bare.load_state_dict({key: joint.state_dict()[key] for key in bare.state_dict()}, strict=True)
    action, registers = torch.randn(2, 3, 8, 3), torch.randn(2, 3, 32, 12)
    time, scene, ego = torch.full((2, 3), 500.), torch.randn(2, 5, 8), torch.randn(2, 8)
    expected, _ = joint(action, registers, time, scene, ego)
    actual = bare(action, time, scene, ego)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    restored = ActionDiT(**options, rope_mode='none', action_pe='learned')
    restored.load_state_dict(bare.state_dict(), strict=True)
    torch.testing.assert_close(restored(action, time, scene, ego), actual, rtol=0, atol=0)


@pytest.mark.parametrize('variant', VARIANTS)
@pytest.mark.parametrize('config_only', [False, True])
def test_training_launcher_keeps_navtrain_and_random_initialization(tmp_path, variant, config_only):
    fake = tmp_path / 'python'
    fake.write_text(f'#!{sys.executable}\nimport json,sys,os\nprint(json.dumps(dict(argv=sys.argv[1:],root=os.environ["NAVSIM_EXP_ROOT"])))\n')
    fake.chmod(0o755)
    env = clean_environment()
    env.update(DRIVOR_PYTHON=str(fake), DRIVOR_NAVTRAIN_RANDOM_PE_OUTPUT_ROOT=str(tmp_path / 'exp'),
               WORLD_SIZE='8', RANK='3', GPU_NUM='8', MASTER_ADDR='dlc-master-0', PAI_JOB_ID='new-five')
    mode = 'train_eval' if config_only else 'training'
    command = ['bash', str(ROOT / f'scripts/training/run_drivor_navtrain_random_pe_{mode}.sh'), variant,
               'train_test_split=navtrain_half', 'agent.config.action_dit.pretrained_path=/wrong',
               'agent.scheduler_args.dataset_size=42555']
    if config_only:
        command += ['--cfg', 'job', '--package', 'agent']
    result = subprocess.run(command, env=env, text=True, capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr
    captured = json.loads(result.stdout); args = captured['argv']
    assert str(ROOT / 'navsim/planning/script/run_training.py') in args
    assert '--config-name=navtrain_random_pe_' + variant in args
    values = dict((key.lstrip('+'), value) for arg in args if '=' in arg for key, value in [arg.split('=', 1)])
    assert values['train_test_split'] == 'navtrain'
    assert values['agent'] == 'drivoR_navtrain_random_pe_' + variant
    assert values['agent.config.action_dit.pretrained_path'] == 'null'
    assert values['agent.scheduler_args.dataset_size'] == '85109'
    assert values['agent.config.long_trajectory_additional_poses'] == '0'
    assert values['agent.num_gpus'] == '64' and values['agent.lr_args.fused'] == 'true'
    assert captured['root'] == str(tmp_path / 'exp')
    if config_only:
        assert 'torch.distributed.run' not in args
        assert args[args.index('--package') + 1] == 'agent'
    else:
        assert '--nnodes=8' in args and '--nproc_per_node=8' in args


@pytest.mark.parametrize('number,variant', enumerate(VARIANTS, 1))
def test_evaluation_launcher_selects_matching_model_and_pins_fp32_seed2(tmp_path, number, variant):
    fake = tmp_path / 'python'
    fake.write_text(f'#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
    fake.chmod(0o755)
    data, metrics = tmp_path / 'data', tmp_path / 'metrics'
    for p in (data / 'navsim_logs/test', data / 'sensor_blobs/test', metrics / 'metadata'):
        p.mkdir(parents=True)
    checkpoint = tmp_path / 'last.ckpt'; checkpoint.touch()
    env = clean_environment()
    env.update(DRIVOR_PYTHON=str(fake), DRIVOR_NAVTRAIN_RANDOM_PE_OUTPUT_ROOT=str(tmp_path / 'exp'),
               OPENSCENE_DATA_ROOT=str(data), NAVSIM_TEST_METRIC_CACHE_PATH=str(metrics), DRIVOR_SCORE_WORKERS='1')
    result = subprocess.run(['bash', str(ROOT / 'scripts/evaluation/run_drivor_navtrain_random_pe_evaluation.sh'),
        str(number), str(checkpoint), '--cfg', 'job', '--package', 'agent',
        'seed=17', 'trainer.params.precision=bf16-mixed'],
        env=env, text=True, capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout)
    assert args[args.index('--package') + 1] == 'agent'
    values = dict((k.lstrip('+'), v.strip("'")) for arg in args if '=' in arg for k, v in [arg.split('=', 1)])
    assert values['agent'] == 'drivoR_navtrain_random_pe_' + variant
    assert values['seed'] == '2' and values['trainer.params.precision'] == '32-true'
    assert values['agent.checkpoint_path'] == str(checkpoint)
