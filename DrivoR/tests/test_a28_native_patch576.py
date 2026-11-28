"""A28 with eight complete native patch grids: readout, wiring and launch paths."""
import json
from pathlib import Path
import subprocess
import sys

from hydra import compose, initialize_config_dir
from hydra.utils import get_class
from omegaconf import OmegaConf, open_dict
import torch

from navsim.agents.drivoR_action_dit import model as model_module
from navsim.agents.drivoR_action_dit.loss import DrivoRActionDiTLoss
from navsim.agents.drivoR_action_dit_register.teacher import build_future_teacher
from test_action_dit_register import TinyEncoder, native_model, oracle
from test_diverse8_register import compose as compose_agent, sample
from test_post_training_evaluation_seed import clean_environment

ROOT = Path(__file__).resolve().parents[1]
VARIANT = 'a28_dino_patch576'


def training_config(variant=VARIANT):
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / 'navsim/planning/script/config/training')):
        return compose(config_name='gapfill_' + variant, overrides=[
            'train_test_split/scene_filter=all_scenes', 'train_test_split_synthetic/scene_filter=all_scenes'])


def test_config_changes_only_the_future_readout_and_activation_recomputation():
    cfg, baseline = training_config(), training_config('a28_repeat')
    expected = baseline.agent.config
    expected.action_dit.gradient_checkpointing = True
    with open_dict(expected.future_register):
        expected.future_register.update(dict(target_kind='dinov3_patches', teacher_mode='ema',
                                             pooling_grid=[24, 24], image_size=[384, 384], teacher_batch_size=32))
    assert OmegaConf.to_container(cfg.agent, resolve=False) == OmegaConf.to_container(baseline.agent, resolve=False)
    assert cfg.agent.config.proposal_num == 64 and cfg.agent.config.future_register.scorer.enabled
    assert cfg.agent.config.future_register.scorer.fusion == 'project'
    assert cfg.agent.config.future_register.rope_mode == 'continuous'
    assert cfg.agent.config.future_register.get('frame_indices') is None
    assert cfg.runtime.training_data_scope == 'navtrain' and cfg.agent.scheduler_args.dataset_size == 85109
    assert cfg.runtime.validation_fp32 and cfg.trainer.params.precision == 'bf16-mixed'
    assert cfg.trainer.params.max_epochs == 25 and cfg.agent.num_gpus == 64
    assert cfg.trainer.params.num_nodes == cfg.trainer.params.devices == 8
    assert cfg.dataloader.params.batch_size == 1 and cfg.dataloader.params.num_workers == 2
    assert cfg.dataloader.params.prefetch_factor == 1
    assert not cfg.auto_resume and cfg.train_ckpt_path is None


def test_all_native_patch_values_survive_readout_with_frame_and_spatial_order_intact():
    options = compose_agent('drivoR_gapfill_' + VARIANT).config.future_register
    teacher = build_future_teacher(native_model(), options)
    pixels = torch.randint(0, 256, (1, 1, 8, 3, 384, 384), dtype=torch.uint8)
    valid = torch.ones(1, 1, 8, dtype=torch.bool)
    native = []
    original = teacher.encoder.forward_features

    def record(images):
        features = original(images)
        native.append(features['x_norm_patchtokens'].clone())
        return features

    teacher.encoder.forward_features = record
    output = teacher(pixels, valid)
    assert output.shape == (1, 1, 8, 576, 16) and not output.requires_grad
    # Compare against the actual native values before target pooling, including every
    # spatial position. A 2x2 reduction or CLS/register readout cannot satisfy this.
    torch.testing.assert_close(output[valid], torch.cat(native), rtol=0, atol=0)
    changed = pixels.clone()
    changed[:, :, 3] = 0
    diff = teacher(changed, valid) - output
    assert diff[:, :, 3].abs().sum() > 0
    diff[:, :, 3] = 0
    assert not diff.any()
    valid[:, :, 5] = False
    masked = teacher(pixels, valid)
    assert not masked[:, :, 5].any()


def test_full_spatial_and_temporal_geometry_trains_and_deploys_without_teacher(monkeypatch, sample, tmp_path):
    raw = compose_agent('drivoR_gapfill_' + VARIANT)
    cfg = raw.config
    # Keep all 8x576 future positions while reducing channel width, depth and
    # candidates. The production scorer's 1.2B projection is audited separately.
    cfg.tf_d_model = 8; cfg.tf_d_ffn = 16; cfg.proposal_num = 1
    cfg.scorer_ref_num = 1; cfg.refiner_num_heads = 2
    cfg.action_dit.update(dict(hidden_dim=8, ffn_dim=16, freq_dim=8, num_heads=2,
                              attn_head_dim=4, num_layers=1, num_inference_steps=2, pretrained_path=None))
    cfg.pseudo_expert.path = str(tmp_path)
    for key in ('frames_root', 'rollouts_root', 'sensor_blobs_path'):
        cfg.future_register[key] = str(tmp_path)
    monkeypatch.setattr(model_module, 'DinoV3ImageEncoder', TinyEncoder)
    agent = get_class(raw._target_)(cfg, lr_args=dict(name='AdamW', base_lr=.001, base_batch_size=1),
                                   loss=DrivoRActionDiTLoss()).train()
    agent.compute_score = oracle
    model = agent._drivor_model
    features, targets = sample
    targets = dict(targets,
        human_future_register_images=torch.randint(0, 256, (1, 8, 3, 384, 384), dtype=torch.uint8),
        future_register_images=torch.randint(0, 256, (1, 8, 8, 3, 384, 384), dtype=torch.uint8))
    output = agent.forward_train(features, targets)
    assert output['predicted_registers'].shape == (1, 1, 8, 576, 16)
    assert model.action_dit.attention_mask.shape == (4616, 4616)
    assert not model.action_dit.attention_mask[:8, 8:].any()
    assert model.action_dit.attention_mask[8:, :8].all()
    assert model.register_score_projection[0].in_features == 8 * 576 * 16
    losses = agent.compute_loss(features, targets, output)
    assert torch.isfinite(losses['loss'])
    losses['loss'].backward()
    assert model.action_dit.register_head.weight.grad.abs().sum() > 0
    assert model.action_dit.blocks[0].self_attn.q.weight.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in model.ema_teacher.parameters())
    agent.eval()
    monkeypatch.setattr(model.ema_teacher, 'forward', lambda *args: (_ for _ in ()).throw(
        AssertionError('Planning inference cannot read future GT/Teacher')))
    with torch.no_grad():
        deployed = agent(features)
    assert deployed['predicted_registers'].shape == (1, 1, 8, 576, 16)
    assert deployed['trajectory'].shape == (1, 8, 3)


def test_production_scorer_projection_dimensions_are_explicit():
    cfg = training_config().agent.config
    with torch.device('meta'):
        projection = torch.nn.Linear(8 * 576 * 1024, cfg.tf_d_model)
    assert projection.weight.shape == (256, 4718592)
    assert sum(parameter.numel() for parameter in projection.parameters()) == 1207959808


def test_dedicated_launcher_selects_patch576_for_training_and_evaluation(tmp_path):
    fake = tmp_path / 'python'
    fake.write_text(f'#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
    fake.chmod(0o755)
    env = clean_environment()
    env.update(DRIVOR_PYTHON=str(fake), DRIVOR_GAPFILL_OUTPUT_ROOT=str(tmp_path / 'exp'))
    result = subprocess.run(['bash', str(ROOT / 'scripts/training/run_drivor_a28_dino_patch576_train_eval.sh'),
        '--cfg', 'job', '--package', 'agent'], env=env, text=True, capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout)
    values = dict((k.lstrip('+'), v) for arg in args if '=' in arg for k, v in [arg.split('=', 1)])
    assert '--config-name=gapfill_' + VARIANT in args
    assert values['agent'] == 'drivoR_gapfill_' + VARIANT
    assert values['train_test_split'] == 'navtrain'
    assert values['dataloader.params.num_workers'] == '2' and values['dataloader.params.prefetch_factor'] == '1'
    assert values['trainer.params.precision'] == 'bf16-mixed'
    # Resolve the actual evaluation wrapper with a recorder instead of Python.
    data, metrics = tmp_path / 'data', tmp_path / 'metrics'
    for path in (data / 'navsim_logs/test', data / 'sensor_blobs/test', metrics / 'metadata'):
        path.mkdir(parents=True)
    checkpoint = tmp_path / 'last.ckpt'; checkpoint.touch()
    env.update(OPENSCENE_DATA_ROOT=str(data), NAVSIM_TEST_METRIC_CACHE_PATH=str(metrics), DRIVOR_SCORE_WORKERS='1')
    result = subprocess.run(['bash', str(ROOT / 'scripts/evaluation/run_drivor_gapfill_evaluation.sh'),
        VARIANT, str(checkpoint), '--cfg', 'job', '--package', 'agent'], env=env,
        text=True, capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout)
    values = dict((k.lstrip('+'), v.strip("'")) for arg in args if '=' in arg for k, v in [arg.split('=', 1)])
    assert values['agent'] == 'drivoR_gapfill_' + VARIANT
    assert values['trainer.params.precision'] == '32-true' and values['seed'] == '2'
