"""A28 teacher ablations: native registers, fixed targets and matched noise anchors."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
import pytest
import torch
from torch import nn

from navsim.agents.drivoR_action_dit import dinov2_native, model as model_module
from navsim.agents.drivoR_action_dit.loss import DrivoRActionDiTLoss
from navsim.agents.drivoR_action_dit_register import vae_teacher
from navsim.agents.drivoR_action_dit_register.teacher import build_future_teacher
from navsim.agents.drivoR_action_dit_register.patch_teacher import EmaDinoV2Registers, FrozenDinoV2Registers
from navsim.planning.script.run_training_full import prepare_trainval_config
from test_action_dit_register import TinyEncoder, native_model, oracle
from test_diverse8_register import compose as compose_agent, sample
from test_navtrain_random_pe import auxiliary_fields
from test_patch_teachers import TinyDinoV2Encoder, tiny_dinov2
from test_post_training_evaluation_seed import clean_environment

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ('a28_frozen_future', 'a28_frozen_both', 'a28_dino_patch4', 'a28_vae_patch4',
            'a28_dinov2_ema', 'a28_dinov2_frozen', 'a28_trainval')
PRETRAINED = '/cpfs29jb/data/zhaozc/project/FastWam_re/checkpoints/ActionDiT_linear_interp_Wan22_alphascale_256hdim_1024ffn_3outdim.pt'


def config(variant):
    with initialize_config_dir(version_base=None, config_dir=str(ROOT/'navsim/planning/script/config/training')):
        return compose(config_name='gapfill_'+variant, overrides=[
            'train_test_split/scene_filter=all_scenes', 'train_test_split_synthetic/scene_filter=all_scenes'])


@pytest.mark.parametrize('variant', VARIANTS)
def test_pretrained_a28_recipe_and_only_requested_data_scope(variant):
    cfg = config(variant)
    action, future = cfg.agent.config.action_dit, cfg.agent.config.future_register
    trainval = variant == 'a28_trainval'
    assert cfg.seed == 2 and not cfg.auto_resume and cfg.train_ckpt_path is None
    assert cfg.runtime.training_data_scope == ('trainval' if trainval else 'navtrain')
    assert cfg.runtime.validation_is_training_subset == trainval
    assert cfg.agent.scheduler_args.dataset_size == (103288 if trainval else 85109)
    assert cfg.runtime.scheduler_dataset_size_from_data and cfg.runtime.validation_fp32
    assert cfg.trainer.params.max_epochs == 25 and cfg.agent.num_gpus == 64
    assert cfg.trainer.params.devices == cfg.trainer.params.num_nodes == 8
    assert cfg.trainer.params.precision == 'bf16-mixed' and cfg.agent.lr_args.fused
    assert action.pretrained_path == PRETRAINED
    assert (action.hidden_dim, action.ffn_dim, action.num_layers, action.num_heads, action.attn_head_dim) == (256, 1024, 30, 24, 128)
    assert not action.gradient_checkpointing and action.inference_kv_cache and action.num_inference_steps == 10
    assert future.rope_mode == 'continuous' and future.action_pe == 'none'
    assert future.scorer.enabled and future.scorer.fusion == 'project'
    assert future.human_loss_type == 'l1' and future.loss_type == 'velocity'
    assert future.supervision_scope == 'human_and_diverse' and list(future.image_size) == [384, 384]
    assert cfg.agent.config.pseudo_expert.enabled and cfg.agent.config.pseudo_expert.weight == .5
    assert cfg.agent.config.pseudo_expert.loss_type == 'l1' and not cfg.agent.config.multi_gt.enabled
    assert 'hydra' not in cfg.agent  # Search path belongs to the training config, not constructor kwargs.
    if variant in ('a28_dinov2_ema', 'a28_dinov2_frozen'):
        assert future.target_kind == 'dinov2_registers'
    if variant == 'a28_frozen_both':
        assert not cfg.agent.config.image_backbone.use_lora
        assert cfg.agent.config.image_backbone.lora_rank == 0 and future.freeze_current_vit
    if trainval:
        cfg.train_logs = ['train_a', 'shared']; cfg.val_logs = ['shared', 'val_a']
        scope = prepare_trainval_config(cfg)
        assert list(cfg.train_logs) == ['train_a', 'shared', 'val_a']
        assert scope['validation_is_training_subset']


def test_native_dinov3_freeze_preserves_initial_targets_and_current_lora_gradients():
    student = native_model()
    opts = OmegaConf.create(dict(target_kind='dinov3_registers', teacher_mode='ema', ema_decay=.5,
                                teacher_batch_size=2))
    ema = build_future_teacher(student, opts)
    opts.teacher_mode = 'frozen'
    rng = torch.get_rng_state().clone()
    fixed = build_future_teacher(student, opts)
    assert torch.equal(rng, torch.get_rng_state())
    images = torch.randint(256, (1, 1, 8, 3, 32, 32), dtype=torch.uint8)
    valid = torch.ones(1, 1, 8, dtype=torch.bool)
    before = fixed(images, valid)
    torch.testing.assert_close(before, ema(images, valid), rtol=0, atol=0)
    with torch.no_grad():
        student.blocks[0].attn.qkv.q_b.weight.fill_(.2)
    fixed.update(student); ema.update(student)
    fixed.train(True)
    torch.testing.assert_close(fixed(images, valid), before, rtol=0, atol=0)
    assert fixed.updates == 0 and ema.updates == 1
    assert not fixed.training and not fixed.encoder.training
    assert not any(p.requires_grad for p in fixed.parameters())
    assert student.blocks[0].attn.qkv.q_b.weight.requires_grad
    assert not torch.equal(fixed.encoder.blocks[0].attn.qkv.weight, ema.encoder.blocks[0].attn.qkv.weight)


def test_dinov2_targets_select_native_registers_and_frozen_copy_does_not_follow_lora():
    student = tiny_dinov2().eval()
    ema = EmaDinoV2Registers(student, decay=.5, image_size=(32, 32), chunk_size=3)
    fixed = FrozenDinoV2Registers(student, image_size=(32, 32), chunk_size=3)
    images = torch.randint(256, (1, 2, 8, 3, 32, 32), dtype=torch.uint8)
    valid = torch.ones(1, 2, 8, dtype=torch.bool); valid[0, 1, 2] = False
    before = fixed(images, valid)
    frame = (images[0, 0, :1].float()/255. - fixed.pixel_mean)/fixed.pixel_std
    native = fixed.encoder.forward_features(frame)
    torch.testing.assert_close(before[0, 0, 0], native[0, 1:5], rtol=0, atol=0)
    assert before.shape == (1, 2, 8, 4, 16) and not before[~valid].any()
    assert not torch.equal(before[0, 0, 0, 0], native[0, 0])  # CLS must not enter the targets.
    with torch.no_grad():
        student.blocks[0].attn.qkv.linear_b_q.weight.fill_(.2)
    ema.update(student); fixed.update(student)
    torch.testing.assert_close(fixed(images, valid), before, rtol=0, atol=0)
    assert fixed.updates == 0 and ema.updates == 1
    assert not torch.equal(fixed.encoder.blocks[0].attn.qkv.weight, ema.encoder.blocks[0].attn.qkv.weight)
    with pytest.raises(ValueError, match='current-frame DINOv2'):
        build_future_teacher(student, OmegaConf.create(dict(target_kind='dinov2_registers', teacher_mode='ema')),
                             source_family='dinov3')


class TinyNoLoraEncoder(TinyEncoder):
    def __init__(self, options, *args):
        super().__init__(options, *args)
        if not options.use_lora:
            for block in self.model.blocks:
                block.attn.qkv = deepcopy(block.attn.qkv.base)
            self.model.requires_grad_(False)


class TinyVae(nn.Module):
    z_dim = 48

    def single_encode(self, images, device):
        # One time position per independent frame, with a spatial latent grid.
        return images.mean(1, keepdim=True).expand(-1, self.z_dim, -1, -1, -1)[:, :, :, ::4, ::4]


@pytest.mark.parametrize('variant', VARIANTS)
def test_joint_training_noises_the_actual_future_target_and_never_trains_fixed_teachers(monkeypatch, tmp_path, sample, variant):
    raw = config(variant).agent
    cfg = raw.config
    cfg.tf_d_model=8; cfg.tf_d_ffn=16; cfg.proposal_num=4
    cfg.scorer_ref_num=1; cfg.refiner_num_heads=2
    cfg.action_dit.update(dict(hidden_dim=8, ffn_dim=16, freq_dim=8, num_heads=2,
                              attn_head_dim=4, num_layers=2, num_inference_steps=2, pretrained_path=None))
    cfg.pseudo_expert.path=str(tmp_path); cfg.pseudo_expert.fallback_paths=[]
    cfg.future_register.frames_root=str(tmp_path); cfg.future_register.rollouts_root=str(tmp_path)
    cfg.future_register.sensor_blobs_path=str(tmp_path); cfg.future_register.image_size=[32, 32]
    monkeypatch.setattr(model_module, 'DinoV3ImageEncoder', TinyNoLoraEncoder)
    monkeypatch.setattr(model_module, 'NativePatchImageEncoder', TinyDinoV2Encoder)
    monkeypatch.setattr(dinov2_native, 'build_native_dinov2', lambda options: tiny_dinov2().eval())
    monkeypatch.setattr(vae_teacher, 'load_wan_vae', lambda options: TinyVae())
    raw.lr_args = dict(name='AdamW', base_lr=.001, base_batch_size=1)
    raw.scheduler_args = None
    raw.score_worker = None
    agent = instantiate(raw)
    agent.compute_score=oracle
    model = agent._drivor_model
    captured = {}
    model.ema_teacher.register_forward_hook(lambda module, args, output: captured.update(target=output))
    model.action_dit.register_forward_pre_hook(lambda module, args: captured.update(noisy_register=args[1], times=args[2]))
    # Zero noise exposes the exact input anchor; only the flow scale remains.
    monkeypatch.setattr(torch, 'randn_like', lambda value, **kwargs: torch.zeros_like(value))
    features, targets = sample; targets = auxiliary_fields(targets)
    output = agent.forward_train(features, targets)
    sigma = model.schedule.sigma(captured['times'])[..., None, None]
    human_target = captured['target'][:, 0].flatten(1, 2)[:, None].expand_as(captured['noisy_register'])
    torch.testing.assert_close(captured['noisy_register'], (1-sigma)*human_target, rtol=0, atol=0)
    dim = 48 if variant == 'a28_vae_patch4' else 16
    assert output['predicted_registers'].shape == (1, 4, 8, 4, dim)
    losses = agent.compute_loss(features, targets, output)
    assert torch.isfinite(losses['loss'])
    losses['loss'].backward()
    assert all(p.grad is None for p in model.ema_teacher.parameters())
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.action_dit.parameters())
    if variant == 'a28_frozen_both':
        assert not any(p.requires_grad for p in model.image_backbone.native_vit.parameters())
        assert not any('q_a' in n or 'q_b' in n for n, _ in model.image_backbone.native_vit.named_parameters())
        assert model.image_backbone.neck.weight.grad.abs().sum()>0
    else:
        assert any(p.grad is not None for p in model.image_backbone.native_vit.parameters() if p.requires_grad)
    # Exercise the production post-optimizer-step hook, including frozen no-ops.
    optimizer = agent.get_optimizers()[0]
    optimizer.step()
    assert model.ema_teacher.updates == (1 if variant in ('a28_dino_patch4','a28_dinov2_ema','a28_trainval') else 0)
    def forbidden(*args):
        raise AssertionError('Navtest must not encode future ground-truth images')
    monkeypatch.setattr(model.ema_teacher, 'forward', forbidden)
    with torch.no_grad():
        result = agent.eval().forward(features)
    assert result['proposals'].shape == (1, 4, 8, 3)


@pytest.mark.parametrize('variant', VARIANTS)
def test_launchers_pin_a28_weights_scope_and_seed2_fp32_navtest(tmp_path, variant):
    fake = tmp_path/'python'
    fake.write_text(f'#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n'); fake.chmod(0o755)
    data, metrics = tmp_path/'data', tmp_path/'metrics'
    for p in (data/'navsim_logs/test', data/'sensor_blobs/test', metrics/'metadata'):
        p.mkdir(parents=True)
    ckpt = tmp_path/'last.ckpt'; ckpt.touch()
    env = clean_environment()
    env.update(DRIVOR_PYTHON=str(fake), OPENSCENE_DATA_ROOT=str(data), NAVSIM_TEST_METRIC_CACHE_PATH=str(metrics),
               DRIVOR_SCORE_WORKERS='1', DRIVOR_GAPFILL_OUTPUT_ROOT=str(tmp_path/'exp'))
    cmd = ['bash', str(ROOT/'scripts/training/run_drivor_gapfill_train_eval.sh'), variant,
           'train_test_split=navtrain_half', 'agent.config.action_dit.pretrained_path=/wrong',
           '--cfg', 'job', '--package', 'agent']
    r = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=15)
    assert r.returncode == 0, r.stderr
    args = json.loads(r.stdout)
    assert 'train_test_split=navtrain' in args and f'agent.config.action_dit.pretrained_path={PRETRAINED}' in args
    trainval = variant == 'a28_trainval'
    assert any(Path(a).name == ('run_training_full.py' if trainval else 'run_training.py') for a in args)
    assert f'runtime.validation_is_training_subset={str(trainval).lower()}' in args
    assert f'agent.scheduler_args.dataset_size={103288 if trainval else 85109}' in args
    r = subprocess.run(['bash', str(ROOT/'scripts/evaluation/run_drivor_gapfill_evaluation.sh'), variant,
        str(ckpt), 'seed=17', 'trainer.params.precision=bf16-mixed', '--cfg', 'job', '--package', 'agent'],
        env=env, text=True, capture_output=True, timeout=15)
    assert r.returncode == 0, r.stderr
    args = json.loads(r.stdout)
    assert 'seed=2' in args and 'trainer.params.precision=32-true' in args
    assert 'agent.config.action_dit.pretrained_path=null' in args
