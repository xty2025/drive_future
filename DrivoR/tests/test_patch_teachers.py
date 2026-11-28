"""Pretrained patch-teacher ablations: geometry, EMA, frozen targets and launchers."""
import json
from copy import deepcopy
from pathlib import Path
import subprocess
import sys

from hydra import compose, initialize_config_dir
from hydra.utils import get_class
from omegaconf import OmegaConf
import pytest
import timm
import torch
from torch import nn

from navsim.agents.drivoR.layers.image_encoder.dinov2_lora import LoRA_ViT_timm
from navsim.agents.drivoR_action_dit import model as model_module
from navsim.agents.drivoR_action_dit.loss import DrivoRActionDiTLoss
from navsim.agents.drivoR_action_dit_register import patch_backbones
from navsim.agents.drivoR_action_dit_register.patch_backbones import load_image_trunk
from navsim.agents.drivoR_action_dit_register.patch_teacher import EmaDinoV2Patches, PooledPatchTargets, build_frozen_patch_teacher
from navsim.agents.drivoR_action_dit_register.teacher import build_future_teacher
from test_action_dit_register import TinyEncoder, native_model, oracle
from test_diverse8_register import compose as compose_agent, sample
from test_navtrain_random_pe import auxiliary_fields
from test_post_training_evaluation_seed import clean_environment

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ('dinov2_ema', 'dinov2_frozen', 'sam3_frozen', 'sam1_frozen', 'vjepa2_frozen', 'vjepa21_frozen', 'dinov3_frozen')


def tiny_dinov2():
    model = timm.models.vision_transformer.VisionTransformer(
        img_size=28, patch_size=14, embed_dim=16, depth=2, num_heads=2,
        reg_tokens=4, no_embed_class=True, dynamic_img_size=True, num_classes=0)
    model.patch_embed.img_size = None
    return LoRA_ViT_timm(model, r=2).lora_vit


class TinyDinoV2Encoder(nn.Module):
    def __init__(self, options, image_size, output_dim):
        super().__init__()
        self.model = tiny_dinov2()
        self.neck = nn.Linear(16, output_dim)

    @property
    def native_vit(self):
        return self.model

    def forward(self, images):
        tokens = self.model.forward_features(images[:, 0])[:, self.model.num_prefix_tokens:]
        return self.neck(tokens)


class TinyFrozen(nn.Module):
    dim = 16
    pixel_mean, pixel_std = (0., 0., 0.), (1., 1., 1.)

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.conv = nn.Conv2d(3, 16, 16, 16)

    def forward(self, image):
        return self.conv(image)


@pytest.mark.parametrize('variant', VARIANTS)
def test_full_navtrain_configs_preserve_the_requested_experiment(variant):
    with initialize_config_dir(version_base=None, config_dir=str(ROOT/'navsim/planning/script/config/training')):
        cfg = compose(config_name='navtrain_patch_teacher_' + variant, overrides=[
            'train_test_split/scene_filter=all_scenes', 'train_test_split_synthetic/scene_filter=all_scenes'])
    assert cfg.runtime.training_data_scope == 'navtrain'
    assert not cfg.runtime.validation_is_training_subset
    assert cfg.runtime.scheduler_dataset_size_from_data and cfg.runtime.validation_fp32
    assert cfg.agent.scheduler_args.dataset_size == 85109
    assert cfg.seed == 2 and not cfg.auto_resume and cfg.train_ckpt_path is None
    assert cfg.trainer.params.max_epochs == 25 and cfg.agent.num_gpus == 64
    assert cfg.trainer.params.num_nodes == cfg.trainer.params.devices == 8
    action, future = cfg.agent.config.action_dit, cfg.agent.config.future_register
    assert (action.hidden_dim, action.num_layers, action.num_heads, action.attn_head_dim) == (256, 30, 24, 128)
    assert action.pretrained_path is None and not action.gradient_checkpointing and action.inference_kv_cache
    assert future.rope_mode == 'none' and future.action_pe == 'learned'
    assert list(future.image_size) == [384, 384] and list(future.pooling_grid) == [2, 2]
    assert future.loss_type == 'velocity' and future.scorer.enabled
    assert future.teacher_mode == ('ema' if variant == 'dinov2_ema' else 'frozen')
    assert cfg.agent.config.image_backbone.family == ('dinov2' if variant == 'dinov2_ema' else 'dinov3')
    if variant != 'dinov2_ema':
        assert Path(future.teacher_backbone.model_weights).is_absolute()
    else:
        assert cfg.agent.config.image_backbone.native_dynamic_geometry


def test_spatial_order_invalid_frames_and_temporal_isolation_across_chunks():
    teacher = PooledPatchTargets(nn.Identity(), 3, image_size=(10, 8), chunk_size=3,
                                pixel_mean=(0, 0, 0), pixel_std=(1, 1, 1))
    pixels = torch.arange(2*2*8*3*8*10).remainder(251).to(torch.uint8).reshape(2, 2, 8, 3, 8, 10)
    valid = torch.ones(2, 2, 8, dtype=torch.bool); valid[0, 1, 3] = False
    output = teacher(pixels, valid)
    assert output.shape == (2, 2, 8, 4, 3) and not output[0, 1, 3].any()
    reference = []
    for y in (slice(0, 4), slice(4, 8)):
        for x in (slice(0, 5), slice(5, 10)):
            reference.append(pixels[..., y, x].float().mean((-2, -1))/255.)
    expected = torch.stack(reference, dim=-2); expected[~valid] = 0
    torch.testing.assert_close(output, expected)
    changed = pixels.clone(); changed[1, 0, 6] = 0
    diff = teacher(changed, valid) - output
    assert diff[1, 0, 6].abs().sum() > 0
    diff[1, 0, 6] = 0
    assert not diff.any()
    assert not teacher(pixels, torch.zeros_like(valid)).any()
    with pytest.raises(ValueError, match='uint8'):
        teacher(pixels.float(), valid)


def test_dinov2_ema_tracks_effective_qv_weights_and_native_positions():
    student = tiny_dinov2().eval()
    teacher = EmaDinoV2Patches(student, decay=.5, image_size=(32, 32), chunk_size=3)
    before = teacher.encoder.blocks[0].attn.qkv.weight.detach().clone()
    position = teacher.encoder.pos_embed.detach().clone()
    qkv = student.blocks[0].attn.qkv
    with torch.no_grad():
        qkv.linear_a_q.weight.add_(.2); qkv.linear_b_q.weight.fill_(.1)
        qkv.linear_a_v.weight.sub_(.1); qkv.linear_b_v.weight.fill_(.3)
    teacher.update(student)
    after = teacher.encoder.blocks[0].attn.qkv.weight
    torch.testing.assert_close(after[:16], .5*before[:16]+.5*(qkv.qkv.weight[:16]+qkv.linear_b_q.weight@qkv.linear_a_q.weight))
    torch.testing.assert_close(after[32:], .5*before[32:]+.5*(qkv.qkv.weight[32:]+qkv.linear_b_v.weight@qkv.linear_a_v.weight))
    torch.testing.assert_close(after[16:32], before[16:32], rtol=0, atol=0)
    torch.testing.assert_close(teacher.encoder.pos_embed, position, rtol=0, atol=0)
    pixels = torch.randint(256, (1, 1, 8, 3, 32, 32), dtype=torch.uint8)
    assert teacher(pixels, torch.ones(1, 1, 8, dtype=torch.bool)).shape == (1, 1, 8, 4, 16)
    assert teacher.updates == 1 and not any(p.requires_grad for p in teacher.parameters())
    teacher.train(True)
    assert not teacher.training and not teacher.encoder.training
    with pytest.raises(ValueError, match='current-frame DINOv2'):
        build_future_teacher(student, OmegaConf.create(dict(target_kind='dinov2_patches', teacher_mode='ema')), source_family='dinov3')


def test_frozen_teacher_preserves_trainable_initialization_and_never_updates(monkeypatch):
    monkeypatch.setattr(patch_backbones, 'NativePatchBackbone', TinyFrozen)
    options = OmegaConf.create(dict(teacher_backbone={}, image_size=[32, 32], teacher_batch_size=3, pooling_grid=[2, 2]))
    rng = torch.get_rng_state().clone()
    teacher = build_frozen_patch_teacher(options)
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
    state = {k:v.clone() for k,v in teacher.state_dict().items()}
    teacher.update(nn.Linear(1, 1)); teacher.train(True)
    assert not teacher.encoder.training and not any(p.requires_grad for p in teacher.parameters())
    for key, value in state.items():torch.testing.assert_close(teacher.state_dict()[key], value, rtol=0, atol=0)


def test_frozen_dinov3_matches_initial_ema_but_does_not_follow_student_updates(monkeypatch, tmp_path):
    from navsim.agents.drivoR_action_dit import dinov3_image_encoder as dino
    student = native_model().eval()
    source = deepcopy(student)
    for block in source.blocks:
        block.attn.qkv = deepcopy(block.attn.qkv.base)
    path = tmp_path/'pretrained.safetensors'; path.touch()
    monkeypatch.setattr(dino, 'build_official_dinov3', lambda name: deepcopy(source))
    monkeypatch.setattr(dino, 'load_modelscope_dinov3', lambda model, path: dict(test_pretrained=True))
    options = OmegaConf.create(dict(target_kind='dinov3_patches', teacher_mode='ema', ema_decay=.5,
        teacher_batch_size=2, image_size=[32,32], pooling_grid=[2,2],
        teacher_backbone=dict(family='dinov3', model_name='dinov3_vitl16', model_weights=str(path))))
    ema = build_future_teacher(student, options, source_family='dinov3')
    options.teacher_mode = 'frozen'
    frozen = build_future_teacher(student, options, source_family='dinov3')
    pixels = torch.randint(256,(1,1,8,3,32,32),dtype=torch.uint8)
    valid = torch.ones(1,1,8,dtype=torch.bool)
    before = frozen(pixels, valid)
    torch.testing.assert_close(before, ema(pixels, valid), rtol=0, atol=0)
    weight = frozen.encoder.encoder.blocks[0].attn.qkv.weight
    assert weight.data_ptr() != student.blocks[0].attn.qkv.base.weight.data_ptr()
    with torch.no_grad():
        student.blocks[0].attn.qkv.q_b.weight.fill_(.1)
    ema.update(student); frozen.update(student)
    torch.testing.assert_close(frozen(pixels, valid), before, rtol=0, atol=0)
    assert not torch.equal(ema.encoder.blocks[0].attn.qkv.weight, weight)
    assert frozen.updates == 0 and ema.updates == 1
    assert student.blocks[0].attn.qkv.q_b.weight.requires_grad
    assert not any(p.requires_grad for p in frozen.parameters())


def test_shared_dinov3_patch_mode_remains_unsupported():
    options = OmegaConf.create(dict(target_kind='dinov3_patches', teacher_mode='shared'))
    with pytest.raises(ValueError, match='Shared-ViT ablations keep the native register targets'):
        build_future_teacher(None, options, source_family='dinov3')


def test_missing_pretrained_tensor_cannot_leave_random_teacher_weights():
    model = nn.Linear(3, 4)
    with pytest.raises(ValueError, match='Incomplete'):
        load_image_trunk(model, {'encoder.weight': torch.ones(4, 3)}, ['encoder.'])
    report = load_image_trunk(model, {'encoder.weight': torch.ones(4, 3), 'encoder.bias': torch.zeros(4),
                                    'segmentation_head.weight': torch.ones(2, 4)}, ['encoder.'])
    assert report['ignored_non_encoder_tensors'] == 1
    assert torch.equal(model.weight, torch.ones(4, 3))


@pytest.mark.parametrize('variant', VARIANTS)
def test_actual_model_training_and_teacher_free_inference(monkeypatch, tmp_path, sample, variant):
    raw = compose_agent('drivoR_navtrain_patch_teacher_' + variant)
    cfg = raw.config
    cfg.tf_d_model=8; cfg.tf_d_ffn=16; cfg.proposal_num=4
    cfg.scorer_ref_num=1; cfg.refiner_num_heads=2
    cfg.action_dit.update(dict(hidden_dim=8, ffn_dim=16, freq_dim=8, num_heads=2,
                              attn_head_dim=4, num_layers=2, num_inference_steps=2))
    cfg.pseudo_expert.path=str(tmp_path); cfg.pseudo_expert.fallback_paths=[]
    cfg.future_register.frames_root=str(tmp_path); cfg.future_register.rollouts_root=str(tmp_path)
    cfg.future_register.sensor_blobs_path=str(tmp_path); cfg.future_register.image_size=[32, 32]
    monkeypatch.setattr(model_module, 'DinoV3ImageEncoder', TinyEncoder)
    monkeypatch.setattr(model_module, 'NativePatchImageEncoder', TinyDinoV2Encoder)
    monkeypatch.setattr(patch_backbones, 'NativePatchBackbone', TinyFrozen)
    agent = get_class(raw._target_)(cfg, lr_args=dict(name='AdamW', base_lr=.001, base_batch_size=1), loss=DrivoRActionDiTLoss())
    agent.compute_score=oracle
    features, targets=sample; targets=auxiliary_fields(targets)
    output=agent.forward_train(features,targets)
    losses=agent.compute_loss(features,targets,output)
    assert torch.isfinite(losses['loss']) and output['predicted_registers'].shape==(1,4,8,4,16)
    losses['loss'].backward()
    model=agent._drivor_model
    assert model.action_dit.action_position_embedding.grad.abs().sum()>0
    assert all(p.grad is None for p in model.ema_teacher.parameters())
    if variant == 'dinov3_frozen':
        assert any(p.grad is not None and p.grad.abs().sum()>0
                   for p in model.image_backbone.native_vit.parameters() if p.requires_grad)
    def forbidden(*args):raise AssertionError('Deployment must not execute the future teacher')
    monkeypatch.setattr(model.ema_teacher,'forward',forbidden)
    with torch.no_grad():
        prediction=agent.eval().forward(features)
    assert prediction['proposals'].shape==(1,4,8,3)


@pytest.mark.parametrize('number,variant', enumerate(VARIANTS,1))
def test_launcher_pins_full_navtrain_and_seed2_fp32_eval(tmp_path, number, variant):
    fake=tmp_path/'python'
    fake.write_text(f'#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n'); fake.chmod(0o755)
    data,metrics=tmp_path/'data',tmp_path/'metrics'
    for p in [data/'navsim_logs/test',data/'sensor_blobs/test',metrics/'metadata']:p.mkdir(parents=True)
    checkpoint=tmp_path/'last.ckpt';checkpoint.touch()
    env=clean_environment()
    env.update(DRIVOR_PYTHON=str(fake),OPENSCENE_DATA_ROOT=str(data),NAVSIM_TEST_METRIC_CACHE_PATH=str(metrics),
               DRIVOR_SCORE_WORKERS='1',DRIVOR_NAVTRAIN_PATCH_TEACHER_OUTPUT_ROOT=str(tmp_path/'exp'))
    train=subprocess.run(['bash',str(ROOT/'scripts/training/run_drivor_navtrain_patch_teacher_train_eval.sh'),str(number),
        'train_test_split=navtrain_half','agent.config.action_dit.pretrained_path=/wrong','--cfg','job','--package','agent'],
        env=env,text=True,capture_output=True,timeout=15)
    assert train.returncode==0,train.stderr
    args=json.loads(train.stdout)
    assert 'agent=drivoR_navtrain_patch_teacher_'+variant in args and 'train_test_split=navtrain' in args
    assert 'agent.config.action_dit.pretrained_path=null' in args and 'agent.scheduler_args.dataset_size=85109' in args
    evaluate=subprocess.run(['bash',str(ROOT/'scripts/evaluation/run_drivor_navtrain_patch_teacher_evaluation.sh'),str(number),
        str(checkpoint),'seed=17','trainer.params.precision=bf16-mixed','--cfg','job','--package','agent'],
        env=env,text=True,capture_output=True,timeout=15)
    assert evaluate.returncode==0,evaluate.stderr
    args=json.loads(evaluate.stdout)
    assert 'agent=drivoR_navtrain_patch_teacher_'+variant in args
    assert 'seed=2' in args and 'trainer.params.precision=32-true' in args
