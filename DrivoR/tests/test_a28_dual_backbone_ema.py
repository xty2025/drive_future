"""A28 dual-backbone EMA: effective LoRA weights, native grids and objectives."""
from copy import deepcopy
from io import BytesIO
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import pytest
import torch
from torch import nn

from navsim.agents.drivoR_action_dit.dinov3_image_encoder import DinoV3LoRAQV
from navsim.agents.drivoR_action_dit.sam_image_encoder import Sam3TrainableMlp, configure_sam3_geometry, enable_sam3_autograd, sam_native_patches
from navsim.agents.drivoR_action_dit_register.patch_backbones import official_module
from navsim.agents.drivoR_action_dit_register.patch_teacher import EmaNativePatchTargets
from navsim.agents.drivoR_action_dit_register.teacher import build_future_teacher
from test_action_dit_vjepa2 import tiny_model as tiny_vjepa2
from test_action_dit_vjepa2_1 import tiny_model as tiny_vjepa21

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ('a28_d8_weight1', 'a28_dinov2_ema_patch4', 'a28_sam1_both_ema_patch4',
            'a28_sam3_both_ema_patch4', 'a28_vjepa2_both_ema_patch4',
            'a28_vjepa21_both_ema_patch4', 'a27_repeat')


def config(variant):
    with initialize_config_dir(version_base=None, config_dir=str(ROOT/'navsim/planning/script/config/training')):
        return compose(config_name='gapfill_'+variant, overrides=[
            'train_test_split/scene_filter=all_scenes', 'train_test_split_synthetic/scene_filter=all_scenes'])


@pytest.mark.parametrize('variant', VARIANTS)
def test_requested_ablation_preserves_a28_training_and_initialization(variant):
    actual, base = config(variant), config('original_pretrained_rope')
    assert actual.seed == 2 and not actual.auto_resume and actual.train_ckpt_path is None
    assert actual.runtime.training_data_scope == 'navtrain' and not actual.runtime.validation_is_training_subset
    assert actual.runtime.validation_fp32 and actual.agent.scheduler_args.dataset_size == 85109
    assert actual.trainer.params.max_epochs == 25 and actual.agent.num_gpus == 64
    assert actual.trainer.params.devices == actual.trainer.params.num_nodes == 8
    a, f = actual.agent.config.action_dit, actual.agent.config.future_register
    assert a == base.agent.config.action_dit
    assert a.pretrained_path and not a.gradient_checkpointing and a.inference_kv_cache
    assert f.rope_mode == 'continuous' and f.action_pe == 'none'
    assert f.loss_type == 'velocity' and f.supervision_scope == 'human_and_diverse'
    assert f.human_loss_type == 'l1' and f.loss_weight == 1
    assert f.scorer.enabled == (variant != 'a27_repeat')
    assert actual.agent.config.pseudo_expert.weight == (1.0 if variant == 'a28_d8_weight1' else .5)
    assert f.get('teacher_mode', 'ema') == 'ema'
    expected = OmegaConf.to_container(base.agent, resolve=False)
    observed = OmegaConf.to_container(actual.agent, resolve=False)
    if variant == 'a28_d8_weight1':
        expected['config']['pseudo_expert']['weight'] = 1.0
    elif variant == 'a27_repeat':
        expected['config']['future_register']['scorer']['enabled'] = False
    else:
        expected['config']['image_backbone'] = observed['config']['image_backbone']
        expected['config']['future_register'].update(target_kind=f.target_kind, teacher_mode='ema',
            image_size=[384,384], pooling_grid=[2,2], teacher_batch_size=32)
        assert actual.agent.config.image_backbone.use_lora and actual.agent.config.image_backbone.lora_rank == 32
    assert expected == observed


def tiny_sam(family):
    if family == 'sam1':
        native = official_module('segment_anything', 'segment_anything', 'modeling.image_encoder')
        model = native.ImageEncoderViT(img_size=32, patch_size=16, embed_dim=48, depth=2,
            num_heads=4, out_chans=8, use_abs_pos=True, use_rel_pos=True,
            window_size=2, global_attn_indexes=[1])
        model.neck = nn.Identity()
        return model
    native = official_module('sam3', 'sam3', 'model.vitdet')
    model = native.ViT(img_size=56, pretrain_img_size=28, patch_size=14,
        embed_dim=48, depth=2, num_heads=4, mlp_ratio=4, use_abs_pos=True,
        tile_abs_pos=True, rel_pos_blocks=(), global_att_blocks=(1,), use_rope=True, use_interp_rope=True,
        window_size=2, pretrain_use_cls_token=False, retain_cls_token=False,
        ln_pre=True, ln_post=False, return_interm_layers=False, use_fa3=False)
    configure_sam3_geometry(model, [84,56])
    enable_sam3_autograd(model)
    return model


def student_for(family):
    model = tiny_sam(family) if family in ('sam1','sam3') else (tiny_vjepa2() if family == 'vjepa2' else tiny_vjepa21())
    model.requires_grad_(False)
    for block in model.blocks:
        block.attn.qkv = DinoV3LoRAQV(block.attn.qkv, 4)
    return model.eval()


@pytest.mark.parametrize('family', ('sam1','sam3','vjepa2','vjepa2_1'))
def test_ema_averages_effective_qv_weights_without_future_gradients_or_frame_mixing(family):
    student = student_for(family)
    size = 28 if family == 'sam3' else 32
    teacher = EmaNativePatchTargets(student, family=family, decay=.5,
        image_size=(size,size), chunk_size=3, pooling_grid=(2,2))
    qkv = student.blocks[0].attn.qkv
    before = teacher.encoder.blocks[0].attn.qkv.weight.clone()
    width = qkv.in_features
    with torch.no_grad():
        qkv.q_a.weight.add_(.2); qkv.q_b.weight.fill_(.1)
        qkv.v_a.weight.sub_(.1); qkv.v_b.weight.fill_(.3)
    teacher.update(student)
    after = teacher.encoder.blocks[0].attn.qkv.weight
    torch.testing.assert_close(after[:width], .5*before[:width]+.5*(qkv.base.weight[:width]+qkv.q_b.weight@qkv.q_a.weight))
    torch.testing.assert_close(after[2*width:], .5*before[2*width:]+.5*(qkv.base.weight[2*width:]+qkv.v_b.weight@qkv.v_a.weight))
    torch.testing.assert_close(after[width:2*width], before[width:2*width], rtol=0, atol=0)
    assert teacher.updates == 1 and not any(p.requires_grad for p in teacher.parameters())
    assert all(p.grad is None for p in student.parameters())
    pixels = torch.randint(256,(1,2,8,3,size,size),dtype=torch.uint8)
    valid = torch.ones(1,2,8,dtype=torch.bool); valid[0,1,3]=False
    targets = teacher(pixels,valid)
    assert targets.shape == (1,2,8,4,48) and not targets.requires_grad and not targets[~valid].any()
    changed=pixels.clone(); changed[0,0,6]=0
    difference=teacher(changed,valid)-targets
    assert difference[0,0,6].abs().sum()>0
    difference[0,0,6]=0
    assert not difference.any()
    checkpoint = BytesIO()
    torch.save(teacher.state_dict(), checkpoint)
    checkpoint.seek(0)
    restored = EmaNativePatchTargets(student, family=family, decay=.5,
        image_size=(size,size), chunk_size=3, pooling_grid=(2,2))
    restored.load_state_dict(torch.load(checkpoint, weights_only=True), strict=True)
    torch.testing.assert_close(restored(pixels,valid), targets, rtol=0, atol=0)
    assert restored.updates == teacher.updates
    teacher.train(True)
    assert not teacher.training and not teacher.encoder.training
    if family == 'sam3':
        current=student.blocks[-1].attn
        future=teacher.encoder.blocks[-1].attn
        assert current.input_size == (4,6) and future.input_size == (2,2)
        assert current.freqs_cis.shape[0] == 24 and future.freqs_cis.shape[0] == 4


@pytest.mark.parametrize('family', ('sam1','sam3'))
def test_checkpointed_sam_readout_matches_official_trunk_and_current_lora_has_gradients(family):
    student = student_for(family)
    size = (56,84) if family == 'sam3' else (32,32)
    images = torch.randn(1,3,*size)
    with torch.no_grad():
        reference = student(images)
        if family == 'sam3': reference = reference[-1]
    actual = sam_native_patches(student,images,family,gradient_checkpointing=True)
    torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-6)
    actual.square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in student.parameters() if p.requires_grad)
    assert all(p.grad is None for p in student.parameters() if not p.requires_grad)


@pytest.mark.parametrize('family', ('sam1','sam3','vjepa2','vjepa2_1'))
def test_ema_rejects_a_different_current_encoder_family(family):
    target = family+'_patches'
    with pytest.raises(ValueError, match='same current-frame backbone family'):
        build_future_teacher(None, OmegaConf.create(dict(target_kind=target,teacher_mode='ema')), source_family='dinov3')


def test_sam3_mlp_keeps_pretrained_tensors_and_supports_input_gradients_in_fp32():
    native = official_module('sam3', 'sam3', 'model.vitdet')
    source = native.Mlp(48, hidden_features=192).eval().requires_grad_(False)
    state = deepcopy(source.state_dict())
    compatible = Sam3TrainableMlp(source).eval()
    assert compatible.state_dict().keys() == state.keys()
    for name, value in compatible.state_dict().items():
        torch.testing.assert_close(value, state[name], rtol=0, atol=0)
    inputs = torch.randn(2,3,48, requires_grad=True)
    expected = source.fc2(source.act(source.fc1(inputs)))
    actual = compatible(inputs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.dtype == torch.float32
    actual.square().mean().backward()
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all() and inputs.grad.abs().sum()>0
    assert all(p.grad is None for p in compatible.parameters())
