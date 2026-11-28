"""Current full A28 ablations preserve the parent recipe and information flow."""
from copy import deepcopy
from pathlib import Path

from omegaconf import OmegaConf
import pytest
import torch

from navsim.agents.drivoR_action_dit_register.teacher import SharedDinoTargets
from test_a28_reproduction_teachers import config, PRETRAINED, test_launchers_pin_a28_weights_scope_and_seed2_fp32_navtest as check_launchers
from test_action_dit_register import native_model
from test_register_position_ablation import inputs
from navsim.agents.drivoR_action_dit.action_dit import ActionDiT
from navsim.agents.drivoR_action_dit_register.dit import ActionRegisterDiT

VARIANTS=('a28_shared_vit','a28_repeat','a28_register_first','a28_bidirectional',
          'a28_sam1_patch4','a28_sam3_patch4','a28_vjepa2_patch4','a28_vjepa21_patch4')


@pytest.mark.parametrize('variant',VARIANTS)
def test_only_the_requested_future_fields_change(variant):
    base=config('original_pretrained_rope')
    actual=config(variant)
    expected=OmegaConf.to_container(base.agent,resolve=False)
    target=OmegaConf.to_container(actual.agent,resolve=False)
    f=expected['config']['future_register']
    if variant=='a28_shared_vit':f['teacher_mode']='shared'
    if variant=='a28_register_first':f['token_order']='register_first'
    if variant=='a28_bidirectional':f['attention_mode']='bidirectional'
    if 'patch4' in variant:
        family,kind,name={
            'a28_sam1_patch4':('sam1','sam1_patches','sam_vit_l'),
            'a28_sam3_patch4':('sam3','sam3_patches','sam3_official'),
            'a28_vjepa2_patch4':('vjepa2','vjepa2_patches','vjepa2_vit_large'),
            'a28_vjepa21_patch4':('vjepa2_1','vjepa2_1_patches','vjepa2_1_vit_large_384'),
        }[variant]
        f.update(target_kind=kind,teacher_mode='frozen',image_size=[384,384],pooling_grid=[2,2],teacher_batch_size=32)
        f['teacher_backbone']=dict(family=family,model_name=name,model_weights=target['config']['future_register']['teacher_backbone']['model_weights'])
    assert target==expected
    assert actual.runtime.training_data_scope=='navtrain' and not actual.runtime.validation_is_training_subset
    assert actual.agent.scheduler_args.dataset_size==85109
    assert actual.seed==2 and actual.trainer.params.precision=='bf16-mixed'
    assert actual.trainer.params.max_epochs==25 and actual.agent.num_gpus==64
    assert actual.agent.config.action_dit.pretrained_path==PRETRAINED


def test_shared_target_tracks_live_lora_without_a_future_gradient_path():
    torch.manual_seed(12)
    student=native_model()
    rng=torch.get_rng_state().clone()
    teacher=SharedDinoTargets(student,chunk_size=4)
    assert torch.equal(rng,torch.get_rng_state()) and teacher.encoder is student
    assert not list(teacher.parameters())
    image=torch.randint(256,(1,1,8,3,32,32),dtype=torch.uint8)
    valid=torch.ones(1,1,8,dtype=torch.bool)
    before=teacher(image,valid)
    assert not before.requires_grad and all(p.grad is None for p in student.parameters())
    with torch.no_grad():
        student.blocks[0].attn.qkv.v_b.weight.normal_(std=.5)
    after=teacher(image,valid)
    assert (after-before).abs().max()>0 and not after.requires_grad
    teacher.update(student)
    assert int(teacher.updates)==0
    # The same weights remain trainable when used on current-frame features.
    student.forward_features(image[0,0,:1].float()/255)['x_norm_patchtokens'].square().sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in student.parameters() if p.requires_grad)


@pytest.mark.parametrize('order,mode',[('action_first','register_reads_action'),
    ('register_first','register_reads_action'),('action_first','bidirectional')])
def test_continuous_rope_masks_and_output_slices_obey_the_requested_paths(order,mode):
    torch.manual_seed(24)
    base=ActionDiT(hidden_dim=16,ffn_dim=32,freq_dim=8,num_heads=2,attn_head_dim=8,
                   num_layers=2,context_dim=8,use_gradient_checkpointing=False)
    model=ActionRegisterDiT(base,6,token_order=order,attention_mode=mode,rope_mode='continuous').train()
    args=inputs(candidates=2)
    a,r=model(*args)
    assert a.shape==(1,2,8,3) and r.shape==(1,2,32,6)
    ga,gr=torch.autograd.grad(a[0,0,0].sum(),args[:2],retain_graph=True)
    assert not ga[:,1:].any() and not gr[:,1:].any()
    assert bool(gr[:,0].abs().sum()>0)==(mode=='bidirectional')
    ra,=torch.autograd.grad(r[0,0,0].sum(),args[:1])
    assert ra[:,0].abs().sum()>0 and not ra[:,1:].any()


@pytest.mark.parametrize('variant',VARIANTS)
def test_actual_launchers_preserve_full_data_pretraining_and_fixed_navtest_seed(tmp_path,variant):
    check_launchers(tmp_path,variant)
