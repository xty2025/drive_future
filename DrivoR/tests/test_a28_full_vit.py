"""A28 native full-ViT gradients, whole-backbone EMA and matched launch paths."""
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys

from hydra.utils import instantiate
from omegaconf import OmegaConf
import pytest
from safetensors.torch import save_file
import torch

from navsim.agents.drivoR_action_dit import dinov3_image_encoder as encoder_module
from navsim.agents.drivoR_action_dit_register.teacher import build_future_teacher
from test_a28_reproduction_teachers import config
from test_action_dit_dinov3 import export_hf, tiny_model
from test_action_dit_register import oracle
from test_diverse8_register import sample
from test_navtrain_random_pe import auxiliary_fields
from test_post_training_evaluation_seed import clean_environment


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ('a28_full_vit_ema', 'a28_full_vit_frozen_future')


@pytest.fixture
def native_weights(monkeypatch, tmp_path):
    path = tmp_path/'model.safetensors'
    save_file(export_hf(tiny_model()), str(path))
    monkeypatch.setattr(encoder_module, 'build_official_dinov3', lambda _: tiny_model())
    return path


@pytest.mark.parametrize('variant', VARIANTS)
def test_full_vit_presets_preserve_a28_recipe_and_training_budget(variant):
    actual, baseline = config(variant), config('a28_repeat')
    expected = OmegaConf.to_container(baseline.agent, resolve=False)
    expected['config']['image_backbone'].update(use_lora=False, lora_rank=0, finetune=True)
    expected['config']['future_register'].update(
        teacher_mode='ema' if variant.endswith('ema') else 'frozen', freeze_current_vit=False)
    assert OmegaConf.to_container(actual.agent, resolve=False) == expected
    assert actual.trainer == baseline.trainer and actual.agent.lr_args == baseline.agent.lr_args
    assert actual.agent.scheduler_args == baseline.agent.scheduler_args
    assert actual.seed == 2 and actual.runtime.rank_seeded_training
    assert actual.runtime.training_data_scope == 'navtrain' and not actual.runtime.validation_is_training_subset
    assert actual.agent.scheduler_args.dataset_size == 85109 and actual.trainer.params.max_epochs == 25
    assert not actual.auto_resume and actual.train_ckpt_path is None
    assert actual.agent.config.proposal_num == 64 and actual.agent.config.num_poses == 8


@pytest.mark.parametrize('checkpointing', [False, True])
def test_full_native_encoder_creates_no_lora_and_all_parameters_reach_backward(native_weights, checkpointing):
    options = config(VARIANTS[0]).agent.config.image_backbone
    options.model_weights = str(native_weights)
    options.gradient_checkpointing = checkpointing
    options.use_grid_mask = False
    encoder = encoder_module.DinoV3ImageEncoder(options, [48,32], 8, 1, 0).train()
    assert encoder.full_finetune and not encoder.use_lora
    assert not any(isinstance(m, encoder_module.DinoV3LoRAQV) for m in encoder.modules())
    assert all(p.requires_grad for p in encoder.native_vit.parameters())
    assert not encoder.native_vit.training  # Retain A28's non-random native RoPE behavior.
    image = torch.randn(1,1,3,32,48)
    expected = encoder.neck(encoder.native_vit.forward_features(image[:,0])['x_norm_patchtokens'])
    actual = encoder(image)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    actual.square().mean().backward()
    assert all(p.grad is not None for p in encoder.native_vit.parameters())
    for name in ('patch_embed.proj.weight', 'blocks.0.attn.qkv.weight',
                 'blocks.0.mlp.fc1.weight'):
        assert encoder.native_vit.get_parameter(name).grad.abs().sum() > 0
    # Unmasked official forward explicitly connects mask_token with a zero
    # gradient, so DDP does not encounter an unused trainable parameter.
    assert not encoder.native_vit.mask_token.grad.any()


@pytest.mark.parametrize('mode', ['ema', 'frozen'])
def test_no_lora_teacher_averages_every_native_weight_or_stays_frozen(native_weights, mode):
    options = config(VARIANTS[0]).agent.config.image_backbone
    options.model_weights = str(native_weights)
    student = encoder_module.DinoV3ImageEncoder(options, [32,32], 8, 1, 0).native_vit
    future = OmegaConf.create(dict(target_kind='dinov3_registers', teacher_mode=mode,
                                  ema_decay=.5, teacher_batch_size=2))
    teacher = build_future_teacher(student, future)
    assert not teacher._adapter_names
    assert set(teacher._native_parameter_names) == dict(student.named_parameters()).keys()
    before = deepcopy(teacher.state_dict())
    with torch.no_grad():
        for p in student.parameters():
            p.add_(.25)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        teacher.update(student)
    for name, target in teacher.encoder.named_parameters():
        old = before['encoder.'+name]
        expected = torch.lerp(old, student.get_parameter(name), .5) if mode == 'ema' else old
        torch.testing.assert_close(target, expected, rtol=0, atol=0)
    for name, buffer in teacher.encoder.named_buffers():
        torch.testing.assert_close(buffer, before['encoder.'+name], rtol=0, atol=0)
    assert teacher.updates == (1 if mode == 'ema' else 0)
    pixels = torch.randint(256, (1,1,8,3,32,32), dtype=torch.uint8)
    valid = torch.ones(1,1,8, dtype=torch.bool)
    targets = teacher(pixels, valid)
    assert targets.shape == (1,1,8,4,32) and not targets.requires_grad
    assert not any(p.grad is not None for p in student.parameters())
    teacher.train(True)
    assert not teacher.training and not teacher.encoder.training
    assert not any(p.requires_grad for p in teacher.parameters())
    checkpoint = BytesIO()
    torch.save(teacher.state_dict(), checkpoint)
    checkpoint.seek(0)
    restored = build_future_teacher(student, future)
    restored.load_state_dict(torch.load(checkpoint, weights_only=True), strict=True)
    torch.testing.assert_close(restored(pixels, valid), targets, rtol=0, atol=0)


@pytest.mark.parametrize('variant', VARIANTS)
def test_joint_loss_updates_full_current_vit_and_only_ema_future_after_optimizer(native_weights, tmp_path, sample, variant, monkeypatch):
    raw = config(variant).agent
    cfg = raw.config
    cfg.tf_d_model=8; cfg.tf_d_ffn=16; cfg.proposal_num=4
    cfg.scorer_ref_num=1; cfg.refiner_num_heads=2; cfg.image_size=[32,32]
    cfg.image_backbone.model_weights=str(native_weights); cfg.image_backbone.use_grid_mask=False
    cfg.action_dit.update(dict(hidden_dim=8,ffn_dim=16,freq_dim=8,num_heads=2,
        attn_head_dim=4,num_layers=2,num_inference_steps=2,pretrained_path=None))
    cfg.pseudo_expert.path=str(tmp_path); cfg.pseudo_expert.fallback_paths=[]
    cfg.future_register.frames_root=str(tmp_path); cfg.future_register.rollouts_root=str(tmp_path)
    cfg.future_register.sensor_blobs_path=str(tmp_path); cfg.future_register.image_size=[32,32]
    raw.lr_args=dict(name='AdamW',base_lr=.001,base_batch_size=1)
    raw.scheduler_args=None; raw.score_worker=None
    agent=instantiate(raw); agent.compute_score=oracle
    model=agent._drivor_model; model.scorer_attention.eval()
    before=deepcopy(model.ema_teacher.encoder.state_dict())
    current_before=model.image_backbone.native_vit.patch_embed.proj.weight.detach().clone()
    fields,targets=sample; targets=auxiliary_fields(targets)
    prediction=agent.forward_train(fields,targets)
    assert prediction['predicted_registers'].shape==(1,4,8,4,32)
    losses=agent.compute_loss(fields,targets,prediction)
    assert torch.isfinite(losses['loss'])
    optimizer=agent.get_optimizers()[0]
    params=[p for group in optimizer.param_groups for p in group['params']]
    assert len(params)==len({id(p) for p in params})
    assert {id(p) for p in params}=={id(p) for p in model.parameters() if p.requires_grad}
    losses['loss'].backward()
    assert all(p.grad is not None for p in model.image_backbone.native_vit.parameters())
    assert all(p.grad is None for p in model.ema_teacher.parameters())
    assert model.ema_teacher.updates==0
    optimizer.step()
    assert not torch.equal(current_before,model.image_backbone.native_vit.patch_embed.proj.weight)
    ema=variant.endswith('ema')
    assert model.ema_teacher.updates==(1 if ema else 0)
    for name,p in model.ema_teacher.encoder.named_parameters():
        expected=torch.lerp(before[name],model.image_backbone.native_vit.get_parameter(name),
                            1-model.ema_teacher.decay) if ema else before[name]
        torch.testing.assert_close(p,expected,rtol=0,atol=0)
    monkeypatch.setattr(model.ema_teacher,'forward',lambda *a: pytest.fail('Inference read the future teacher'))
    agent.eval()
    with torch.no_grad():
        result=agent(fields)
    assert result['proposals'].shape==(1,4,8,3)


@pytest.mark.parametrize('number,variant', enumerate(VARIANTS,1))
def test_actual_launcher_selects_full_vit_and_pins_seed2_for_training_and_test(tmp_path,number,variant):
    fake=tmp_path/'python'
    fake.write_text(f'#!{sys.executable}\nimport json,sys\n'
        'from hydra._internal.utils import get_args_parser\n'
        'entry=next(i for i,arg in enumerate(sys.argv) if arg.endswith(".py"))\n'
        'get_args_parser().parse_args(sys.argv[entry+1:])\n'
        'print(json.dumps(sys.argv[1:]))\n')
    fake.chmod(0o755)
    data=tmp_path/'data'; metrics=tmp_path/'metrics'
    for p in (data/'navsim_logs/test',data/'sensor_blobs/test',metrics/'metadata'):p.mkdir(parents=True)
    checkpoint=tmp_path/'last.ckpt'; checkpoint.touch()
    env=clean_environment();env.update(DRIVOR_PYTHON=str(fake),OPENSCENE_DATA_ROOT=str(data),
        NAVSIM_TEST_METRIC_CACHE_PATH=str(metrics),DRIVOR_GAPFILL_OUTPUT_ROOT=str(tmp_path/'exp'),
        NNODES='8',NPROC_PER_NODE='8')
    training=subprocess.run(['bash',str(ROOT/'scripts/training/run_drivor_a28_full_vit_train_eval.sh'),
        str(number),'seed=17','--cfg','job','--resolve'],env=env,text=True,capture_output=True,timeout=20)
    assert training.returncode==0,training.stderr
    args=json.loads(training.stdout)
    assert 'agent=drivoR_gapfill_'+variant in args and '--config-name=gapfill_'+variant in args
    assert [a for a in args if a.startswith('seed=')][-1]=='seed=2'
    assert 'train_test_split=navtrain' in args and 'agent.num_gpus=64' in args
    assert any(a.startswith('agent.config.action_dit.pretrained_path=') and a.endswith('_3outdim.pt') for a in args)
    test=subprocess.run(['bash',str(ROOT/'scripts/evaluation/run_drivor_gapfill_evaluation.sh'),
        variant,str(checkpoint),'seed=17','--cfg','job','--resolve'],env=env,text=True,capture_output=True,timeout=20)
    assert test.returncode==0,test.stderr
    args=json.loads(test.stdout)
    assert 'agent=drivoR_gapfill_'+variant in args
    assert [a for a in args if a.startswith('seed=')][-1]=='seed=2'
    assert 'trainer.params.precision=32-true' in args and 'agent.config.action_dit.pretrained_path=null' in args
