"""A28 current native registers: official readout, live gradients and train/test agreement."""
from copy import deepcopy
from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.utils import get_class
from omegaconf import OmegaConf
import pytest
import torch

from navsim.agents.drivoR_action_dit.loss import DrivoRActionDiTLoss
from test_action_dit_dinov3 import encoder_factory
from test_action_dit_register import oracle
from test_diverse8_register import compose as agent_config, sample

ROOT = Path(__file__).resolve().parents[1]
VARIANT = 'a28_current_registers'


@pytest.mark.parametrize('use_lora', [False, True])
@pytest.mark.parametrize('cameras', [1, 2])
def test_current_readout_matches_official_normalized_storage_tokens(encoder_factory, use_lora, cameras):
    make, reference = encoder_factory
    encoder = make(visual_mode='native_registers', cameras=cameras, use_lora=use_lora).eval()
    images = torch.randn(2, cameras, 3, 32, 48)
    with torch.no_grad():
        native = reference.forward_features(images.flatten(0, 1))
        expected = encoder.neck(native['x_storage_tokens']).reshape(2, cameras * 4, 8)
        actual = encoder(images)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    assert actual.shape == (2, cameras * 4, 8)
    assert native['x_norm_patchtokens'].shape[1] == 6
    assert encoder.scene_embeds is None and encoder.num_scene_tokens == 0


def test_readout_switch_preserves_initial_parameters_and_rng(encoder_factory):
    make, _ = encoder_factory
    torch.manual_seed(2)
    patches = make().eval()
    expected_rng = torch.get_rng_state()
    torch.manual_seed(2)
    registers = make(visual_mode='native_registers').eval()
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert patches.state_dict().keys() == registers.state_dict().keys()
    for name, value in patches.state_dict().items():
        torch.testing.assert_close(value, registers.state_dict()[name], rtol=0, atol=0)
    # The same native ViT sequence is encoded, including all patches and CLS.
    images = torch.randn(1, 1, 3, 32, 48)
    with torch.no_grad():
        native = patches.native_vit.forward_features(images[:, 0])
        torch.testing.assert_close(registers(images), patches.neck(native['x_storage_tokens']))
        torch.testing.assert_close(patches(images), patches.neck(native['x_norm_patchtokens']))


def test_config_changes_only_current_readout_and_keeps_full_a28_recipe():
    baseline = OmegaConf.to_container(agent_config('drivoR_gapfill_original_pretrained_rope').config,
                                     resolve=False)
    expected = deepcopy(baseline)
    expected['visual_feature_mode'] = 'native_registers'
    actual = OmegaConf.to_container(agent_config('drivoR_gapfill_' + VARIANT).config, resolve=False)
    assert actual == expected
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / 'navsim/planning/script/config/training')):
        training = compose(config_name='gapfill_' + VARIANT, overrides=[
            'train_test_split/scene_filter=all_scenes',
            'train_test_split_synthetic/scene_filter=all_scenes'])
    assert training.seed == 2 and training.runtime.training_data_scope == 'navtrain'
    assert training.agent.scheduler_args.dataset_size == 85109
    assert training.agent.num_gpus == 64 and training.trainer.params.max_epochs == 25
    assert actual['proposal_num'] == 64 and actual['num_poses'] == 8
    assert actual['future_register']['rope_mode'] == 'continuous'
    assert actual['future_register'].get('teacher_mode', 'ema') == 'ema'
    assert actual['future_register']['scorer']['enabled']


def make_real_encoder_agent(tmp_path, checkpoint='', variant=VARIANT):
    raw = agent_config('drivoR_gapfill_' + variant)
    cfg = raw.config
    cfg.tf_d_model = 8; cfg.tf_d_ffn = 16; cfg.scorer_ref_num = 1; cfg.refiner_num_heads = 2
    cfg.image_size = [48, 32]
    cfg.image_backbone.update(dict(model_name='dinov3_vits16', model_weights=str(tmp_path / 'model.safetensors'),
                                  lora_rank=4, gradient_checkpointing=True, use_grid_mask=False))
    cfg.action_dit.update(dict(hidden_dim=8, ffn_dim=16, freq_dim=8, num_heads=2, attn_head_dim=4,
                              num_layers=2, num_inference_steps=2, pretrained_path=None))
    cfg.future_register.teacher_batch_size = 8
    cfg.pseudo_expert.path = '/absent/GT'
    cfg.future_register.frames_root = '/absent/frames'
    cfg.future_register.rollouts_root = '/absent/videos'
    cfg.future_register.sensor_blobs_path = '/absent/sensors'
    agent = get_class(raw._target_)(cfg, lr_args=dict(name='AdamW', base_lr=.001, base_batch_size=1),
                                  checkpoint_path=checkpoint, loss=DrivoRActionDiTLoss())
    agent.compute_score = oracle
    return agent


def test_complete_a28_model_and_teacher_initialize_identically_before_readout(encoder_factory, tmp_path):
    torch.manual_seed(2)
    baseline = make_real_encoder_agent(tmp_path, variant='original_pretrained_rope')
    rng = torch.get_rng_state()
    torch.manual_seed(2)
    registers = make_real_encoder_agent(tmp_path)
    assert torch.equal(torch.get_rng_state(), rng)
    assert baseline.state_dict().keys() == registers.state_dict().keys()
    for name, value in baseline.state_dict().items():
        torch.testing.assert_close(value, registers.state_dict()[name], rtol=0, atol=0)


def test_real_encoder_training_detach_ema_and_restored_inference(encoder_factory, tmp_path, monkeypatch, sample):
    # Only the official ViT geometry and fixture weights are reduced; the actual
    # current encoder, H+D8 training, EMA teacher, DiT and scorer code all run.
    agent = make_real_encoder_agent(tmp_path).train()
    model = agent._drivor_model
    model.scorer_attention.eval()
    features, targets = sample
    features = dict(features, image=torch.randn(1, 1, 3, 32, 48))
    targets = dict(targets, pseudo_expert_fallback=torch.tensor([False]),
                   diverse_gt_like_mask=torch.zeros_like(targets['pseudo_expert_mask']))
    seen = {}
    model.image_backbone.register_forward_hook(lambda module, args, value: seen.update(scene=value.shape))
    model.action_dit.register_forward_pre_hook(lambda module, args: seen.update(dit_scene=args[3].shape))
    model.scorer_attention.register_forward_pre_hook(lambda module, args: seen.update(score_scene=args[1].shape))
    model.ema_teacher.register_forward_hook(lambda module, args, value: seen.update(teacher=value.shape))
    output = agent.forward_train(features, targets)
    losses = agent.compute_loss(features, targets, output)
    assert seen['scene'] == seen['dit_scene'] == seen['score_scene'] == (1, 4, 8)
    assert output['proposals'].shape == (1, 64, 8, 3)
    assert output['predicted_registers'].shape == (1, 64, 8, 4, 32)
    assert seen['teacher'] == (1, 9, 8, 4, 32) and model.register_count == 32
    # Scoring cannot train either prediction head; scene K/V still trains LoRA.
    losses['final_score_loss'].backward()
    assert all(p.grad is None for p in model.action_dit.parameters())
    assert all(p.grad is None for p in model.ema_teacher.parameters())
    assert model.image_backbone.neck.weight.grad.abs().sum() > 0
    assert model.image_backbone.native_vit.blocks[0].attn.qkv.q_b.weight.grad.abs().sum() > 0
    model.zero_grad(set_to_none=True)
    output = agent.forward_train(features, targets)
    losses = agent.compute_loss(features, targets, output)
    assert torch.isfinite(losses['loss'])
    optimizer = agent.get_optimizers()[0]
    losses['loss'].backward()
    assert model.action_dit.register_head.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.ema_teacher.parameters())
    optimizer.step()
    assert model.ema_teacher.updates == 1
    # Restore the full trained state, then prove test-time future GT is unused.
    checkpoint = tmp_path / 'current_registers.ckpt'
    torch.save({'state_dict': {'agent.' + k: v for k, v in agent.state_dict().items()}}, checkpoint)
    restored = make_real_encoder_agent(tmp_path, str(checkpoint))
    restored.initialize(); restored.eval(); agent.eval()
    monkeypatch.setattr(restored._drivor_model.ema_teacher, 'forward',
                        lambda *args: pytest.fail('Inference must not encode future ground truth'))
    with torch.no_grad():
        torch.manual_seed(2); expected = agent(features)
        torch.manual_seed(2); actual = restored(features)
    torch.testing.assert_close(actual['proposals'], expected['proposals'])
    torch.testing.assert_close(actual['predicted_registers'], expected['predicted_registers'])
    torch.testing.assert_close(actual['pdm_score'], expected['pdm_score'])
    assert restored._drivor_model.encode_scene(features)[0].shape == (1, 4, 8)
