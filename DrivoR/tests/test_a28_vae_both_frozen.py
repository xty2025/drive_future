"""Dual frozen VAE: pixel agreement, live neck gradients and full checkpoint path."""
from copy import deepcopy
from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf, open_dict
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from navsim.agents.drivoR_action_dit import model as model_module
from navsim.agents.drivoR_action_dit.vae_image_encoder import WanVaeImageEncoder
from navsim.agents.drivoR_action_dit_register import vae_teacher
from navsim.agents.drivoR_action_dit import vae_image_encoder
from test_action_dit_register import oracle
from test_diverse8_register import sample
from test_navtrain_random_pe import auxiliary_fields

ROOT = Path(__file__).resolve().parents[1]
VARIANT = 'a28_vae_both_frozen_patch4'


class TinyVae(nn.Module):
    z_dim = 48
    upsampling_factor = 16

    def __init__(self):
        super().__init__()
        self.projection = nn.Conv3d(3, self.z_dim, 1, bias=False)
        self.requires_grad_(False)

    def single_encode(self, video, device):
        assert video.shape[2] == 1
        self.last_video = video.detach().clone()
        return F.avg_pool3d(self.projection(video), (1, 16, 16))


def configuration(name=VARIANT):
    with initialize_config_dir(version_base=None, config_dir=str(ROOT/'navsim/planning/script/config/training')):
        return compose(config_name='gapfill_'+name, overrides=[
            'train_test_split/scene_filter=all_scenes',
            'train_test_split_synthetic/scene_filter=all_scenes'])


@pytest.fixture
def fake_vaes(monkeypatch):
    def load(options):
        # Both copies use the same deterministic pretrained state without RNG drift.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            return TinyVae().eval()
    monkeypatch.setattr(vae_teacher, 'load_wan_vae', load)
    monkeypatch.setattr(vae_image_encoder, 'load_wan_vae', load)
    monkeypatch.setattr(model_module, 'DinoV3ImageEncoder', lambda *a, **k: pytest.fail('Dual VAE must not construct a ViT'))


def normalized(pixels):
    mean = torch.tensor([.485, .456, .406]).view(1, 1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225]).view(1, 1, 3, 1, 1)
    return (pixels.float()/255-mean)/std


def test_full_navtrain_recipe_changes_only_current_encoder():
    baseline = configuration('a28_vae_patch4')
    actual = configuration()
    assert actual.seed == 2 and not actual.auto_resume and actual.train_ckpt_path is None
    assert actual.runtime.rank_seeded_training and actual.runtime.validation_fp32
    assert actual.runtime.training_data_scope == 'navtrain' and not actual.runtime.validation_is_training_subset
    assert actual.agent.scheduler_args.dataset_size == 85109
    assert actual.trainer.params.max_epochs == 25
    assert actual.trainer.params.num_nodes == actual.trainer.params.devices == 8
    expected = OmegaConf.to_container(baseline.agent.config, resolve=False)
    got = OmegaConf.to_container(actual.agent.config, resolve=False)
    expected['image_backbone'] = deepcopy(got['image_backbone'])
    assert got == expected
    current, future = actual.agent.config.image_backbone, actual.agent.config.future_register
    assert current.family == future.target_kind == 'wan_vae'
    assert not current.use_lora and current.lora_rank == 0 and not current.finetune
    assert not current.gradient_checkpointing and current.use_grid_mask
    assert future.teacher_mode == 'frozen' and list(future.pooling_grid) == [2, 2]
    assert dict(current.vae) == dict(future.vae)
    assert list(actual.agent.config.image_size) == [1152, 672]
    assert list(future.image_size) == [384, 384]
    assert future.rope_mode == 'continuous' and future.scorer.enabled
    assert actual.agent.config.action_dit.pretrained_path
    assert actual.agent.config.action_dit.inference_kv_cache
    assert not actual.agent.config.action_dit.gradient_checkpointing
    assert actual.agent.config.proposal_num == 64 and actual.agent.config.num_poses == 8


def test_current_and_future_pixels_and_latent_units_agree(fake_vaes):
    cfg = configuration().agent.config.image_backbone
    cfg.use_grid_mask = False
    current = WanVaeImageEncoder(cfg, [32, 32], 48, 1, 0).eval()
    with torch.no_grad():
        current.neck.weight.copy_(torch.eye(48)); current.neck.bias.zero_()
    future = vae_teacher.WanVaeTargets(cfg.vae, pooling_grid=[2, 2], chunk_size=1)
    pixels = torch.randint(256, (1, 1, 3, 32, 32), dtype=torch.uint8)
    actual = current(normalized(pixels))
    expected = future(pixels.unsqueeze(1), torch.ones(1, 1, 1, dtype=torch.bool))[:, 0, 0]
    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=1e-5)
    torch.testing.assert_close(current.encoder.last_video, (pixels[:, 0].float()/127.5-1).unsqueeze(2), atol=2e-7, rtol=1e-5)
    assert actual.shape == (1, 4, 48)
    assert not hasattr(current, 'native_vit')


def test_current_native_spatial_order_cameras_and_stop_grad(fake_vaes):
    cfg = configuration().agent.config.image_backbone
    cfg.use_grid_mask = False
    current = WanVaeImageEncoder(cfg, [48, 32], 8, 2, 0).train()
    images = normalized(torch.randint(256, (2, 2, 3, 32, 48), dtype=torch.uint8)).requires_grad_()
    output = current(images)
    latent = current.encoder.single_encode((images.detach().flatten(0, 1)*current.pixel_std+current.pixel_mean).mul(2).sub(1).unsqueeze(2), images.device)
    expected = current.neck(latent[:, :, 0].flatten(2).transpose(1, 2)).reshape(2, 12, 8)
    torch.testing.assert_close(output, expected)
    output.square().sum().backward()
    assert images.grad is None and all(p.grad is None for p in current.encoder.parameters())
    assert current.neck.weight.grad.abs().sum() > 0
    assert current.training and current.neck.training and current.grid_mask.training and not current.encoder.training
    current.eval(); assert not current.encoder.training and not current.grid_mask.training


@pytest.mark.parametrize('change,match', [
    ({'use_lora': True}, 'without LoRA'), ({'finetune': True}, 'without LoRA'),
    ({'current_patch_pool_grid': [2, 2]}, 'complete native')])
def test_rejects_conflicting_current_encoder_settings(fake_vaes, change, match):
    cfg = configuration().agent.config.image_backbone
    with open_dict(cfg):
        cfg.update(change)
    with pytest.raises(ValueError, match=match):WanVaeImageEncoder(cfg, [32, 32], 8, 1, 0)


def make_agent(tmp_path, checkpoint=''):
    raw = configuration().agent; cfg = raw.config
    cfg.image_size = [32, 32]; cfg.image_backbone.use_grid_mask = False
    cfg.tf_d_model = 8; cfg.tf_d_ffn = 16; cfg.scorer_ref_num = 1; cfg.refiner_num_heads = 2
    cfg.action_dit.update(dict(hidden_dim=8, ffn_dim=16, freq_dim=8, num_heads=2,
        attn_head_dim=4, num_layers=2, num_inference_steps=2, pretrained_path=None))
    cfg.future_register.image_size = [32, 32]; cfg.future_register.teacher_batch_size = 4
    cfg.pseudo_expert.path = str(tmp_path); cfg.pseudo_expert.fallback_paths = []
    cfg.future_register.frames_root = str(tmp_path); cfg.future_register.rollouts_root = str(tmp_path)
    cfg.future_register.sensor_blobs_path = str(tmp_path)
    raw.lr_args = dict(name='AdamW', base_lr=.001, base_batch_size=1)
    raw.scheduler_args = None; raw.score_worker = None; raw.checkpoint_path = checkpoint
    agent = instantiate(raw); agent.compute_score = oracle
    return agent


def test_full_training_optimizer_detach_and_checkpoint_inference(fake_vaes, tmp_path, sample, monkeypatch):
    agent = make_agent(tmp_path).train(); model = agent._drivor_model
    model.scorer_attention.eval()
    features, targets = sample
    features = dict(features, image=normalized(torch.randint(256, (1, 1, 3, 32, 32), dtype=torch.uint8)))
    targets = auxiliary_fields(targets)
    all_frozen = list(model.image_backbone.encoder.parameters())+list(model.ema_teacher.parameters())
    saved = [p.detach().clone() for p in all_frozen]
    optimizer = agent.get_optimizers()[0]
    owned = {id(p) for group in optimizer.param_groups for p in group['params']}
    assert not any(id(p) in owned for p in all_frozen)
    assert not any(p.requires_grad for p in all_frozen)
    assert not any('lora' in n or 'q_a' in n or 'q_b' in n for n, _ in agent.named_parameters())
    output = agent.forward_train(features, targets)
    assert output['proposals'].shape == (1, 64, 8, 3)
    assert output['predicted_registers'].shape == (1, 64, 8, 4, 48)
    losses = agent.compute_loss(features, targets, output)
    losses['final_score_loss'].backward()
    assert model.image_backbone.neck.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.action_dit.parameters())
    assert all(p.grad is None for p in all_frozen)
    agent.zero_grad(set_to_none=True)
    output = agent.forward_train(features, targets)
    losses = agent.compute_loss(features, targets, output)
    assert torch.isfinite(losses['loss'])
    losses['loss'].backward()
    assert model.action_dit.register_head.weight.grad.abs().sum() > 0
    optimizer.step()  # Includes the actual post-step callback, without a native_vit.
    assert model.ema_teacher.updates == 0
    for p, before in zip(all_frozen, saved):torch.testing.assert_close(p, before, rtol=0, atol=0)
    checkpoint = tmp_path/'dual_vae.ckpt'
    torch.save({'state_dict': {'agent.'+k: v for k,v in agent.state_dict().items()}}, checkpoint)
    restored = make_agent(tmp_path, str(checkpoint)); restored.initialize(); restored.eval(); agent.eval()
    monkeypatch.setattr(restored._drivor_model.ema_teacher, 'forward',
                        lambda *a: pytest.fail('Navtest must not encode future ground truth'))
    with torch.no_grad():
        torch.manual_seed(2); expected = agent(features)
        torch.manual_seed(2); actual = restored(features)
    for key in ('proposals', 'predicted_registers', 'pdm_score'):
        torch.testing.assert_close(actual[key], expected[key])

