"""Behavioral contracts for full native LTX/CogVideoX A28 adapters."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from omegaconf import OmegaConf

from navsim.agents.drivoR_action_dit_register.native_video_dit import (
    NativeVideoActionRegisterDiT, ltx_block, cog_block, prefix_attention, split_heads)
from navsim.agents.drivoR_action_dit_register.native_video_schedule import LtxFlowSchedule, CogVideoSchedule
from navsim.agents.drivoR_action_dit_register.native_video_vae import add_ltx_source, NativeVideoVaeTargets
from navsim.agents.drivoR_action_dit_register.losses import register_error


LTX_SOURCE = Path('/cpfs29jb/data/zhaozc/project/FastWam_re/src')
COG_SCHEDULER = dict(num_train_timesteps=1000, beta_start=.00085, beta_end=.012,
    beta_schedule='scaled_linear', prediction_type='v_prediction', rescale_betas_zero_snr=True,
    snr_shift_scale=3., timestep_spacing='trailing', steps_offset=0, set_alpha_to_one=True, clip_sample=False)
LTX_SCHEDULER = dict(num_train_timesteps=1000, shifting=None, sampler='LinearQuadratic')


@pytest.fixture(autouse=True)
def deterministic():
    torch.manual_seed(7)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make_tiny(family, checkpointing=False):
    options = OmegaConf.create(dict(backend=family, hidden_dim=64, ffn_dim=256, num_layers=2,
        num_heads=2, attn_head_dim=32, gradient_checkpointing=checkpointing,
        native_model_path='/tmp/native-video-test', pretrained_path=None, candidate_chunk=2))
    if family == 'ltx':
        if not LTX_SOURCE.exists():
            pytest.skip('User-supplied LTX source is not installed')
        add_ltx_source(LTX_SOURCE)
        from fastwam.models.ltx._vendor.ltx_video.models.transformers.transformer3d import Transformer3DModel
        backbone = Transformer3DModel(num_attention_heads=2, attention_head_dim=32, in_channels=128,
            out_channels=128, num_layers=2, cross_attention_dim=64, caption_channels=32,
            activation_fn='gelu-approximate', attention_bias=True, qk_norm='rms_norm',
            standardization_norm='rms_norm', norm_elementwise_affine=False, norm_eps=1e-6,
            positional_embedding_type='rope', positional_embedding_theta=10000,
            positional_embedding_max_pos=[20, 2048, 2048], timestep_scale_multiplier=1000)
        scheduler = LTX_SCHEDULER
    else:
        from diffusers import CogVideoXTransformer3DModel
        backbone = CogVideoXTransformer3DModel(num_attention_heads=2, attention_head_dim=32,
            in_channels=16, out_channels=16, time_embed_dim=32, text_embed_dim=32, num_layers=2,
            sample_width=4, sample_height=4, sample_frames=9, patch_size=2)
        scheduler = COG_SCHEDULER
    model = NativeVideoActionRegisterDiT(options, 16, 8, (2, 2), (384, 384),
        backbone=backbone, scheduler_config=scheduler)
    # A zero trajectory head would make the leakage check vacuous.
    nn.init.normal_(model.head.weight, std=.1)
    return model


def test_cog_noise_velocity_and_weight_match_official_scheduler():
    schedule = CogVideoSchedule(COG_SCHEDULER)
    clean, noise = torch.randn(4, 3, 2), torch.randn(4, 3, 2)
    times = torch.tensor([0, 243, 637, 999])
    sample = schedule.add_noise(clean, noise, times)
    torch.testing.assert_close(sample, schedule.scheduler.add_noise(clean, noise, times))
    velocity = schedule.scheduler.get_velocity(clean, noise, times)
    torch.testing.assert_close(schedule.prediction_to_clean(velocity, sample, times), clean)
    torch.testing.assert_close(schedule.clean_to_prediction(clean, sample, times), velocity, atol=1e-5, rtol=1e-5)
    prediction = clean[:, None, None] + .25
    truth = clean[:, None, None]
    valid = torch.ones(4, 1, 1, dtype=torch.bool)
    actual = register_error(prediction, truth, valid, times[:, None], schedule, 'velocity')
    expected = .25**2 / (1-schedule.scheduler.alphas_cumprod[times])
    torch.testing.assert_close(actual[:, 0], expected.float(), atol=1e-5, rtol=2e-5)


def test_cog_ddim_step_uses_native_v_prediction():
    schedule = CogVideoSchedule(COG_SCHEDULER)
    times = schedule.inference_timesteps(10, 'cpu')
    sample, velocity = torch.randn(1, 2, 8, 3), torch.randn(1, 2, 8, 3)
    t = times[0].expand(1, 2)
    clean = schedule.prediction_to_clean(velocity, sample, t)
    actual = schedule.step(clean, sample, t, times[1].expand_as(t))
    expected = schedule.scheduler.step(velocity, int(times[0]), sample, eta=0., return_dict=False)[0]
    torch.testing.assert_close(actual, expected)


def test_native_time_distributions_and_scene_shared_timesteps():
    ltx = LtxFlowSchedule(40, LTX_SCHEDULER)
    time = ltx.sample_timesteps(50000, 3, 'cpu')
    logits = torch.logit(time[:, 0])
    assert abs(float(logits.mean()) - (.95+(40-1024)*1.1/3072)) < .02
    assert abs(float(logits.std())-1) < .02
    assert torch.equal(time[:, 0], time[:, 2])
    cog = CogVideoSchedule(COG_SCHEDULER)
    time = cog.sample_timesteps(100000, 3, 'cpu')
    assert time.dtype == torch.long and time.min() == 0 and time.max() == 999
    assert abs(float(time[:, 0].float().mean())-499.5) < 4
    assert torch.equal(time[:, 0], time[:, 2])


def test_ltx_flow_roundtrip_and_euler_without_wan_shift_or_loss_floor():
    schedule = LtxFlowSchedule(40, LTX_SCHEDULER)
    clean, noise = torch.randn(2, 4, 8, 3), torch.randn(2, 4, 8, 3)
    t = torch.tensor([[.025], [.9]]).expand(2, 4)
    sample = schedule.add_noise(clean, noise, t)
    torch.testing.assert_close(schedule.prediction_to_clean(noise-clean, sample, t), clean)
    torch.testing.assert_close(schedule.step(clean, sample, t, torch.zeros_like(t)), clean)
    assert schedule.sigma_min < .025 and torch.equal(schedule.training_weight(t), torch.ones_like(t))


@pytest.mark.parametrize('family', ['ltx', 'cogvideox'])
@pytest.mark.parametrize('checkpointing', [False, True])
def test_full_adapter_future_cannot_change_action_and_future_reads_action(family, checkpointing):
    model = make_tiny(family, checkpointing)
    a = torch.randn(1, 3, 8, 3, requires_grad=True)
    r = torch.randn(1, 3, 32, model.register_dim, requires_grad=True)
    c = torch.randn(1, 4, 16, requires_grad=True)
    e = torch.randn(1, 16)
    t = model.schedule.sample_timesteps(1, 3, 'cpu')
    out_a, out_r = model(a, r, t, c, e)
    changed_a, _ = model(a, r+torch.randn_like(r)*100, t, c, e)
    torch.testing.assert_close(out_a, changed_a, atol=0, rtol=0)
    grad_r = torch.autograd.grad(out_a.sum(), r, retain_graph=True)[0]
    assert torch.count_nonzero(grad_r) == 0
    grad_a, grad_c = torch.autograd.grad(out_r.sum(), (a, c), retain_graph=True)
    assert grad_a.abs().max() > 1e-5 and grad_c.abs().max() > 1e-5
    # Also verify current -> Action is an active path.
    assert torch.autograd.grad(out_a.sum(), c, retain_graph=True)[0].abs().max() > 1e-5
    other = a.detach().clone(); other[:, 1] += 50
    other_a, other_r = model(other, r, t, c, e)
    torch.testing.assert_close(out_a[:, 0], other_a[:, 0], atol=0, rtol=0)
    torch.testing.assert_close(out_r[:, 0], other_r[:, 0], atol=0, rtol=0)
    assert not torch.allclose(out_r[:, 1], other_r[:, 1])


def test_ltx_segmented_block_matches_original_block_with_dense_mask():
    model = make_tiny('ltx')
    block = model.blocks[0]
    x, context = torch.randn(4, 40, 64), torch.randn(2, 4, 64)
    t_mod = torch.randn(4, 1, 384)
    cos, sin = model.backbone.precompute_freqs_cis(model.indices_grid.expand(4, -1, -1))
    actual = ltx_block(block, x, context, t_mod, cos, sin, 8, 2)
    mask = torch.ones(40, 40, dtype=torch.bool); mask[:8, 8:] = False
    expected = block(x, freqs_cis=(cos, sin), attention_mask=mask[None].expand(4, -1, -1),
        encoder_hidden_states=context[:, None].expand(-1, 2, -1, -1).flatten(0, 1), timestep=t_mod)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)


def test_cog_shared_prefix_matches_original_joint_block_and_blocks_reverse_gradient():
    from diffusers.models.attention_processor import CogVideoXAttnProcessor2_0
    model = make_tiny('cogvideox')
    block = model.blocks[0]
    original = deepcopy(block)
    current_len, candidates = 4, 3
    visibility = torch.ones(current_len+40, current_len+40, dtype=torch.bool)
    visibility[:current_len, current_len:] = False
    visibility[current_len:current_len+8, current_len+8:] = False
    class WithMask(CogVideoXAttnProcessor2_0):
        def __call__(self, attn, hidden_states, encoder_hidden_states, attention_mask=None, image_rotary_emb=None):
            return super().__call__(attn, hidden_states, encoder_hidden_states,
                attention_mask=visibility[None].expand(candidates, -1, -1), image_rotary_emb=image_rotary_emb)
    original.attn1.set_processor(WithMask())
    # diffusers 0.32.2's Cog processor passes the text length when preparing a
    # joint mask. Supply the joint length to that utility in this reference;
    # the native norm/QKV/projection/block arithmetic remains untouched.
    prepare_mask = original.attn1.prepare_attention_mask
    original.attn1.prepare_attention_mask = lambda mask, target_length, batch_size: prepare_mask(
        mask, len(visibility), batch_size)
    x = torch.randn(1, candidates, 40, 64, requires_grad=True)
    current = torch.randn(1, current_len, 64, requires_grad=True)
    temb = torch.randn(1, 32)
    actual, actual_current = cog_block(block, x, current, temb, 8, 2)
    expected, expected_current = original(x.flatten(0, 1), current.expand(candidates, -1, -1), temb.expand(candidates, -1))
    torch.testing.assert_close(actual.flatten(0, 1), expected, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(actual_current.expand(candidates, -1, -1), expected_current, atol=2e-5, rtol=2e-5)
    grad = torch.autograd.grad(actual_current.sum(), x, allow_unused=True)[0]
    assert grad is None or torch.count_nonzero(grad) == 0
    # Positive control: ordinary unrestricted native CogVideoX DOES expose the
    # current stream to Action/Future. The zero above must be due to our mask.
    original.attn1.set_processor(CogVideoXAttnProcessor2_0())
    _, visible_current = original(x.flatten(0, 1), current.expand(candidates, -1, -1), temb.expand(candidates, -1))
    assert torch.autograd.grad(visible_current.sum(), x)[0].abs().max() > 1e-5


def test_future_teacher_keeps_time_separate_and_masks_missing_gt(monkeypatch):
    from navsim.agents.drivoR_action_dit_register import native_video_vae as module
    class FakeVae(nn.Module):
        dim = 2
        def encode(self, pixels):
            return F.avg_pool2d(pixels[:, :2], 2)
    monkeypatch.setattr(module, 'NativeVideoVae', lambda options: FakeVae())
    teacher = NativeVideoVaeTargets({}, chunk_size=3)
    pixels = torch.randint(256, (1, 2, 8, 3, 8, 8), dtype=torch.uint8)
    valid = torch.ones(1, 2, 8, dtype=torch.bool); valid[:, 1, 4:] = False
    expected = teacher(pixels, valid)
    assert expected.shape == (1, 2, 8, 4, 2) and not expected.requires_grad
    changed = pixels.clone(); changed[:, 0, 3] = 0
    actual = teacher(changed, valid)
    keep = torch.ones(8, dtype=torch.bool); keep[3] = False
    torch.testing.assert_close(actual[:, 0, keep], expected[:, 0, keep], atol=0, rtol=0)
    assert not torch.equal(actual[:, 0, 3], expected[:, 0, 3])
    assert torch.count_nonzero(actual[:, 1, 4:]) == 0
    teacher.train(True)
    assert not teacher.training and not teacher.encoder.training


def test_native_video_config_inherits_a28_supervision_and_original_width(monkeypatch):
    from hydra import initialize_config_dir, compose
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv('NAVSIM_EXP_ROOT', str(root/'exp'))
    monkeypatch.setenv('OPENSCENE_DATA_ROOT', str(root.parent/'data/navsim'))
    for family, width, layers, heads in [('ltx', 2048, 28, 32), ('cogvideox', 1920, 30, 30)]:
        with initialize_config_dir(version_base=None, config_dir=str(root/'navsim/planning/script/config/training')):
            cfg = compose(config_name=f'gapfill_a28_{family}_2b_vae_both_frozen_patch4', overrides=[
                'train_test_split/scene_filter=all_scenes', 'train_test_split_synthetic/scene_filter=all_scenes'])
        c = cfg.agent.config
        assert c.proposal_num == 64 and c.pseudo_expert.weight == .5
        assert c.future_register.human_loss_type == 'l1' and c.future_register.loss_type == 'velocity'
        assert c.future_register.teacher_mode == 'frozen' and list(c.future_register.pooling_grid) == [2, 2]
        assert c.image_backbone.vae == c.future_register.vae
        assert (c.action_dit.hidden_dim, c.action_dit.num_layers, c.action_dit.num_heads) == (width, layers, heads)
        assert c.action_dit.attn_head_dim == 64 and c.action_dit.pretrained_path == c.action_dit.native_model_path
        assert c.action_dit.train_shift is None and c.action_dit.infer_shift is None
        assert cfg.trainer.params.strategy == 'deepspeed_stage_2'


@pytest.mark.parametrize('family', ['ltx', 'cogvideox'])
def test_native_checkpoint_reload_preserves_predictions(family):
    model = make_tiny(family)
    restored = make_tiny(family)
    restored.load_state_dict(model.state_dict(), strict=True)
    args = (torch.randn(1, 2, 8, 3), torch.randn(1, 2, 32, model.register_dim),
        model.schedule.sample_timesteps(1, 2, 'cpu'), torch.randn(1, 4, 16), torch.randn(1, 16))
    for a, b in zip(model(*args), restored(*args)):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
