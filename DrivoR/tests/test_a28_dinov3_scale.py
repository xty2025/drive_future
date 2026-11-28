"""Native DINOv3 scale/FFN compatibility, EMA targets and A28 readout contracts."""
from copy import deepcopy
from pathlib import Path

from omegaconf import OmegaConf
import pytest
from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from navsim.agents.drivoR_action_dit import dinov3_image_encoder as encoder_module
from navsim.agents.drivoR_action_dit_register.teacher import EmaDinoRegisters
from test_action_dit_dinov3 import DinoVisionTransformer, export_hf
from test_a28_reproduction_teachers import config

ROOT = Path(__file__).resolve().parents[1]
SCALES = [('vits', 'dinov3_vits16', 384, 12, 6),
          ('vitb', 'dinov3_vitb16', 768, 12, 12),
          ('vithplus', 'dinov3_vith16plus', 1280, 32, 20)]


def tiny_gated(width=32):
    model = DinoVisionTransformer(img_size=32, patch_size=16, embed_dim=width, depth=2,
        num_heads=4, ffn_ratio=6, ffn_layer='swiglu', n_storage_tokens=4,
        layerscale_init=1e-5, mask_k_bias=True, norm_layer='layernormbf16',
        pos_embed_rope_dtype='fp32', pos_embed_rope_rescale_coords=2)
    model.init_weights()
    return model.eval()


def export_gated_hf(model):
    # Start with the established independent attention/norm exporter, replacing
    # its GELU block with the three HF projections of a gated block.
    state = model.state_dict()
    ordinary = DinoVisionTransformer(img_size=32, patch_size=16, embed_dim=model.num_features,
        depth=2, num_heads=4, ffn_ratio=4, n_storage_tokens=4, layerscale_init=1e-5,
        mask_k_bias=True, norm_layer='layernormbf16', pos_embed_rope_dtype='fp32')
    mapped = export_hf(ordinary)
    for key, value in export_hf_attention(model).items():
        mapped[key] = value
    for index in range(2):
        for origin, target in [('w1', 'gate_proj'), ('w2', 'up_proj'), ('w3', 'down_proj')]:
            for kind in ['weight', 'bias']:
                mapped[f'layer.{index}.mlp.{target}.{kind}'] = state[f'blocks.{index}.mlp.{origin}.{kind}'].clone()
    return mapped


def export_hf_attention(model):
    # Use a small ordinary model only as the known attention/norm serialization
    # format; its MLP tensors do not enter the gated source.
    ordinary = DinoVisionTransformer(img_size=32, patch_size=16, embed_dim=model.num_features,
        depth=2, num_heads=4, ffn_ratio=4, n_storage_tokens=4, layerscale_init=1e-5,
        mask_k_bias=True, norm_layer='layernormbf16', pos_embed_rope_dtype='fp32')
    native = ordinary.state_dict()
    native.update({k: v for k, v in model.state_dict().items() if '.mlp.' not in k})
    ordinary.load_state_dict(native)
    return {k: v for k, v in export_hf(ordinary).items() if '.mlp.' not in k}


@pytest.mark.parametrize('scale,name,width,depth,heads', SCALES)
def test_official_scale_uses_native_geometry_and_four_storage_tokens(scale, name, width, depth, heads):
    # Architecture checks allocate no parameters, including the 840M H+ model.
    with torch.device('meta'):
        model = encoder_module.build_official_dinov3(name)
    assert model.num_features == width and len(model.blocks) == depth
    assert model.blocks[0].attn.num_heads == heads
    assert model.n_storage_tokens == 4 and model.patch_embed.patch_size == (16, 16)
    assert hasattr(model.blocks[0].mlp, 'w1') == (scale == 'vithplus')


@pytest.mark.parametrize('scale,name,width,depth,heads', SCALES)
def test_scale_config_changes_only_official_backbone_and_keeps_a28_budget(scale, name, width, depth, heads):
    baseline = config('a28_repeat')
    actual = config('a28_dinov3_' + scale + '_ema')
    expected = OmegaConf.to_container(baseline.agent, resolve=False)
    expected['config']['image_backbone']['model_name'] = name
    expected['config']['image_backbone']['model_weights'] = OmegaConf.to_container(
        actual.agent, resolve=False)['config']['image_backbone']['model_weights']
    assert OmegaConf.to_container(actual.agent, resolve=False) == expected
    assert actual.trainer == baseline.trainer and actual.agent.lr_args == baseline.agent.lr_args
    assert actual.agent.scheduler_args == baseline.agent.scheduler_args
    assert actual.seed == 2 and actual.runtime.rank_seeded_training
    assert actual.runtime.training_data_scope == 'navtrain'
    assert actual.agent.num_gpus == 64 and actual.trainer.params.max_epochs == 25
    assert actual.agent.config.proposal_num == 64 and actual.agent.config.num_poses == 8


def test_hplus_loader_preserves_silu_gate_order_and_all_native_features(tmp_path):
    reference = tiny_gated()
    source = export_gated_hf(reference)
    path = tmp_path / 'gated.safetensors'; save_file(source, str(path))
    loaded = tiny_gated(); report = encoder_module.load_modelscope_dinov3(loaded, path)
    assert report['consumed_tensors'] == len(source)
    tokens = torch.randn(2, 7, reference.num_features)
    gate = F.linear(tokens, source['layer.0.mlp.gate_proj.weight'], source['layer.0.mlp.gate_proj.bias'])
    up = F.linear(tokens, source['layer.0.mlp.up_proj.weight'], source['layer.0.mlp.up_proj.bias'])
    expected = F.linear(F.silu(gate) * up, source['layer.0.mlp.down_proj.weight'],
                        source['layer.0.mlp.down_proj.bias'])
    torch.testing.assert_close(loaded.blocks[0].mlp(tokens), expected)
    wrong = F.linear(F.silu(up) * gate, source['layer.0.mlp.down_proj.weight'],
                     source['layer.0.mlp.down_proj.bias'])
    assert not torch.allclose(expected, wrong)
    image = torch.randn(1, 3, 32, 48)
    with torch.no_grad():
        a, b = reference.forward_features(image), loaded.forward_features(image)
    for key in ['x_storage_tokens', 'x_norm_patchtokens', 'x_norm_clstoken']:
        torch.testing.assert_close(a[key], b[key], rtol=1e-5, atol=1e-6)


def test_gated_current_lora_has_live_gradients_and_future_ema_keeps_ffn_frozen(tmp_path, monkeypatch):
    reference = tiny_gated(48)
    path = tmp_path / 'gated.safetensors'; save_file(export_gated_hf(reference), str(path))
    monkeypatch.setattr(encoder_module, 'build_official_dinov3', lambda _: tiny_gated(48))
    options = config('a28_dinov3_vithplus_ema').agent.config.image_backbone
    options.model_weights = str(path); options.lora_rank = 4; options.use_grid_mask = False
    encoder = encoder_module.DinoV3ImageEncoder(options, [48, 32], 8, 1, 0).train()
    teacher = EmaDinoRegisters(encoder.native_vit, decay=.5, chunk_size=2)
    image = torch.randn(1, 1, 3, 32, 48)
    current = encoder(image); current.square().mean().backward()
    adapter = encoder.native_vit.blocks[0].attn.qkv
    assert current.shape == (1, 6, 8)
    assert adapter.q_b.weight.grad.abs().sum() > 0 and adapter.v_b.weight.grad.abs().sum() > 0
    assert encoder.native_vit.blocks[0].mlp.w1.weight.grad is None
    old_ffn = teacher.encoder.blocks[0].mlp.w1.weight.clone()
    old_qkv = teacher.encoder.blocks[0].attn.qkv.weight.clone()
    with torch.no_grad():
        adapter.q_b.weight.normal_(std=.01); adapter.v_b.weight.normal_(std=.01)
    teacher.update(encoder.native_vit)
    actual = teacher.encoder.blocks[0].attn.qkv.weight
    expected_query = adapter.base.weight[:48] + adapter.q_b.weight @ adapter.q_a.weight
    torch.testing.assert_close(actual[:48], (old_qkv[:48] + expected_query) / 2)
    torch.testing.assert_close(actual[48:96], old_qkv[48:96], rtol=0, atol=0)
    torch.testing.assert_close(teacher.encoder.blocks[0].mlp.w1.weight, old_ffn, rtol=0, atol=0)
    pixels = torch.randint(0, 256, (1, 1, 8, 3, 32, 48), dtype=torch.uint8)
    future = teacher(pixels, torch.ones(1, 1, 8, dtype=torch.bool))
    assert future.shape == (1, 1, 8, 4, 48) and not future.requires_grad
    assert torch.isfinite(future).all() and teacher.updates == 1
