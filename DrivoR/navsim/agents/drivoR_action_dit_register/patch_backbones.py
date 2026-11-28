"""Official pretrained image backbones, read before downstream heads/necks."""
import importlib
from importlib.machinery import ModuleSpec
from pathlib import Path
import sys
from types import ModuleType
from functools import partial

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]


def official_module(package, directory, module):
    """Import official backbone files without initializing unused task pipelines."""
    path = ROOT / 'third_party' / directory / package
    if not path.is_dir():
        raise FileNotFoundError(f'Official {package} source missing: {path}')
    if package not in sys.modules:
        namespace = ModuleType(package)
        namespace.__path__ = [str(path)]
        namespace.__package__ = package
        namespace.__spec__ = ModuleSpec(package, loader=None, is_package=True)
        sys.modules[package] = namespace
    elif str(path) not in list(getattr(sys.modules[package], '__path__', [])):
        raise RuntimeError(f'{package} was imported from a different source checkout')
    return importlib.import_module(package + '.' + module)


def load_release(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Official pretrained teacher checkpoint missing: {path}')
    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if 'model' in state and isinstance(state['model'], dict):
        state = state['model']
    return state


def load_image_trunk(model, state, prefixes, *, regenerated_buffers=()):
    selected = [(p, {k[len(p):]: v for k, v in state.items() if k.startswith(p)}) for p in prefixes]
    selected = [(p, s) for p, s in selected if s]
    if len(selected) != 1:
        raise ValueError('Expected exactly one official image-encoder prefix')
    prefix, tensors = selected[0]
    reference = model.state_dict()
    missing = set(reference) - set(tensors)
    unexpected = set(tensors) - set(reference)
    allowed = {name for name in reference if any(name.endswith(s) for s in regenerated_buffers)}
    if missing - allowed or unexpected:
        raise ValueError(f'Incomplete/mismatched image backbone: missing={sorted(missing - allowed)}, unexpected={sorted(unexpected)}')
    for name in missing:
        tensors[name] = reference[name]
    model.load_state_dict(tensors, strict=True, assign=True)
    return dict(prefix=prefix, loaded_tensors=len(tensors)-len(missing),
                generated_buffers=sorted(missing), ignored_non_encoder_tensors=len(state)-(len(tensors)-len(missing)))


def build_sam1(path):
    native = official_module('segment_anything', 'segment_anything', 'modeling.image_encoder')
    # Official build_sam_vit_l geometry. Preserve checkpoint position tables;
    # only the runtime forward resamples the absolute position map to 24x24.
    model = native.ImageEncoderViT(img_size=1024, patch_size=16, embed_dim=1024, depth=24,
        num_heads=16, mlp_ratio=4, out_chans=256, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), use_abs_pos=True, use_rel_pos=True,
        window_size=14, global_attn_indexes=[5, 11, 17, 23])
    report = load_image_trunk(model, load_release(path), ['image_encoder.'])
    # The image encoder's 256-D neck is downstream of the native 1024-D patches.
    # Load/validate its source tensors, then omit it from the teacher entirely.
    model.neck = nn.Identity()
    report.update(native_dim=1024, depth=24, patch_size=16, readout='last_block_before_neck')
    return model, report


def build_sam3(path, image_size):
    native = official_module('sam3', 'sam3', 'model.vitdet')
    # Exact _create_vit_backbone from the official SAM3 builder: this is a
    # 32-layer 1024-D release backbone, not a fabricated 24-layer ViT-L.
    model = native.ViT(img_size=1008, pretrain_img_size=336, patch_size=14,
        embed_dim=1024, depth=32, num_heads=16, mlp_ratio=4.625, norm_layer='LayerNorm',
        drop_path_rate=.1, qkv_bias=True, use_abs_pos=True, tile_abs_pos=True,
        global_att_blocks=(7, 15, 23, 31), rel_pos_blocks=(), use_rope=True,
        use_interp_rope=True, window_size=24, pretrain_use_cls_token=True,
        retain_cls_token=False, ln_pre=True, ln_post=False, return_interm_layers=False,
        bias_patch_embed=False, compile_mode=None, use_fa3=False, use_rope_real=False)
    report = load_image_trunk(model, load_release(path),
        ['detector.backbone.vision_backbone.trunk.', 'backbone.vision_backbone.trunk.'],
        regenerated_buffers=('.freqs_cis',))
    grid = (int(image_size[1]) // 14, int(image_size[0]) // 14)
    for block in model.blocks:
        if block.window_size == 0:
            # Official RoPE interpolation at the actual image patch grid;
            # local 24x24 attention windows keep their original phases.
            block.attn.input_size = grid
            block.attn._setup_rope_freqs()
    report.update(native_dim=1024, depth=32, patch_size=14, runtime_grid=list(grid),
                  readout='official_final_trunk', absolute_position_rule='official_tiling',
                  rope_rule='official_interpolation_at_runtime_grid')
    return model, report


class NativePatchBackbone(nn.Module):
    def __init__(self, config, image_size=(384, 384)):
        super().__init__()
        self.family = str(config.family)
        self.image_size = tuple(image_size)
        self.dim = 1024
        self.pixel_mean, self.pixel_std = (.485, .456, .406), (.229, .224, .225)
        path = Path(config.model_weights)
        if not path.is_file():
            raise FileNotFoundError(f'Pretrained {self.family} teacher weights missing: {path}')
        if self.family == 'dinov2':
            from navsim.agents.drivoR_action_dit.dinov2_native import build_native_dinov2
            self.encoder = build_native_dinov2(config)
            self.load_report = self.encoder.load_report
        elif self.family == 'dinov3':
            from navsim.agents.drivoR_action_dit.dinov3_image_encoder import build_official_dinov3, load_modelscope_dinov3
            if config.model_name != 'dinov3_vitl16':
                raise ValueError('The frozen DINOv3 teacher uses official ViT-L/16')
            self.encoder = build_official_dinov3(str(config.model_name))
            self.load_report = load_modelscope_dinov3(self.encoder, path)
            self.dim = int(self.encoder.num_features)
        elif self.family == 'sam1':
            if config.model_name != 'sam_vit_l':
                raise ValueError('SAM1 teacher must be official sam_vit_l')
            self.encoder, self.load_report = build_sam1(path)
        elif self.family == 'sam3':
            if config.model_name != 'sam3_official':
                raise ValueError('SAM3 teacher must retain the official release geometry')
            self.encoder, self.load_report = build_sam3(path, self.image_size)
            self.pixel_mean = self.pixel_std = (.5, .5, .5)
        elif self.family in ('vjepa2', 'vjepa2_1'):
            if self.family == 'vjepa2':
                from navsim.agents.drivoR_action_dit.vjepa2_image_encoder import build_official_vjepa2
                self.encoder = build_official_vjepa2(str(config.model_name))
                source_key = 'target_encoder'
            else:
                from navsim.agents.drivoR_action_dit.vjepa2_1_image_encoder import build_official_vjepa21
                self.encoder = build_official_vjepa21(str(config.model_name))
                source_key = 'ema_encoder'
            state = load_file(str(path), device='cpu')
            self.encoder.load_state_dict(state, strict=True, assign=True)
            self.load_report = dict(path=str(path), source_key=source_key, loaded_tensors=len(state))
        else:
            raise ValueError(f'Unknown frozen patch teacher family: {self.family}')
        self.requires_grad_(False)
        self.eval()

    def forward(self, images):
        if tuple(images.shape[-2:]) != self.image_size[::-1]:
            raise ValueError(f'Expected teacher images at [W,H]={self.image_size}')
        h, w = images.shape[-2:]
        if self.family == 'dinov2':
            patches = self.encoder.forward_features(images)[:, self.encoder.num_prefix_tokens:]
            return patches.transpose(1, 2).reshape(len(images), self.dim, h // 14, w // 14)
        if self.family == 'dinov3':
            patches = self.encoder.forward_features(images)['x_norm_patchtokens']
            return patches.transpose(1, 2).reshape(len(images), self.dim, h // 16, w // 16)
        if self.family == 'sam1':
            patches = self.encoder.patch_embed(images)
            position = F.interpolate(self.encoder.pos_embed.permute(0, 3, 1, 2),
                                     size=patches.shape[1:3], mode='bicubic', align_corners=False)
            patches = patches + position.permute(0, 2, 3, 1)
            for block in self.encoder.blocks:
                patches = block(patches)
            return patches.permute(0, 3, 1, 2)
        if self.family == 'sam3':
            return self.encoder(images)[-1]
        if self.family == 'vjepa2':
            # Official image-evaluation adaptation: one image duplicated into
            # one tubelet. Distinct future frames are never mixed together.
            video = images.unsqueeze(2).repeat(1, 1, self.encoder.tubelet_size, 1, 1)
        else:
            # V-JEPA 2.1 has its own pretrained single-image stem/modality.
            video = images.unsqueeze(2)
        patches = self.encoder(video)
        return patches.transpose(1, 2).reshape(len(images), self.dim, h // 16, w // 16)
