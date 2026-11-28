"""Independent frozen patch teachers and the effective-weight DINOv2 EMA."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from navsim.agents.drivoR.layers.image_encoder.dinov2_lora import _LoRA_qkv_timm


class PooledPatchTargets(nn.Module):
    def __init__(self, encoder, dim, *, image_size=(384, 384), pooling_grid=(2, 2),
                 chunk_size=32, pixel_mean=(.485, .456, .406), pixel_std=(.229, .224, .225)):
        super().__init__()
        self.encoder = encoder.requires_grad_(False)
        self.dim = int(dim)
        self.image_size = tuple(int(v) for v in image_size)
        self.pooling_grid = tuple(int(v) for v in pooling_grid)
        self.chunk_size = int(chunk_size)
        if len(self.pooling_grid) != 2 or min(self.pooling_grid) < 1 or self.chunk_size < 1:
            raise ValueError('Positive spatial pooling grid and teacher batch size required')
        self.register_count = self.pooling_grid[0] * self.pooling_grid[1]
        self.register_buffer('updates', torch.zeros((), dtype=torch.long))
        self.register_buffer('pixel_mean', torch.tensor(pixel_mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('pixel_std', torch.tensor(pixel_std).view(1, 3, 1, 1), persistent=False)
        self.train(False)

    def train(self, mode=True):
        super().train(False)
        self.encoder.eval()
        return self

    def update(self, student):
        pass  # A frozen teacher is independent of the current-frame encoder.

    def native_patches(self, images):
        return self.encoder(images)

    def frame_values(self, images):
        grid = self.native_patches(images)
        if grid.ndim != 4 or grid.shape[:2] != (len(images), self.dim):
            raise ValueError('Native teacher patches must be [N,feature_dim,grid_h,grid_w]')
        return F.adaptive_avg_pool2d(grid, self.pooling_grid).flatten(2).transpose(1, 2)

    @torch.no_grad()
    def forward(self, pixels, valid):
        if pixels.ndim != 6 or pixels.shape[2:4] != (8, 3) or tuple(valid.shape) != tuple(pixels.shape[:3]):
            raise ValueError('Expected pixels [B,K,8,3,H,W] and frame validity [B,K,8]')
        if pixels.dtype != torch.uint8 or tuple(pixels.shape[-2:]) != self.image_size[::-1]:
            raise ValueError(f'Future teacher requires uint8 RGB at [W,H]={self.image_size}')
        valid = valid.bool()
        output = torch.zeros(*valid.shape, self.register_count, self.dim,
                             device=pixels.device, dtype=torch.float32)
        frames = pixels[valid]
        values = []
        for start in range(0, len(frames), self.chunk_size):
            images = frames[start:start + self.chunk_size].float() / 255.
            images = (images - self.pixel_mean) / self.pixel_std
            with torch.autocast(device_type=pixels.device.type,
                                enabled=torch.is_autocast_enabled(pixels.device.type),
                                dtype=torch.get_autocast_dtype(pixels.device.type), cache_enabled=False):
                tokens = self.frame_values(images)
            values.append(tokens.float())
        if values:
            output[valid] = torch.cat(values)
        return output


class EmaDinoV2Patches(PooledPatchTargets):
    def __init__(self, student, *, decay=.999, **kwargs):
        encoder = deepcopy(student)
        self.decay = float(decay)
        if not 0 <= self.decay < 1:
            raise ValueError('EMA decay must be in [0,1)')
        self._adapter_names = []
        for name, module in student.named_modules():
            if not isinstance(module, _LoRA_qkv_timm):
                continue
            if not isinstance(module.layernorm_q, nn.Identity) or not isinstance(module.layernorm_v, nn.Identity):
                raise ValueError('Effective-weight EMA requires unnormalized Q/V LoRA')
            if not isinstance(module.linear_a_k, nn.Identity):
                raise ValueError('The DINOv2 ablation keeps native K weights')
            merged = deepcopy(module.qkv)
            with torch.no_grad():
                width = module.dim
                merged.weight[:width].add_(module.linear_b_q.weight @ module.linear_a_q.weight)
                merged.weight[2 * width:].add_(module.linear_b_v.weight @ module.linear_a_v.weight)
            parent, child = name.rsplit('.', 1)
            setattr(encoder.get_submodule(parent), child, merged)
            self._adapter_names.append(name)
        super().__init__(encoder, student.num_features, **kwargs)

    def native_patches(self, images):
        tokens = self.encoder.forward_features(images)[:, self.encoder.num_prefix_tokens:]
        ph, pw = self.encoder.patch_embed.patch_size
        return tokens.transpose(1, 2).reshape(len(images), self.dim, images.shape[-2] // ph, images.shape[-1] // pw)

    @torch.no_grad()
    def update(self, student):
        for name in self._adapter_names:
            source, target = student.get_submodule(name), self.encoder.get_submodule(name)
            width = source.dim
            with torch.autocast(device_type=target.weight.device.type, enabled=False):
                query = source.qkv.weight[:width].float() + source.linear_b_q.weight.float() @ source.linear_a_q.weight.float()
                value = source.qkv.weight[2 * width:].float() + source.linear_b_v.weight.float() @ source.linear_a_v.weight.float()
                target.weight[:width].lerp_(query.to(target.weight.dtype), 1 - self.decay)
                target.weight[2 * width:].lerp_(value.to(target.weight.dtype), 1 - self.decay)
        self.updates.add_(1)


class EmaDinoV2Registers(EmaDinoV2Patches):
    """DINOv2 ViT-L/reg4: final normalized native registers, excluding CLS/patches."""

    def __init__(self, student, **kwargs):
        super().__init__(student, pooling_grid=(2, 2), **kwargs)
        if (self.encoder.num_prefix_tokens != 5 or self.encoder.reg_token is None
                or self.encoder.reg_token.shape[1] != 4):
            raise ValueError('DINOv2 native-register targets require exactly four pretrained registers')

    def frame_values(self, images):
        return self.encoder.forward_features(images)[:, 1:5]


class EmaNativePatchTargets(PooledPatchTargets):
    """SAM/V-JEPA patch targets follow EMA of effective current Q/V weights."""

    def __init__(self, student, *, family, decay=.999, **kwargs):
        from navsim.agents.drivoR_action_dit.dinov3_image_encoder import DinoV3LoRAQV
        self.family, self.decay = str(family), float(decay)
        if self.family not in ('sam1', 'sam3', 'vjepa2', 'vjepa2_1') or not 0 <= self.decay < 1:
            raise ValueError('Expected a supported SAM/V-JEPA family and EMA decay in [0,1)')
        encoder = deepcopy(student)
        self._adapter_names = []
        for name, module in student.named_modules():
            if not isinstance(module, DinoV3LoRAQV):
                continue
            merged = deepcopy(module.base)
            with torch.no_grad(), torch.autocast(device_type=merged.weight.device.type, enabled=False):
                width = module.in_features
                merged.weight[:width].add_((module.q_b.weight.float() @ module.q_a.weight.float()).to(merged.weight.dtype))
                merged.weight[2 * width:].add_((module.v_b.weight.float() @ module.v_a.weight.float()).to(merged.weight.dtype))
            parent, child = name.rsplit('.', 1)
            setattr(encoder.get_submodule(parent), child, merged)
            self._adapter_names.append(name)
        if not self._adapter_names:
            raise ValueError('SAM/V-JEPA EMA requires current-frame Q/V LoRA adapters')
        dim = student.get_submodule(self._adapter_names[0]).in_features
        if self.family == 'sam3':
            from navsim.agents.drivoR_action_dit.sam_image_encoder import configure_sam3_geometry
            configure_sam3_geometry(encoder, kwargs.get('image_size', (384, 384)))
            kwargs.update(pixel_mean=(.5, .5, .5), pixel_std=(.5, .5, .5))
        super().__init__(encoder, dim, **kwargs)

    def native_patches(self, images):
        if self.family in ('sam1', 'sam3'):
            from navsim.agents.drivoR_action_dit.sam_image_encoder import sam_native_patches
            return sam_native_patches(self.encoder, images, self.family)
        if self.family == 'vjepa2':
            video = images.unsqueeze(2).repeat(1, 1, self.encoder.tubelet_size, 1, 1)
        else:
            video = images.unsqueeze(2)
        patches = self.encoder(video)
        ph = pw = self.encoder.patch_size
        return patches.transpose(1, 2).reshape(len(images), self.dim,
                                               images.shape[-2] // ph, images.shape[-1] // pw)

    @torch.no_grad()
    def update(self, student):
        for name in self._adapter_names:
            source, target = student.get_submodule(name), self.encoder.get_submodule(name)
            width = source.in_features
            with torch.autocast(device_type=target.weight.device.type, enabled=False):
                query = source.base.weight[:width].float() + source.q_b.weight.float() @ source.q_a.weight.float()
                value = source.base.weight[2 * width:].float() + source.v_b.weight.float() @ source.v_a.weight.float()
                target.weight[:width].lerp_(query.to(target.weight.dtype), 1 - self.decay)
                target.weight[2 * width:].lerp_(value.to(target.weight.dtype), 1 - self.decay)
        self.updates.add_(1)


class FrozenDinoV2Registers(EmaDinoV2Registers):
    def update(self, student):
        pass  # Official pretrained reg4 weights are never updated by the student.


def build_frozen_patch_teacher(options):
    from .patch_backbones import NativePatchBackbone
    # Loading a separate frozen target must not shift the CPU RNG used to
    # initialize the trainable Action/Register heads after teacher creation.
    with torch.random.fork_rng(devices=[]):
        backbone = NativePatchBackbone(options.teacher_backbone, image_size=options.image_size)
    return PooledPatchTargets(backbone, backbone.dim, image_size=options.image_size,
                              pooling_grid=options.get('pooling_grid', [2, 2]),
                              chunk_size=options.teacher_batch_size,
                              pixel_mean=backbone.pixel_mean, pixel_std=backbone.pixel_std)
