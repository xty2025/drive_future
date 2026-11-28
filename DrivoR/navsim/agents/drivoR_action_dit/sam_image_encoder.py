"""Official SAM image trunks with current-frame Q/V LoRA and native patches."""
import logging

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from navsim.agents.drivoR.layers.image_encoder.grid_mask import GridMask
from .dinov3_image_encoder import DinoV3LoRAQV

log = logging.getLogger(__name__)


class Sam3TrainableMlp(nn.Module):
    """Same official MLP layers with autograd and FP32 inference support.

    SAM3's release addmm_act forcibly detaches/casts to BF16 and raises when
    gradients are enabled. Ordinary Linear + GELU preserves the pretrained
    computation and parameter names while allowing gradients through LoRA.
    """

    def __init__(self, source):
        super().__init__()
        for name in ('fc1', 'act', 'drop1', 'norm', 'fc2', 'drop2'):
            setattr(self, name, getattr(source, name))

    def forward(self, tokens):
        tokens = self.drop1(self.act(self.fc1(tokens)))
        return self.drop2(self.fc2(self.norm(tokens)))


def enable_sam3_autograd(encoder):
    for block in encoder.blocks:
        if not isinstance(block.mlp, Sam3TrainableMlp):
            block.mlp = Sam3TrainableMlp(block.mlp)


def configure_sam3_geometry(encoder, image_size):
    """Set global-attention RoPE once for this encoder's fixed image size.

    Current images and future images have different grids. An EMA copy must
    regenerate its geometry buffers rather than copy the current-frame phases.
    Local-window phases and all pretrained position parameters stay unchanged.
    """
    patch = encoder.patch_embed.proj.kernel_size
    grid = (int(image_size[1]) // patch[0], int(image_size[0]) // patch[1])
    for block in encoder.blocks:
        if block.window_size == 0:
            block.attn.input_size = grid
            block.attn._setup_rope_freqs()
    return grid


def sam_native_patches(encoder, images, family, *, gradient_checkpointing=False):
    """Return the official final trunk grid, before any segmentation neck/head."""
    patches = encoder.patch_embed(images)
    if family == 'sam1':
        position = F.interpolate(encoder.pos_embed.permute(0, 3, 1, 2),
                                 size=patches.shape[1:3], mode='bicubic', align_corners=False)
        patches = patches + position.permute(0, 2, 3, 1)
    elif family == 'sam3':
        from navsim.agents.drivoR_action_dit_register.patch_backbones import official_module
        native = official_module('sam3', 'sam3', 'model.vitdet')
        if encoder.retain_cls_token or encoder.return_interm_layers:
            raise ValueError('A28 uses the final SAM3 patch grid without a retained CLS token')
        if encoder.pos_embed is not None:
            patches = patches + native.get_abs_pos(
                encoder.pos_embed, encoder.pretrain_use_cls_token, patches.shape[1:3],
                encoder.retain_cls_token, tiling=encoder.tile_abs_pos)
        patches = encoder.ln_pre(patches)
    else:
        raise ValueError(f'Unknown SAM family: {family}')
    for block in encoder.blocks:
        if gradient_checkpointing and torch.is_grad_enabled():
            patches = checkpoint(block, patches, use_reentrant=False)
        else:
            patches = block(patches)
    if family == 'sam3':
        patches = encoder.ln_post(patches)
    return patches.permute(0, 3, 1, 2)


class SamImageEncoder(nn.Module):
    def __init__(self, config, image_size, output_dim, num_cameras, num_scene_tokens,
                 visual_feature_mode='native_patches'):
        super().__init__()
        if visual_feature_mode != 'native_patches':
            raise ValueError('SAM A28 ablations use native patches, without added scene queries')
        from navsim.agents.drivoR_action_dit_register.patch_backbones import build_sam1, build_sam3
        self.family = str(config.family)
        self.image_size = tuple(image_size)
        self.num_cameras = int(num_cameras)
        if self.family == 'sam1' and config.model_name == 'sam_vit_l':
            self.model, self.load_report = build_sam1(config.model_weights)
        elif self.family == 'sam3' and config.model_name == 'sam3_official':
            self.model, self.load_report = build_sam3(config.model_weights, self.image_size)
            enable_sam3_autograd(self.model)
            self.load_report['mlp_execution'] = 'identical layers; autograd Linear+GELU instead of inference-only fused addmm'
        else:
            raise ValueError('Expected official SAM1 ViT-L or SAM3 release image trunk')
        self.num_features = self.model.patch_embed.proj.out_channels
        self.num_prefix_tokens = 0
        self.patch_size = tuple(self.model.patch_embed.proj.kernel_size)
        self.model.requires_grad_(False)
        self.use_lora = bool(config.use_lora) and int(config.lora_rank) > 0
        if self.use_lora:
            for block in self.model.blocks:
                block.attn.qkv = DinoV3LoRAQV(block.attn.qkv, int(config.lora_rank))
        self.neck = nn.Linear(self.num_features, output_dim)
        self.gradient_checkpointing = bool(config.get('gradient_checkpointing', True))
        self.use_grid_mask = bool(config.get('use_grid_mask', True))
        self.grid_mask = GridMask(True, True, rotate=1, offset=False, ratio=.5, mode=1, prob=.7)
        self.register_buffer('input_mean', torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('input_std', torch.tensor([.229, .224, .225]).view(1, 3, 1, 1), persistent=False)
        self.train(True)
        log.info('%s: official pretrained trunk, %s blocks, width %s, current Q/V LoRA rank %s',
                 self.family, len(self.model.blocks), self.num_features, config.lora_rank)

    @property
    def native_vit(self):
        return self.model

    def train(self, mode=True):
        super().train(mode)
        self.model.eval()
        return self

    def forward(self, images):
        b, cameras, channels, height, width = images.shape
        if cameras != self.num_cameras or (width, height) != self.image_size:
            raise ValueError(f'Expected {self.num_cameras} images [W,H]={self.image_size}')
        flat = images.reshape(b * cameras, channels, height, width)
        if self.family == 'sam3':
            # DrivoR's feature builder uses ImageNet normalization. Undo it and
            # use the SAM3 release's (RGB - 0.5) / 0.5 preprocessing instead.
            flat = (flat * self.input_std + self.input_mean - .5) / .5
        if self.use_grid_mask:
            flat = self.grid_mask(flat)
        grid = sam_native_patches(self.model, flat, self.family,
                                  gradient_checkpointing=self.gradient_checkpointing and self.training)
        tokens = grid.flatten(2).transpose(1, 2)
        return self.neck(tokens).reshape(b, cameras * tokens.shape[1], -1)
