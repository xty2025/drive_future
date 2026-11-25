"""Frozen, deterministic native LTX/CogVideoX VAE features for A28."""

import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from navsim.agents.drivoR.layers.image_encoder.grid_mask import GridMask


def add_ltx_source(source_root):
    path = str(Path(source_root).resolve())
    if not (Path(path) / "fastwam/models/ltx/_vendor/ltx_video").is_dir():
        raise FileNotFoundError(f"Missing supplied LTX implementation: {path}")
    if path not in sys.path:
        sys.path.insert(0, path)


class NativeVideoVae(nn.Module):
    def __init__(self, options):
        super().__init__()
        self.family = str(options.family)
        if self.family == "ltx":
            add_ltx_source(options.source_root)
            from fastwam.models.ltx._vendor.ltx_video.models.autoencoders.causal_video_autoencoder import CausalVideoAutoencoder
            from fastwam.models.ltx.ltx_video_vae import LTXVideoVAE
            self.model = LTXVideoVAE(CausalVideoAutoencoder.from_pretrained(options.checkpoint_path),
                                     per_channel_normalize=True, sample_posterior=False)
            self.dim, self.spatial_factor = 128, 32
        elif self.family == "cogvideox":
            from diffusers import AutoencoderKLCogVideoX
            self.model, report = AutoencoderKLCogVideoX.from_pretrained(
                options.checkpoint_path, subfolder="vae", local_files_only=True,
                torch_dtype=torch.float32, output_loading_info=True)
            if any(report.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
                raise ValueError(f"CogVideoX VAE did not load exactly: {report}")
            self.dim, self.spatial_factor = 16, 8
            if self.model.config.scaling_factor != 1.15258426:
                raise ValueError("Wrong CogVideoX-2B VAE latent scaling")
        else:
            raise ValueError(f"Unknown native video VAE: {self.family}")
        self.requires_grad_(False)
        self.train(False)

    def train(self, mode=True):
        super().train(False)
        return self

    @torch.no_grad()
    def encode(self, pixels):
        if pixels.ndim != 4 or pixels.shape[1] != 3:
            raise ValueError("Encode independent RGB frames [N,3,H,W], never compress future time")
        video = pixels.unsqueeze(2)
        if self.family == "ltx":
            latent = self.model.encode(video)
        else:
            latent = self.model.encode(video).latent_dist.mode() * self.model.config.scaling_factor
        expected = (len(pixels), self.dim, 1, pixels.shape[-2] // self.spatial_factor,
                    pixels.shape[-1] // self.spatial_factor)
        if tuple(latent.shape) != expected:
            raise ValueError(f"Expected independent native VAE latents {expected}, got {tuple(latent.shape)}")
        return latent[:, :, 0].float()


class NativeVideoVaeImageEncoder(nn.Module):
    def __init__(self, config, image_size, output_dim, num_cameras, num_scene_tokens,
                 visual_feature_mode="native_patches"):
        super().__init__()
        if (visual_feature_mode != "native_patches" or num_scene_tokens != 0
                or config.get("use_lora", False) or config.get("finetune", False)
                or config.get("current_patch_pool_grid") is not None):
            raise ValueError("Native current VAE must be frozen and preserve its complete spatial grid")
        with torch.random.fork_rng(devices=[]):
            self.encoder = NativeVideoVae(config.vae)
        self.image_size, self.num_cameras = tuple(image_size), int(num_cameras)
        self.spatial_factor = self.encoder.spatial_factor
        # CogVideoX's native 2x2 patchification concatenates all four latents;
        # it is lossless rearrangement, NOT the future branch's average pooling.
        self.patch_size = 2 if self.encoder.family == "cogvideox" else 1
        factor = self.spatial_factor * self.patch_size
        if any(n % factor for n in self.image_size):
            raise ValueError("Current images must be divisible by the native VAE/DiT patch factor")
        self.grid = (self.image_size[1] // factor, self.image_size[0] // factor)
        self.neck = nn.Linear(self.encoder.dim * self.patch_size ** 2, output_dim)
        self.use_grid_mask = bool(config.get("use_grid_mask", True))
        self.grid_mask = GridMask(True, True, rotate=1, offset=False, ratio=.5, mode=1, prob=.7)
        self.register_buffer("pixel_mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("pixel_std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, images):
        if images.ndim != 5 or images.shape[1:3] != (self.num_cameras, 3):
            raise ValueError("Expected normalized current images [B,cameras,3,H,W]")
        b, cameras, _, height, width = images.shape
        if (width, height) != self.image_size:
            raise ValueError(f"Expected current image size {self.image_size}")
        with torch.no_grad(), torch.autocast(device_type=images.device.type,
                enabled=torch.is_autocast_enabled(images.device.type),
                dtype=torch.get_autocast_dtype(images.device.type), cache_enabled=False):
            flat = images.detach().float().reshape(b*cameras, 3, height, width)
            if self.use_grid_mask:
                flat = self.grid_mask(flat)
            rgb = flat*self.pixel_std + self.pixel_mean
            latent = self.encoder.encode(rgb*2 - 1)
            patches = F.unfold(latent, self.patch_size, stride=self.patch_size).transpose(1, 2)
        return self.neck(patches).reshape(b, cameras*patches.shape[1], -1)


class NativeVideoVaeTargets(nn.Module):
    def __init__(self, options, pooling_grid=(2, 2), chunk_size=4):
        super().__init__()
        if tuple(pooling_grid) != (2, 2) or int(chunk_size) < 1:
            raise ValueError("Native video experiments use 2x2 future tokens and a positive frame chunk")
        with torch.random.fork_rng(devices=[]):
            self.encoder = NativeVideoVae(options)
        self.dim, self.register_count = self.encoder.dim, 4
        self.chunk_size = int(chunk_size)
        self.register_buffer("updates", torch.zeros((), dtype=torch.long))
        self.requires_grad_(False)
        self.train(False)

    def train(self, mode=True):
        super().train(False)
        return self

    def update(self, student):
        pass

    @torch.no_grad()
    def forward(self, pixels, valid):
        if pixels.shape[:3] != valid.shape or pixels.ndim != 6 or pixels.shape[3] != 3:
            raise ValueError("Expected future pixels [B,K,8,3,H,W] and aligned validity")
        valid = valid.bool()
        output = torch.zeros(*valid.shape, 4, self.dim, device=pixels.device, dtype=torch.float32)
        frames = pixels[valid]
        values = []
        for start in range(0, len(frames), self.chunk_size):
            with torch.autocast(device_type=pixels.device.type,
                    enabled=torch.is_autocast_enabled(pixels.device.type),
                    dtype=torch.get_autocast_dtype(pixels.device.type), cache_enabled=False):
                latent = self.encoder.encode(frames[start:start+self.chunk_size].float()/127.5 - 1)
                values.append(F.adaptive_avg_pool2d(latent, (2, 2)).flatten(2).transpose(1, 2).float())
        if values:
            output[valid] = torch.cat(values)
        return output
