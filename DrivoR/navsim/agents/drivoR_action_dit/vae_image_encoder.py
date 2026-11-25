"""Frozen Wan VAE current-image latents with a trainable DrivoR neck."""

import torch
from torch import nn

from navsim.agents.drivoR.layers.image_encoder.grid_mask import GridMask
from navsim.agents.drivoR_action_dit_register.vae_teacher import load_wan_vae


class WanVaeImageEncoder(nn.Module):
    def __init__(self, config, image_size, output_dim, num_cameras, num_scene_tokens,
                 visual_feature_mode="native_patches"):
        super().__init__()
        if visual_feature_mode != "native_patches" or num_scene_tokens != 0:
            raise ValueError("Frozen current VAE requires native latent patches without scene queries")
        if config.get("use_lora", False) or config.get("finetune", False):
            raise ValueError("Current Wan VAE must be frozen without LoRA or full finetuning")
        if config.get("current_patch_pool_grid") is not None:
            raise ValueError("Current Wan VAE reads the complete native latent grid")
        self.image_size = tuple(image_size)  # DrivoR config uses W,H.
        self.num_cameras = int(num_cameras)
        # Loading a fixed encoder must not consume trainable initialization RNG.
        with torch.random.fork_rng(devices=[]):
            self.encoder = load_wan_vae(config.vae)
        self.encoder.requires_grad_(False)
        self.num_features = int(self.encoder.z_dim)
        self.spatial_factor = int(self.encoder.upsampling_factor)
        if any(n % self.spatial_factor for n in self.image_size):
            raise ValueError("Current image dimensions must be divisible by Wan VAE spatial factor")
        self.neck = nn.Linear(self.num_features, output_dim)
        self.use_grid_mask = bool(config.get("use_grid_mask", True))
        self.grid_mask = GridMask(True, True, rotate=1, offset=False, ratio=0.5, mode=1, prob=0.7)
        self.register_buffer("pixel_mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("pixel_std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1), persistent=False)
        self.train(True)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, images):
        if images.ndim != 5 or images.shape[2] != 3 or not images.is_floating_point():
            raise ValueError("Current VAE expects ImageNet-normalized float [B,cameras,3,H,W]")
        b, cameras, _, height, width = images.shape
        if (width, height) != self.image_size or cameras != self.num_cameras:
            raise ValueError(f"Expected {self.num_cameras} images [W,H]={self.image_size}")
        with torch.no_grad():
            flat = images.detach().float().reshape(b*cameras, 3, height, width)
            if self.use_grid_mask:
                # Preserve A28 augmentation in the original normalized pixel space.
                flat = self.grid_mask(flat)
            rgb = flat*self.pixel_std + self.pixel_mean
            # The shared feature builder normalizes RGB for DINO. Undo it once,
            # then use Wan's [-1,1] pixels and deterministic scaled posterior mean.
            video = (rgb*2-1).unsqueeze(2)
            with torch.autocast(device_type=images.device.type,
                                enabled=torch.is_autocast_enabled(images.device.type),
                                dtype=torch.get_autocast_dtype(images.device.type), cache_enabled=False):
                latent = self.encoder.single_encode(video, images.device)
            expected = (b*cameras, self.num_features, 1,
                        height//self.spatial_factor, width//self.spatial_factor)
            if latent.shape != expected:
                raise ValueError(f"Expected independent-frame Wan latents {expected}, got {tuple(latent.shape)}")
            patches = latent[:, :, 0].flatten(2).transpose(1, 2).float()
        # Autograd remains live for the neck even though both VAE paths stop grad.
        return self.neck(patches).reshape(b, cameras*patches.shape[1], -1)
