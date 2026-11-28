"""Native LTX rectified flow and CogVideoX VP/v-prediction schedules.

Training references: Lightricks/LTX-Video-Trainer timestep_samplers.py and
zai-org/CogVideo finetune/models/cogvideox_t2v/lora_trainer.py. See the pinned
source copies and hashes in artifacts/dlc_submissions/a28_ltx_cogvideox_20261120.
"""

import json
from pathlib import Path

import torch


def _broadcast(value, sample):
    return value.reshape(*value.shape, *((1,) * (sample.ndim - value.ndim)))


class LtxFlowSchedule:
    family = "ltx"
    sigma_min = 1e-8
    num_train_timesteps = 1000

    def __init__(self, sequence_length, scheduler_config):
        self.sequence_length = int(sequence_length)
        # The official full-2B trainer extrapolates this line even below 1024.
        self.logit_mean = .95 + (self.sequence_length - 1024) * (2.05 - .95) / (4096 - 1024)
        self.scheduler_config = dict(scheduler_config)
        if self.scheduler_config.get("shifting") is not None:
            raise ValueError("This experiment pins the unshifted LTX 0.9.5 inference scheduler")
        if self.scheduler_config.get("sampler") != "LinearQuadratic":
            raise ValueError("Expected LTX 0.9.5's native LinearQuadratic inference schedule")

    def sample_timesteps(self, batch, candidates, device):
        # One noise level per scene, as A28; independent Gaussian noise per candidate.
        sigma = torch.sigmoid(torch.randn(batch, 1, device=device) + self.logit_mean)
        return sigma.expand(batch, candidates)

    @staticmethod
    def sigma(timesteps):
        return timesteps.float()

    @staticmethod
    def training_weight(timesteps):
        return torch.ones_like(timesteps, dtype=torch.float32)

    def add_noise(self, clean, noise, timesteps):
        sigma = _broadcast(self.sigma(timesteps), clean)
        return (1 - sigma) * clean + sigma * noise

    def prediction_to_clean(self, prediction, sample, timesteps):
        return sample.float() - _broadcast(self.sigma(timesteps), sample) * prediction.float()

    def clean_to_prediction(self, clean, sample, timesteps):
        return (sample.float() - clean.float()) / _broadcast(self.sigma(timesteps), sample)

    def inference_timesteps(self, steps, device):
        from fastwam.models.ltx._vendor.ltx_video.schedulers.rf import RectifiedFlowScheduler
        scheduler = RectifiedFlowScheduler.from_config(self.scheduler_config)
        scheduler.set_timesteps(steps, device=device)
        return scheduler.timesteps.to(device)

    def step(self, clean, sample, timestep, next_timestep):
        velocity = self.clean_to_prediction(clean, sample, timestep)
        return sample.float() + _broadcast(next_timestep - timestep, sample) * velocity


class CogVideoSchedule:
    family = "cogvideox"
    sigma_min = 1e-8

    def __init__(self, scheduler_config):
        from diffusers import CogVideoXDDIMScheduler
        if isinstance(scheduler_config, (str, Path)):
            scheduler_config = json.loads(Path(scheduler_config).read_text())
        self.scheduler = CogVideoXDDIMScheduler.from_config(dict(scheduler_config))
        self.num_train_timesteps = self.scheduler.config.num_train_timesteps
        if (self.num_train_timesteps != 1000 or self.scheduler.config.prediction_type != "v_prediction"
                or self.scheduler.config.timestep_spacing != "trailing"):
            raise ValueError("CogVideoX-2B must retain its native 1000-step v-prediction scheduler")

    def sample_timesteps(self, batch, candidates, device):
        return torch.randint(0, self.num_train_timesteps, (batch, 1), device=device).expand(batch, candidates)

    def alpha(self, timesteps):
        if timesteps.is_floating_point() and not torch.equal(timesteps, timesteps.round()):
            raise ValueError("CogVideoX timesteps must be discrete integers")
        # Cog's scheduler stores this table as float64 initially, but its
        # add_noise/get_velocity cast it to the sample's dtype. A28 keeps its
        # noisy actions/latents in FP32 even inside a BF16 forward context.
        return self.scheduler.alphas_cumprod.to(device=timesteps.device, dtype=torch.float32)[timesteps.long()]

    def sigma(self, timesteps):
        return (1 - self.alpha(timesteps)).sqrt()

    @staticmethod
    def training_weight(timesteps):
        # register_error divides clean-X error by sqrt(1-alpha), matching the
        # official CogVideo trainer's 1/(1-alpha) weighted clean-X MSE exactly.
        return torch.ones_like(timesteps, dtype=torch.float32)

    def add_noise(self, clean, noise, timesteps):
        alpha = _broadcast(self.alpha(timesteps), clean)
        return alpha.sqrt() * clean + (1 - alpha).sqrt() * noise

    def prediction_to_clean(self, prediction, sample, timesteps):
        alpha = _broadcast(self.alpha(timesteps), sample)
        return alpha.sqrt() * sample.float() - (1 - alpha).sqrt() * prediction.float()

    def clean_to_prediction(self, clean, sample, timesteps):
        alpha = _broadcast(self.alpha(timesteps), sample)
        return (alpha.sqrt() * sample.float() - clean.float()) / (1 - alpha).sqrt()

    def inference_timesteps(self, steps, device):
        self.scheduler.set_timesteps(steps, device=device)
        return self.scheduler.timesteps

    def step(self, clean, sample, timestep, next_timestep):
        del next_timestep  # The official DDIM scheduler determines the previous alpha.
        prediction = self.clean_to_prediction(clean, sample, timestep)
        return self.scheduler.step(prediction, int(timestep.flatten()[0]), sample.float(),
                                   eta=0., return_dict=False)[0]
