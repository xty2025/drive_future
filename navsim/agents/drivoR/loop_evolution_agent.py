"""Loop Evolution agent: official DrivoR training/eval interface + warm-start.

Training (checkpoint_path='') builds the loop-branch DrivoRModel, then performs
the explicit official->loop migration BEFORE optimizers are constructed (the
training entry only instantiates the agent, so initialize() alone would never
warm-start training). Evaluation keeps the upstream initialize() path unchanged.
"""
from __future__ import annotations

import logging

from .drivor_agent import DrivoRAgent, LitProgressBar
from .loop_warmstart import migrate_official_to_loop
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor

logger = logging.getLogger(__name__)


class DrivoRLoopEvolutionAgent(DrivoRAgent):
    def __init__(self, config, lr_args, checkpoint_path: str = None, loss=None,
                 progress_bar: bool = True, scheduler_args=None,
                 batch_size: int = 64, num_gpus: int = 1, warmstart_path: str = ""):
        super().__init__(config, lr_args, checkpoint_path=checkpoint_path, loss=loss,
                         progress_bar=progress_bar, scheduler_args=scheduler_args,
                         batch_size=batch_size, num_gpus=num_gpus)
        if warmstart_path:
            if checkpoint_path:
                raise ValueError("warmstart_path and checkpoint_path are mutually exclusive")
            report = migrate_official_to_loop(self._drivor_model, warmstart_path)
            logger.info("[loop-agent] warm-start migrated=%d fresh=%d",
                        len(report["migrated"]), len(report["fresh"]))
        # Iteration 7 / plan stage A: freeze the perception+generator path so the scorer
        # and evolution heads train without degrading the pretrained generator's
        # generalization. Trainable: pos_embed, scorer heads, loop_evolution modules.
        if bool(config.get("loop_evolution", {}).get("freeze_generator", False)):
            frozen_prefixes = ("image_backbone.", "scene_embeds", "hist_encoding.",
                               "trajectory_decoder.", "traj_head.", "init_feature.")
            n = 0
            for name, p in self._drivor_model.named_parameters():
                if name.startswith(frozen_prefixes):
                    p.requires_grad_(False)
                    n += p.numel()
            logger.info("[loop-agent] freeze_generator: froze %d params", n)

    def get_training_callbacks(self):
        # Iteration 10: single per-epoch checkpoint callback (keep every epoch so the
        # best-regret epoch can be evaluated; last.ckpt is not necessarily the best).
        ckpt = ModelCheckpoint(save_top_k=-1, every_n_epochs=1,
                               filename="epoch={epoch}-step={step}", save_last=True)
        return [ckpt, LearningRateMonitor(logging_interval="step"), LitProgressBar()]