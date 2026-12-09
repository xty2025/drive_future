"""Loop Evolution agent: official DrivoR training/eval interface + warm-start.

Training (checkpoint_path='') builds the loop-branch DrivoRModel, then performs
the explicit official->loop migration BEFORE optimizers are constructed (the
training entry only instantiates the agent, so initialize() alone would never
warm-start training). Evaluation keeps the upstream initialize() path unchanged.
"""
from __future__ import annotations

import copy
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
                               "trajectory_decoder.", "traj_head.", "init_feature.",
                               "pos_embed.")
            n = 0
            for name, p in self._drivor_model.named_parameters():
                if name.startswith(frozen_prefixes):
                    p.requires_grad_(False)
                    n += p.numel()
            logger.info("[loop-agent] freeze_generator: froze %d params", n)
        # Iteration 33: distillation anchor — frozen pretrained scorer teacher to keep
        # root-candidate scoring calibrated (prevents easy-scene drift during retraining).
        daw = float(config.get("loop_evolution", {}).get("distill_anchor_weight", 0.0))
        if daw > 0:
            m = self._drivor_model
            if getattr(m, "final_scorer_official", False):
                m.teacher_scorer_attention = copy.deepcopy(m.scorer_attention)
            else:
                # fso=false: the loop shared block does scoring. Build a standalone
                # official-architecture teacher and load pretrained scorer_attention
                # weights from warm-start, to anchor easy-root calibration.
                import torch
                from .transformer_decoder import TransformerDecoderScorer
                m.teacher_scorer_attention = TransformerDecoderScorer(
                    num_layers=config.scorer_ref_num, d_model=config.tf_d_model,
                    proj_drop=0.1, drop_path=0.2, config=config)
                if warmstart_path:
                    payload = torch.load(warmstart_path, map_location="cpu", weights_only=True)
                    state = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
                    tsd = {}
                    for k, v in state.items():
                        kk = k.split("_drivor_model.")[-1]
                        if kk.startswith("scorer_attention."):
                            tsd[kk[len("scorer_attention."):]] = v
                    m.teacher_scorer_attention.load_state_dict(tsd, strict=False)
            m.teacher_scorer = copy.deepcopy(m.scorer)
            for p in m.teacher_scorer_attention.parameters():
                p.requires_grad_(False)
            for p in m.teacher_scorer.parameters():
                p.requires_grad_(False)
            m.teacher_scorer_attention.eval()
            m.teacher_scorer.eval()
            logger.info("[loop-agent] distill anchor: frozen scorer teacher created (fso=%s)",
                        getattr(m, "final_scorer_official", False))

    def get_training_callbacks(self):
        # Iteration 10: single per-epoch checkpoint callback (keep every epoch so the
        # best-regret epoch can be evaluated; last.ckpt is not necessarily the best).
        ckpt = ModelCheckpoint(save_top_k=-1, every_n_epochs=1,
                               filename="epoch={epoch}-step={step}", save_last=True)
        return [ckpt, LearningRateMonitor(logging_interval="step"), LitProgressBar()]