"""Merge offline-trained Loop block into a warm-start loop model and evaluate with the
LCB gate (paired vs baseline). Loads base loop ckpt (trained edit/gain heads + official
scorer teacher), replaces loop_evolution.shared with the offline-trained shared block,
saves a merged ckpt for run_navtest_eval.sh.

Usage: python local_repro/merge_offline_ckpt.py ++base_ckpt=<v38.ckpt> \
    ++offline_ckpt=exp/loop_offline_gain_768.pt ++out_ckpt=exp/loop_offline_merged.ckpt
"""
import logging
import hydra
import torch
from omegaconf import DictConfig

logger = logging.getLogger(__name__)


@hydra.main(config_path="../navsim/planning/script/config/training", config_name="loop_evolution_training", version_base=None)
def main(cfg: DictConfig):
    base_ckpt = cfg.get("base_ckpt")
    offline_ckpt = cfg.get("offline_ckpt", "exp/loop_offline_gain_768.pt")
    out_ckpt = cfg.get("out_ckpt", "exp/loop_offline_merged.ckpt")
    base = torch.load(base_ckpt, map_location="cpu", weights_only=True)
    sd = base["state_dict"] if "state_dict" in base else base
    off = torch.load(offline_ckpt, map_location="cpu", weights_only=True)
    loop_sd = off["loop_evolution"]
    n = 0
    for k, v in loop_sd.items():
        full = "agent._drivor_model.loop_evolution." + k
        if full in sd and sd[full].shape == v.shape:
            sd[full] = v
            n += 1
    logger.info("merged %d offline loop tensors into base ckpt", n)
    torch.save({"state_dict": sd}, out_ckpt)
    logger.info("saved merged ckpt to %s", out_ckpt)


if __name__ == "__main__":
    main()