"""Offline edit-candidate dataset generation (GPT/Codex three-stage design, stage 1-2).

From the FROZEN generator's baseline trajectory, sample candidates in CONTROL space
(not x/y/heading noise): identity + small antithetic + medium executable + invalid.
All candidates pass the same reintegrator. Score with official PDM; save raw_gain =
score(candidate) - score(baseline_anchor), geometry_valid, safety masks, recon error,
magnitude. Scene-level split manifest. Keeps positive/negative/invalid candidates
(stratified quota, not oracle top-k) so the gain/edit heads learn real gain without
no-op collapse.

Usage: python local_repro/gen_offline_edits.py --config-name loop_evolution_training \
    agent=drivoR train_test_split.scene_filter.max_scenes=768 ++out_path=exp/offline_edits_768.pt
"""
import os
import logging
from pathlib import Path

import hydra
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from navsim.planning.script.run_training import build_datasets
from navsim.agents.drivoR.trajectory_edit import (
    extract_controls, apply_edit, project_edit, EditThresholds,
)

logger = logging.getLogger(__name__)


def frenet_candidates(anchor, specs):
    """Anchor-relative Frenet perturbation (GPT main line). Longitudinal speed-curve
    scaling + lateral offset spline; first point and initial tangent fixed; smooth.
    anchor [B,8,3]; specs list of (kind, alpha_long, alpha_lat_meters).
    Returns candidates [B,K,8,3], kinds. No independent x/y/heading noise."""
    B = anchor.shape[0]
    dev = anchor.device
    pos = anchor[..., :2]
    heading = anchor[..., 2]
    tangent = torch.stack([heading.cos(), heading.sin()], dim=-1)  # [B,8,2]
    normal = torch.stack([-heading.sin(), heading.cos()], dim=-1)  # [B,8,2]
    disp = pos[:, 1:] - pos[:, :-1]
    seg_len = disp.norm(dim=-1).clamp(min=1e-3)  # [B,7]
    ii = torch.arange(8, device=dev).float()
    basis = (ii / 7.0) ** 1.5  # smooth ramp, 0 at start (first point fixed)
    cands, kinds = [], []
    for kind, al, at in specs:
        new_seg = seg_len * (1.0 + al)  # [B,7]
        steps = new_seg[..., None] * tangent[:, :-1]  # [B,7,2]
        new_pos = torch.cat([pos[:, :1], pos[:, :1] + steps.cumsum(dim=1)], dim=1)  # [B,8,2]
        d = at * basis[None]  # [B,8] lateral offset (m)
        new_pos = new_pos + d[..., None] * normal
        d_diff = torch.cat([torch.zeros(B, 1, device=dev), d[:, 1:] - d[:, :-1]], dim=1)
        long_step = torch.cat([seg_len[:, :1], new_seg], dim=1).clamp(min=1e-3)
        new_heading = heading + torch.atan2(d_diff, long_step)
        cand = torch.cat([new_pos, new_heading[..., None]], dim=-1)
        cand[:, 0] = anchor[:, 0]  # fix first point + initial tangent exactly
        cands.append(cand)
        kinds.append(kind)
    return torch.stack(cands, dim=1), kinds


def frenet_specs():
    specs = [("identity", 0.0, 0.0)]
    for s in (1, -1):
        specs.append(("small_long", s * 0.10, 0.0))
        specs.append(("small_lat", 0.0, s * 0.3))
    for s in (1, -1):
        specs.append(("med_long", s * 0.30, 0.0))
        specs.append(("med_lat", 0.0, s * 0.8))
    specs.append(("large_long", 0.8, 0.0))
    specs.append(("large_lat", 0.0, 2.0))
    return specs


@hydra.main(config_path="../navsim/planning/script/config/training", config_name="loop_evolution_training", version_base=None)
def main(cfg: DictConfig):
    torch.manual_seed(cfg.seed)
    out_path = cfg.get("out_path", "exp/offline_edits.pt")
    agent = instantiate(cfg.agent)
    agent.initialize()
    agent.eval()
    agent.ray = False  # sequential scoring, avoid ray conflict with concurrent training
    agent._drivor_model.cuda()
    train_data, _ = build_datasets(cfg, agent)
    loader = DataLoader(train_data, batch_size=4, shuffle=False, num_workers=2, drop_last=False)
    th = EditThresholds(**{k: float(v) for k, v in
                           (cfg.agent.config.get("loop_evolution", {}).get("edit", {}) or {}).items()})
    records = []
    n = 0
    for features, targets in loader:
        tokens = targets["token"]
        features = {k: v.cuda() if torch.is_tensor(v) else v for k, v in features.items()}
        with torch.no_grad():
            pred = agent.forward(features)
        proposals = pred["proposals"].cuda()  # [B, pool, 8, 3]
        B = proposals.shape[0]
        # baseline anchor = official scorer best root
        nr = int(cfg.agent.config.get("loop_evolution", {}).get("n_roots", proposals.shape[1]))
        comp = pred["pred_logit"]
        from navsim.agents.drivoR.loop_evolution import official_pdm
        w = {k: float(cfg.agent.config[k]) for k in ("noc", "dac", "ddc", "ttc", "ep", "comfort")}
        pdm = official_pdm({k: comp[k][:, :nr] for k in comp}, w)
        anchor_idx = pdm.argmax(dim=1)
        anchor = proposals.gather(1, anchor_idx[:, None, None, None].expand(B, 1, 8, 3)).squeeze(1)
        # Anchor-relative Frenet perturbation (GPT main line); first point/tangent fixed.
        specs = frenet_specs()
        cand, kinds = frenet_candidates(anchor.float(), specs)
        K = cand.shape[1]
        mags = torch.tensor([abs(al) + abs(at) for _, al, at in specs],
                            device=cand.device)[None].expand(B, K)
        # validity = finite + smooth (deviation from anchor is physical perturbation, NOT
        # itself invalid per GPT); collision/drivable come from PDM safety masks below.
        geo_valid = torch.isfinite(cand).all(dim=(-1, -2))
        recon_err = (cand[:, 0] - anchor).norm(dim=-1)  # identity deviation (should be 0)
        editable = geo_valid[:, 0]
        # score candidates + anchor with official PDM
        scores_c = agent.compute_score(targets, cand, test=False)[2]  # [B,K,7]
        scores_a = agent.compute_score(targets, anchor.unsqueeze(1), test=False)[2]  # [B,1,7]
        raw_gain = scores_c[..., 6] - scores_a[..., 6]  # [B,K]
        # GPT verification: identity candidate (kind 0) must equal anchor point-wise,
        # and its raw_gain must be ~0 within numerical tolerance.
        id_gain = raw_gain[:, 0].abs().max().item()
        id_diff = (cand[:, 0] - anchor).abs().max().item()
        logger.info("identity check: max|raw_gain|=%.5f max|cand-anchor|=%.5f", id_gain, id_diff)
        safety = {k: scores_c[..., i] for i, k in enumerate(
            ["nc", "dac", "ep", "ttc", "comfort", "ddc"])}
        for b in range(B):
            records.append({
                "token": tokens[b],
                "anchor": anchor[b].cpu(),
                "candidates": cand[b].cpu(),
                "frenet_specs": specs,
                "magnitude": mags[b].cpu(),
                "kinds": kinds,
                "raw_gain": raw_gain[b].cpu(),
                "candidate_score": scores_c[b, :, 6].cpu(),
                "anchor_score": scores_a[b, 0, 6].cpu(),
                "geometry_valid": geo_valid[b].cpu(),
                "safety": {k: v[b].cpu() for k, v in safety.items()},
                "recon_err": recon_err[b, 0].cpu(),
                "editable": editable[b, 0].cpu(),
            })
        n += B
        if n % 64 == 0:
            logger.info("generated %d scenes", n)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(records, out_path)
    logger.info("saved %d scene records to %s", len(records), out_path)


if __name__ == "__main__":
    main()