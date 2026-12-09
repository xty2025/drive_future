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


def sample_perturbations(B, device, th):
    """Stratified control-node perturbations [B, K, 6] (a/kappa at nodes 0,3,7).
    K = 1 identity + 4 small antithetic + 4 medium + 2 invalid = 11."""
    specs = []
    specs.append(("identity", 0.0, 0.0))
    for s in (1, -1):
        specs.append(("small_a", s * 0.2, 0.0))
        specs.append(("small_k", 0.0, s * 0.005))
    for s in (1, -1):
        specs.append(("med_a", s * 0.6, 0.0))
        specs.append(("med_k", 0.0, s * 0.012))
    specs.append(("invalid_a", 1.5, 0.0))
    specs.append(("invalid_k", 0.0, 0.03))
    K = len(specs)
    nodes = torch.zeros(B, K, 6, device=device)
    mags = torch.zeros(B, K, device=device)
    kinds = []
    for j, (kind, da, dk) in enumerate(specs):
        nodes[:, j, 0] = da
        nodes[:, j, 3] = da
        nodes[:, j, 1] = dk
        nodes[:, j, 4] = dk
        mags[:, j] = abs(da) + abs(dk) * 100
        kinds.append(kind)
    return nodes, mags, kinds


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
        v0 = features["ego_status"][:, -1, 3].cuda()
        a_p, k_p, recon_err, editable = extract_controls(anchor.unsqueeze(1).float(), v0, th)
        nodes, mags, kinds = sample_perturbations(B, proposals.device, th)
        K = nodes.shape[1]
        delta = project_edit(nodes.reshape(B * K, 6), th).reshape(B, K, 16)
        anchor_rep = anchor[:, None].expand(B, K, 8, 3).reshape(B * K, 8, 3)
        a_rep = a_p[:, 0][:, None].expand(B, K, 8).reshape(B * K, 8)
        k_rep = k_p[:, 0][:, None].expand(B, K, 8).reshape(B * K, 8)
        cand, finite, trust = apply_edit(anchor_rep.float(), a_rep, k_rep, v0.repeat_interleave(K),
                                         delta.reshape(B * K, 16), th)
        cand = cand.reshape(B, K, 8, 3)
        geo_valid = torch.isfinite(cand).all(dim=(-1, -2)) & finite.reshape(B, K) & trust.reshape(B, K)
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
                "nodes": nodes[b].cpu(),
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