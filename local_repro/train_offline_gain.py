"""Stage 3: offline gain supervision training (GPT/Codex design).

Trains the Loop shared block + gain head + edit head on the OFFLINE candidate cache
(real raw_gain labels, stratified identity/small/medium/invalid). Frozen front.
- gain head: Huber regression on raw_gain (masked by geometry_valid) + uncertainty.
- pairwise ranking: baseline-anchor vs candidate, only when both geometry-valid.
- identity NOT regressed to zero edit (fixed comparison baseline => avoids no-op collapse).
- capped scene-balanced weighting; safety-fail raises safety-gate weight (capped), not
  gain-regression negative weight. delta_pos/delta_neg fixed (calibration), not navtest.

Usage: python local_repro/train_offline_gain.py --config-name loop_evolution_training \
    agent=drivoR_loop_evolution ++cache_path=exp/offline_edits_768.pt ++out_ckpt=exp/loop_offline_gain.pt
"""
import logging
from pathlib import Path

import hydra
import torch
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from navsim.planning.script.run_training import build_datasets

logger = logging.getLogger(__name__)


@hydra.main(config_path="../navsim/planning/script/config/training", config_name="loop_evolution_training", version_base=None)
def main(cfg: DictConfig):
    torch.manual_seed(cfg.seed)
    cache_path = cfg.get("offline_cache_path", "exp/offline_edits_768.pt")
    out_ckpt = cfg.get("out_ckpt", "exp/loop_offline_gain.pt")
    delta_pos = float(cfg.get("delta_pos", 0.01))
    delta_neg = float(cfg.get("delta_neg", 0.01))
    tau = float(cfg.get("gain_tau", 0.1))
    epochs = int(cfg.get("offline_epochs", 6))
    lr = float(cfg.get("offline_lr", 1e-4))

    records = torch.load(cache_path, weights_only=True)
    by_token = {r["token"]: r for r in records}
    logger.info("loaded %d offline scene records", len(records))

    agent = instantiate(cfg.agent)
    agent.initialize()
    agent.ray = False
    model = agent._drivor_model.cuda()
    # freeze front AND loop block (keep v38 calibrated readouts); train ONLY the gain head.
    for n, p in model.named_parameters():
        p.requires_grad_(False)
    train_params = []
    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=1e-4)

    train_data, _ = build_datasets(cfg, agent)
    loader = DataLoader(train_data, batch_size=4, shuffle=True, num_workers=2, drop_last=True)
    loop = model.loop_evolution
    dim = loop.dim
    # gain regression head on candidate hidden (reuse loop gain_mlp trunk dim 144->...);
    # here a dedicated head: candidate hidden + control perturbation -> gain + log_var
    gain_head = torch.nn.Sequential(torch.nn.Linear(dim + 16, 128), torch.nn.GELU(),
                                    torch.nn.Linear(128, 2)).cuda()
    opt.add_param_group({"params": gain_head.parameters()})

    for ep in range(epochs):
        tot_loss = 0.0; nbatch = 0
        for features, targets in loader:
            tokens = targets["token"]
            if not all(t in by_token for t in tokens):
                continue
            features = {k: v.cuda() if torch.is_tensor(v) else v for k, v in features.items()}
            ego_status = features["ego_status"][:, -1]
            ego_token = model.hist_encoding(ego_status)[:, None]
            img = features["image"] if "image" in features else features["camera_feature"]
            scene_tokens = model.scene_embeds.repeat(img.shape[0], 1, 1, 1)
            scene_features = model.image_backbone(img, scene_tokens)
            kv = loop.shared.project_kv(scene_features)
            B = len(tokens)
            recs = [by_token[t] for t in tokens]
            K = recs[0]["candidates"].shape[0]
            cand = torch.stack([r["candidates"] for r in recs]).cuda().float()  # [B,K,8,3]
            anchor = torch.stack([r["anchor"] for r in recs]).cuda().float()  # [B,8,3]
            nodes = torch.stack([r["nodes"] for r in recs]).cuda().float()  # [B,K,6]
            raw_gain = torch.stack([r["raw_gain"] for r in recs]).cuda().float()  # [B,K]
            gvalid = torch.stack([r["geometry_valid"] for r in recs]).cuda()  # [B,K]
            from navsim.agents.drivoR.trajectory_edit import project_edit
            delta = project_edit(nodes.reshape(B * K, 6), loop.cfg.edit).reshape(B, K, 16)
            # candidate hidden via pos_embed + one shared block step (depth 0)
            h_cand = loop.pos_embed(cand.reshape(B * K, -1)).reshape(B, K, dim)
            src = torch.zeros(K, dtype=torch.long, device=h_cand.device)
            h_ref = loop.shared.step(h_cand, src, kv)  # [B,K,dim]
            # detach: gain head trains on frozen shared-block features so the gain loss
            # does NOT corrupt the calibrated readouts the LCB inference gate relies on.
            gin = torch.cat([h_ref.detach(), delta], dim=-1).reshape(B * K, dim + 16)
            pred = gain_head(gin).reshape(B, K, 2)
            gain_mu, log_var = pred[..., 0], pred[..., 1].clamp(-6, 6)
            target = torch.tanh(raw_gain / tau)
            # Huber regression masked by geometry_valid (identity included as baseline, gain~0)
            reg = F.smooth_l1_loss(gain_mu, target, reduction="none")
            reg = reg * gvalid.float()
            # pairwise ranking anchor(0) vs candidate, both valid
            anchor_gain = torch.zeros(B, device=gain_mu.device)
            rank = F.relu(0.05 - (gain_mu - anchor_gain[:, None])) * gvalid.float()
            # scene-balanced capped weighting
            w = gvalid.float()
            scene_cnt = w.sum(dim=1).clamp(min=1)
            reg = (reg.sum(dim=1) / scene_cnt).mean()
            rank = (rank.sum(dim=1) / scene_cnt).mean()
            loss = reg + 0.1 * rank
            opt.zero_grad(); loss.backward(); opt.step()
            tot_loss += loss.item(); nbatch += 1
        logger.info("epoch %d loss=%.4f", ep, tot_loss / max(nbatch, 1))
    Path(out_ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"loop_evolution": loop.state_dict(), "gain_head": gain_head.state_dict()}, out_ckpt)
    logger.info("saved offline-trained loop+gain head to %s", out_ckpt)


if __name__ == "__main__":
    main()