"""Loop Evolution: shared candidate scorer + two rounds of trajectory repair.

Implements DrivoR_Loop_Evolution_Plan_v2.md on the official DrivoR (valeoai@fc6e5aa):
  * one shared residual cross-attention block reused at depths 1..3 (no candidate
    self-attention), zero-initialized depth embeddings;
  * a 64-slot candidate bank (48 roots + 8 C1 + 8 C2) with per-depth hidden states;
  * the fixed 7-wave x 32-row schedule (WAVES below);
  * control-edit heads (2 branches per parent), gain heads, prefilter, submission;
  * same-depth parent/child adjudication after wave 4;
  * three readout exits (h1 for parent selection, h2 for adjudication, h3 for the
    final ranking) sharing one six-head ModuleDict.

Discrete decisions (parent selection, prefilter, adjudication) run under no_grad;
the shared block, edit MLP and gain MLP stay differentiable. Geometries enter the
bank detached; h0 = pos_embed(stop_gradient(geometry)).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .timm_layers import Mlp, DropPath
from .trajectory_edit import (
    DT,
    EditThresholds,
    apply_edit,
    dedup_mask,
    extract_controls,
    project_edit,
    wrap_angle,
)

# (start, end, target_depth) over the unified 64-slot pool: A=0..47, C1=48..55, C2=56..63
WAVES: Tuple[Tuple[Tuple[int, int, int], ...], ...] = (
    ((0, 28, 1),),
    ((28, 48, 1), (0, 8, 2)),
    ((8, 28, 2), (48, 56, 1)),
    ((28, 48, 2), (48, 56, 2)),
    ((0, 12, 3), (48, 56, 3), (56, 64, 1)),
    ((12, 32, 3), (56, 64, 2)),
    ((32, 48, 3), (56, 64, 3)),
)

COMPONENT_KEYS = (
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "time_to_collision_within_bound",
    "ego_progress",
    "driving_direction_compliance",
    "comfort",
)


@dataclass
class LoopConfig:
    depth: int = 3
    query_cap: int = 32
    parent_slots: int = 8
    repair_rounds: int = 2
    accept_margin: float = 0.005
    nc_floor: float = 0.5
    dac_floor: float = 0.5
    ttc_floor: float = 0.5
    nc_tol: float = 0.1
    dac_tol: float = 0.1
    ttc_tol: float = 0.1
    prefilter_min_gain: float = -0.01
    scorer_adapters: bool = False
    hidden_carryover: float = 0.0
    film_conditioning: bool = False
    pool_context: bool = False
    pool_self_attn: bool = False
    scorer_mode: str = "shared"
    scorer_ffn_mult: int = 1
    n_branches: int = 2
    edit: EditThresholds = None

    def __post_init__(self):
        if self.edit is None:
            self.edit = EditThresholds()
        assert self.accept_margin >= 0, "plan §3: accept margin must be non-negative"
        assert self.depth == 3 and self.query_cap >= 28, "plan §4: fixed 3 depths, width>=28"

    @classmethod
    def from_omegaconf(cls, cfg) -> "LoopConfig":
        edit_cfg = cfg.get("edit", {}) or {}
        return cls(
            depth=int(cfg.get("depth", 3)),
            query_cap=int(cfg.get("query_cap", 32)),
            parent_slots=int(cfg.get("parent_slots", 8)),
            repair_rounds=int(cfg.get("repair_rounds", 2)),
            accept_margin=float(cfg.get("accept_margin", 0.005)),
            nc_floor=float(cfg.get("nc_floor", 0.5)),
            dac_floor=float(cfg.get("dac_floor", 0.5)),
            ttc_floor=float(cfg.get("ttc_floor", 0.5)),
            nc_tol=float(cfg.get("nc_tol", 0.1)),
            dac_tol=float(cfg.get("dac_tol", 0.1)),
            ttc_tol=float(cfg.get("ttc_tol", 0.1)),
            prefilter_min_gain=float(cfg.get("prefilter_min_gain", -0.01)),
            scorer_adapters=bool(cfg.get("scorer_adapters", False)),
            hidden_carryover=float(cfg.get("hidden_carryover", 0.0)),
            film_conditioning=bool(cfg.get("film_conditioning", False)),
            pool_context=bool(cfg.get("pool_context", False)),
            pool_self_attn=bool(cfg.get("pool_self_attn", False)),
            scorer_mode=str(cfg.get("scorer_mode", "shared")),
            scorer_ffn_mult=int(cfg.get("scorer_ffn_mult", 1)),
            n_branches=int(cfg.get("n_branches", 2)),
            edit=EditThresholds(**{k: float(v) for k, v in edit_cfg.items()}),
        )


class _CrossBlock(nn.Module):
    """One cross-attention + FFN block (no candidate self-attention), used as an
    independent per-depth scorer block in iteration 9 (scorer_mode=independent)."""

    def __init__(self, dim, num_heads, ffn_dim, proj_drop=0.1, drop_path=0.2):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.norm_ffn = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.ffn = Mlp(in_features=dim, hidden_features=ffn_dim, act_layer=nn.GELU, drop=proj_drop)
        self.proj_drop = nn.Dropout(proj_drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, rows, scene, emb):
        s = self.norm_kv(scene)
        k, v = self.k_proj(s), self.v_proj(s)
        q = self.q_proj(self.norm_q(rows + emb))
        B, N, _ = q.shape
        S = k.shape[1]
        qh = q.view(B, N, self.num_heads, self.dim // self.num_heads).transpose(1, 2)
        kh = k.view(B, S, self.num_heads, self.dim // self.num_heads).transpose(1, 2)
        vh = v.view(B, S, self.num_heads, self.dim // self.num_heads).transpose(1, 2)
        attn = F.scaled_dot_product_attention(qh, kh, vh).transpose(1, 2).reshape(B, N, self.dim)
        u = rows + self.proj_drop(self.out_proj(attn))
        return u + self.drop_path(self.ffn(self.norm_ffn(u)))


class SharedCandidateBlock(nn.Module):
    """Scorer trunk. mode=shared: one block reused at every depth (plan default).
    mode=independent (iteration 9): per-depth independent blocks — specialized
    judgments (LoopDrive §4.3) while the data-evolution loop is retained.

    Migration source: scorer_attention.layers.{d} (cross_attn + mlp + three norms).
    """

    def __init__(self, dim: int, num_heads: int, ffn_dim: int, depth: int,
                 proj_drop: float = 0.1, drop_path: float = 0.2, film: bool = False,
                 mode: str = "shared"):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.depth = depth
        self.mode = mode
        self.depth_embedding = nn.Parameter(torch.zeros(depth, dim))
        if mode == "independent":
            self.blocks = nn.ModuleList([
                _CrossBlock(dim, num_heads, ffn_dim, proj_drop, drop_path) for _ in range(depth)])
            self.film = False
            return
        self.film = film
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.norm_ffn = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.ffn = Mlp(in_features=dim, hidden_features=ffn_dim, act_layer=nn.GELU,
                       drop=proj_drop)
        # LoopFormer-style interval conditioning (shared mode only).
        if self.film:
            self.depth_gamma = nn.Parameter(torch.zeros(depth, dim))
            self.depth_beta = nn.Parameter(torch.zeros(depth, dim))
        self.proj_drop = nn.Dropout(proj_drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def project_kv(self, scene: torch.Tensor):
        if self.mode == "independent":
            return scene  # each depth block projects its own K/V in step
        s = self.norm_kv(scene)
        return self.k_proj(s), self.v_proj(s)

    def step(self, h_prev: torch.Tensor, source_depth, kv) -> torch.Tensor:
        if self.mode == "independent":
            scene = kv
            src = source_depth if torch.is_tensor(source_depth) else torch.full(
                (h_prev.shape[1],), int(source_depth), dtype=torch.long, device=h_prev.device)
            out = torch.zeros_like(h_prev)
            for d in range(self.depth):
                mask = src == d
                if not bool(mask.any()):
                    continue
                emb = self.depth_embedding[d][None, None, :]
                out[:, mask] = self.blocks[d](h_prev[:, mask], scene, emb)
            return out
        emb = self.depth_embedding[source_depth]
        if emb.dim() == 1:
            emb = emb[None, None, :]
        else:
            emb = emb[None, :, :]
        if self.film:
            gamma = self.depth_gamma[source_depth]
            beta = self.depth_beta[source_depth]
            if gamma.dim() == 1:
                gamma, beta = gamma[None, None, :], beta[None, None, :]
            else:
                gamma, beta = gamma[None, :, :], beta[None, :, :]
            q = self.q_proj(self.norm_q(h_prev + emb) * (1.0 + gamma) + beta)
        else:
            q = self.q_proj(self.norm_q(h_prev + emb))
        k, v = kv
        B, N, _ = q.shape
        S = k.shape[1]
        qh = q.view(B, N, self.num_heads, self.dim // self.num_heads).transpose(1, 2)
        kh = k.view(B, S, self.num_heads, self.dim // self.num_heads).transpose(1, 2)
        vh = v.view(B, S, self.num_heads, self.dim // self.num_heads).transpose(1, 2)
        attn = F.scaled_dot_product_attention(qh, kh, vh)
        attn = attn.transpose(1, 2).reshape(B, N, self.dim)
        u = h_prev + self.proj_drop(self.out_proj(attn))
        return u + self.drop_path(self.ffn(self.norm_ffn(u)))


class CandidateBank:
    """Geometry + per-depth hidden states + lineage for 64 slots.

    Hidden states are kept as a list of [B,64,D] tensors updated with out-of-place
    index_copy so autograd survives across waves. Geometries/metadata are detached.
    """

    def __init__(self, batch: int, capacity: int, depths: int, dim: int,
                 device, dtype):
        self.capacity = capacity
        self.depths = depths
        self.geometry = torch.zeros(batch, capacity, 8, 3, device=device, dtype=dtype)
        self.h: List[torch.Tensor] = [
            torch.zeros(batch, capacity, dim, device=device, dtype=dtype)
            for _ in range(depths)
        ]
        self.registered = torch.zeros(batch, capacity, dtype=torch.bool, device=device)
        self.generation = torch.full((batch, capacity), -1, dtype=torch.long, device=device)
        self.parent_id = torch.full((batch, capacity), -1, dtype=torch.long, device=device)
        self.no_op = torch.zeros(batch, capacity, dtype=torch.bool, device=device)
        self.branch = torch.full((batch, capacity), -1, dtype=torch.long, device=device)
        self.geometry_valid = torch.zeros(batch, capacity, dtype=torch.bool, device=device)
        self.batch = batch
        self.device = device
        self.dtype = dtype

    def register(self, ids: torch.Tensor, proposals: torch.Tensor, h0: torch.Tensor,
                 parents: Optional[torch.Tensor], generation: int,
                 geometry_valid: torch.Tensor, no_op: Optional[torch.Tensor] = None,
                 branch: Optional[torch.Tensor] = None):
        # ids [K], proposals [B,K,8,3] (detached), h0 [B,K,D] (differentiable)
        B, K = proposals.shape[:2]
        # plan §4: invalid geometries enter operators as FINITE placeholders;
        # validity is tracked separately and masks every loss / the final argmax.
        finite = torch.isfinite(proposals).all(dim=(-1, -2), keepdim=True)
        safe = torch.where(finite, proposals.detach(), torch.zeros_like(proposals))
        idx = ids[None, :, None, None].expand(B, K, 8, 3)
        self.geometry = self.geometry.scatter(1, idx, safe)
        idxh = ids[None, :, None].expand(B, K, h0.shape[-1])
        self.h[0] = self.h[0].scatter(1, idxh, h0)
        self.registered[:, ids] = True
        self.generation[:, ids] = generation
        self.geometry_valid[:, ids] = geometry_valid
        if parents is not None:
            self.parent_id[:, ids] = parents
        if no_op is not None:
            self.no_op[:, ids] = no_op
        if branch is not None:
            self.branch[:, ids] = branch

    def pack(self, jobs, width: int, precomputed=None):
        """Gather rows for one wave. Returns (h_rows[B,width,D], real_mask[width],
        groups list of (ids tensor, target_depth, row_slice), src_depths[width]).
        precomputed: plan §8 'pre-generated indices' — constant wave tables built
        once at module init (flat_idx, real, groups, src_depths)."""
        if precomputed is not None:
            flat, real, groups, all_src = precomputed
        else:
            ids_list, src_list, groups = [], [], []
            pos = 0
            for (start, end, target) in jobs:
                ids = torch.arange(start, end, device=self.device)
                ids_list.append(ids)
                src_list.append(torch.full_like(ids, target - 1))
                groups.append((ids, target, slice(pos, pos + len(ids))))
                pos += len(ids)
            assert pos <= width
            pad = width - pos
            if pad:
                ids_list.append(torch.zeros(pad, dtype=torch.long, device=self.device))
                src_list.append(torch.zeros(pad, dtype=torch.long, device=self.device))
            all_ids = torch.cat(ids_list)
            all_src = torch.cat(src_list)
            real = torch.cat([torch.ones(pos, dtype=torch.bool, device=self.device),
                              torch.zeros(pad, dtype=torch.bool, device=self.device)])
            flat = all_src * self.capacity + all_ids
        h_all = torch.stack(self.h, dim=1).reshape(self.batch, self.depths * self.capacity, -1)
        h_rows = h_all.gather(1, flat[None, :, None].expand(self.batch, width, h_all.shape[-1]))
        return h_rows, real, groups, all_src

    def write_live(self, groups, h_out: torch.Tensor):
        for ids, target, sl in groups:
            idx = ids[None, :, None].expand(self.batch, len(ids), h_out.shape[-1])
            self.h[target] = self.h[target].scatter(1, idx, h_out[:, sl])


def stable_topk(scores: torch.Tensor, valid: torch.Tensor, k: int) -> torch.Tensor:
    """Descending stable top-k over valid entries; ties take lower id.
    scores/valid [B,N]. If fewer than k valid, cycle through the valid ones.
    Returns ids [B,k]."""
    B, N = scores.shape
    masked = scores.masked_fill(~valid, float("-inf"))
    order = torch.argsort(-masked, dim=1, stable=True)
    n_valid = valid.sum(dim=1)
    out = torch.zeros(B, k, dtype=torch.long, device=scores.device)
    for b in range(B):
        nv = int(n_valid[b])
        if nv == 0:
            out[b] = 0
        elif nv >= k:
            out[b] = order[b, :k]
        else:
            reps = (k + nv - 1) // nv
            out[b] = order[b, :nv].repeat(reps)[:k]
    return out


def score_readout(components: Dict[str, torch.Tensor], weights: Dict[str, float]):
    """Stable FP32 upstream-semantics pdm_score and pred_pdms from six logits.
    components: dict of [B,K] raw logits. Returns (pdm_score, pred_pdms, probs dict).
    pdm_score = noc*logsigmoid(NC) + dac*logsigmoid(DAC) + ddc*logsigmoid(DDC)
                + log(ttc*sigmoid(TTC) + ep*sigmoid(EP) + comfort*sigmoid(C))
    pred_pdms = exp(pdm_score); zero-weight terms are skipped.
    """
    probs = {k: components[k].float().sigmoid() for k in COMPONENT_KEYS}
    terms = []
    for key, wkey in (("time_to_collision_within_bound", "ttc"),
                      ("ego_progress", "ep"), ("comfort", "comfort")):
        w = float(weights.get(wkey, 0.0))
        if w > 0:
            terms.append(math.log(w) + F.logsigmoid(components[key].float()))
    pdm = torch.zeros_like(probs["comfort"])
    for key, wkey in (("no_at_fault_collisions", "noc"),
                      ("drivable_area_compliance", "dac"),
                      ("driving_direction_compliance", "ddc")):
        w = float(weights.get(wkey, 0.0))
        if w > 0:
            pdm = pdm + w * F.logsigmoid(components[key].float())
    if terms:
        pdm = pdm + torch.logsumexp(torch.stack(terms, dim=-1), dim=-1)
    pred_pdms = pdm.exp()
    return pdm, pred_pdms, probs


class LoopEvolution(nn.Module):
    def __init__(self, config, loop_cfg: LoopConfig, pos_embed: nn.Module,
                 scorer, weights: Dict[str, float]):
        super().__init__()
        self.cfg = loop_cfg
        self.pos_embed = pos_embed
        self.scorer = scorer  # six-head ModuleDict owner (Scorer)
        self.weights = weights
        dim = int(config.tf_d_model)
        ffn = int(config.tf_d_ffn)
        heads = int(config.get("refiner_num_heads", 1))
        self.shared = SharedCandidateBlock(dim, heads, ffn * loop_cfg.scorer_ffn_mult,
                                           loop_cfg.depth,
                                           proj_drop=0.1, drop_path=0.2,
                                           film=loop_cfg.film_conditioning,
                                           mode=loop_cfg.scorer_mode)
        self.dim = dim
        # edit head: h(D)+components(6)+parent_control(16)+hist(6+1+1)+round(8)+branch(8)
        # = D+46 (302 at the production D=256)
        self.edit_mlp = nn.Sequential(nn.Linear(dim + 46, 128), nn.GELU(), nn.Linear(128, 6))
        self.gain_mlp = nn.Sequential(nn.Linear(144, 32), nn.GELU(), nn.Linear(32, 4))
        # plan: initial edits are small branch-direction nudges, gains start neutral
        nn.init.normal_(self.edit_mlp[-1].weight, std=0.05)
        nn.init.zeros_(self.edit_mlp[-1].bias)
        nn.init.normal_(self.gain_mlp[-1].weight, std=1e-2)
        nn.init.zeros_(self.gain_mlp[-1].bias)
        # plan §2 multi-scorer remedy: two residual adapters (256->16->256), zero-init
        # output = identity start; safety heads / quality heads read adapted states.
        self.scorer_adapters = loop_cfg.scorer_adapters
        if self.scorer_adapters:
            self.adapter_safety = nn.Sequential(nn.Linear(dim, 16), nn.GELU(), nn.Linear(16, dim))
            self.adapter_quality = nn.Sequential(nn.Linear(dim, 16), nn.GELU(), nn.Linear(16, dim))
            nn.init.zeros_(self.adapter_safety[-1].weight)
            nn.init.zeros_(self.adapter_safety[-1].bias)
            nn.init.zeros_(self.adapter_quality[-1].weight)
            nn.init.zeros_(self.adapter_quality[-1].bias)
        # Iteration 6: pool-relative readout (final ranking only). The scorer sees the
        # evolving pool (mean + max-minus-self) instead of judging candidates in isolation.
        self.pool_context = loop_cfg.pool_context
        if self.pool_context:
            self.pool_proj = nn.Linear(2 * dim, dim)
            nn.init.zeros_(self.pool_proj.weight)
            nn.init.zeros_(self.pool_proj.bias)
        # Iteration 12: pool self-attention readout — candidates compare before scoring
        # (restores the baseline scorer's candidate interaction at final ranking).
        self.pool_self_attn = loop_cfg.pool_self_attn
        if self.pool_self_attn:
            self.pool_attn_norm = nn.LayerNorm(dim)
            self.pool_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
            nn.init.zeros_(self.pool_attn.out_proj.weight)
            nn.init.zeros_(self.pool_attn.out_proj.bias)
        self.round_embedding = nn.Parameter(torch.randn(2, 8) * 0.02)
        self.n_branches = loop_cfg.n_branches
        nb = self.n_branches
        self.branch_embedding = nn.Parameter(torch.randn(nb, 8) * 0.02)
        # diverse initial edit directions across branches (accel spread + alternating curvature)
        branch_bias = torch.zeros(nb, 6)
        branch_bias[:, 0] = torch.linspace(-0.4, 0.4, nb)
        branch_bias[:, 3] = 0.006 * torch.where(torch.arange(nb) % 2 == 0, 1.0, -1.0)
        self.branch_bias = nn.Parameter(branch_bias)
        self.edit_hidden: Optional[torch.Tensor] = None
        # plan §8 pre-generated indices: constant wave tables built once
        self._wave_tables = {}
        for w, jobs in enumerate(WAVES):
            ids_list, src_list, groups = [], [], []
            pos = 0
            for (start, end, target) in jobs:
                ids = torch.arange(start, end)
                ids_list.append(ids)
                src_list.append(torch.full_like(ids, target - 1))
                groups.append((ids, target, slice(pos, pos + len(ids))))
                pos += len(ids)
            pad = self.cfg.query_cap - pos
            if pad:
                ids_list.append(torch.zeros(pad, dtype=torch.long))
                src_list.append(torch.zeros(pad, dtype=torch.long))
            all_ids = torch.cat(ids_list)
            all_src = torch.cat(src_list)
            real = torch.cat([torch.ones(pos, dtype=torch.bool),
                              torch.zeros(pad, dtype=torch.bool)])
            flat = all_src * 64 + all_ids
            self._wave_tables[w] = (flat, real, groups, all_src)
        self._wave_device = None
        self._wave_tables_dev = None

    def _readout(self, h: torch.Tensor, ego_token: torch.Tensor, pool: bool = False):
        z = h + ego_token
        if pool and self.pool_self_attn:
            hn = self.pool_attn_norm(h)
            z = z + self.pool_attn(hn, hn, hn, need_weights=False)[0]
        if pool and self.pool_context:
            mean = h.mean(dim=1, keepdim=True).expand_as(h)
            mx = h.max(dim=1, keepdim=True).values - h
            z = z + self.pool_proj(torch.cat([mean, mx], dim=-1))
        if self.scorer_adapters:
            comp = self.scorer.score_components_split(
                z + self.adapter_safety(z), z + self.adapter_quality(z))
        else:
            comp = self.scorer.score_components(z)
        pdm, pred_pdms, probs = score_readout(comp, self.weights)
        return comp, pdm, pred_pdms, probs

    def _component_vector(self, probs: Dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.stack([probs[k] for k in COMPONENT_KEYS], dim=-1)

    def _child_h0(self, child_geom: torch.Tensor, parent_h: torch.Tensor) -> torch.Tensor:
        # Iteration 5 (Universal Transformer / LoopFormer): the loop's refined hidden
        # state flows INTO the evolved data. Child starts from its own geometry embedding
        # PLUS a scaled carry-over of the parent's current loop state, instead of cold.
        B, K = child_geom.shape[:2]
        h0 = self.pos_embed(child_geom.reshape(B, K, -1))
        if self.cfg.hidden_carryover > 0:
            h0 = h0 + self.cfg.hidden_carryover * parent_h
        return h0

    @torch.no_grad()
    def _select_parents(self, bank: CandidateBank, pdms1: torch.Tensor,
                        probs1: Dict[str, torch.Tensor]):
        finite = torch.isfinite(pdms1)
        for k in COMPONENT_KEYS:
            finite = finite & torch.isfinite(probs1[k])
        valid = bank.geometry_valid[:, :48] & finite
        fallback = valid.sum(dim=1) == 0
        if fallback.any():
            geo_valid = bank.geometry_valid[:, :48]
            lowest = torch.where(geo_valid.any(dim=1),
                                 geo_valid.float().argmax(dim=1),
                                 torch.zeros_like(geo_valid[:, 0].long()))
            p1 = stable_topk(pdms1, valid, self.cfg.parent_slots)
            p1[fallback] = lowest[fallback, None].expand(-1, self.cfg.parent_slots)
        else:
            p1 = stable_topk(pdms1, valid, self.cfg.parent_slots)
        return p1, fallback

    def _edit_round(self, bank: CandidateBank, p: torch.Tensor, round_idx: int,
                    h_parent: torch.Tensor, probs_parent: Dict[str, torch.Tensor],
                    pdms_parent: torch.Tensor, v0: torch.Tensor,
                    history: Optional[Dict[str, torch.Tensor]],
                    history_mask: Optional[torch.Tensor] = None):
        """Generate 2 drafts per parent, prefilter, submit one. Returns dict with
        child geometry [B,P,8,3], metadata and differentiable gain predictions."""
        B, P = p.shape
        # run the whole edit pipeline in fp32 (geometry precision + mixed-precision
        # safety); children are cast back to the bank dtype at registration.
        parent_geom = bank.geometry.gather(
            1, p[:, :, None, None].expand(B, P, 8, 3)).float()
        h_parent = h_parent.float()
        probs_parent = {k: v.float() for k, v in probs_parent.items()}
        v0 = v0.float()
        a_p, k_p, recon_err, editable = extract_controls(parent_geom, v0, self.cfg.edit)
        comp_vec = self._component_vector(probs_parent)  # [B,P,6]
        control = torch.cat([a_p, k_p], dim=-1)  # [B,P,16]
        if history is None:
            hist = torch.zeros(B, P, 8, device=p.device, dtype=h_parent.dtype)
        else:
            hist = torch.cat([history["edit_residual"], history["delta_h2"][:, :, None],
                              history["accepted"][:, :, None].to(h_parent.dtype)], dim=-1)
            if history_mask is not None:
                # plan §4: invalid history is masked out of the gain-head input
                hist = hist * history_mask[:, :, None].to(hist.dtype)
        round_emb = self.round_embedding[round_idx][None, None].expand(B, P, 8)
        trunk_in = torch.cat([h_parent, comp_vec, control, hist, round_emb], dim=-1)  # [B,P,294]
        existing = bank.geometry
        existing_valid = bank.registered & bank.geometry_valid
        children, gains, deltas, branch_ids, no_ops, valids, execs, nodes_list = [], [], [], [], [], [], [], []
        finite_list, trust_list = [], []
        hidden_last = None
        for br in range(self.n_branches):
            branch_emb = self.branch_embedding[br][None, None].expand(B, P, 8)
            x = torch.cat([trunk_in, branch_emb], dim=-1)  # [B,P,302]
            hidden = self.edit_mlp[:-1](x)  # [B,P,128] differentiable
            nodes = self.edit_mlp[-1](hidden) + self.branch_bias[br]
            nodes_list.append(nodes)
            delta_full = project_edit(nodes, self.cfg.edit)  # [B,P,16]
            child, finite, trust = apply_edit(parent_geom, a_p, k_p, v0,
                                              delta_full, self.cfg.edit)
            dup = dedup_mask(child, existing, existing_valid, self.cfg.edit.dedup_tol)
            if history is not None and "rejected_delta" in history:
                rej = history["rejected_delta"]  # [B,P,16]
                same = (delta_full - rej).abs().amax(dim=-1) < self.cfg.edit.dedup_tol
                dup = dup | (same & ~history["accepted"])
            gain_in = torch.cat([delta_full, hidden], dim=-1)  # [B,P,144]
            gain = self.gain_mlp(gain_in)  # [B,P,4] = dPDMS,dNC,dDAC,dTTC
            ok = editable & finite & trust & ~dup
            finite_list.append(finite)
            trust_list.append(trust)
            children.append(child)
            gains.append(gain)
            deltas.append(delta_full)
            branch_ids.append(torch.full((B, P), br, dtype=torch.long, device=p.device))
            no_ops.append(~ok)
            valids.append(ok)
            # executable (geometry-only) masks gate gain supervision: the plan trains
            # the gain head on descending and no-change drafts too; dedup only gates
            # submission, not supervision.
            execs.append(editable & finite & trust)
            hidden_last = hidden
        # prefilter with predicted child components (no grad through selection)
        with torch.no_grad():
            nc_p = probs_parent["no_at_fault_collisions"]
            dac_p = probs_parent["drivable_area_compliance"]
            ttc_p = probs_parent["time_to_collision_within_bound"]
            nb = self.n_branches
            passes = []
            for br in range(nb):
                g = gains[br]
                nc_c, dac_c, ttc_c = nc_p + g[..., 1], dac_p + g[..., 2], ttc_p + g[..., 3]
                gate = (
                    (nc_c >= self.cfg.nc_floor) & (nc_c >= nc_p - self.cfg.nc_tol)
                    & (dac_c >= self.cfg.dac_floor) & (dac_c >= dac_p - self.cfg.dac_tol)
                    & (ttc_c >= self.cfg.ttc_floor) & (ttc_c >= ttc_p - self.cfg.ttc_tol)
                    & (g[..., 0] > self.cfg.prefilter_min_gain)
                )
                passes.append(valids[br] & gate)
            # vectorized best-of-n selection (no per-parent Python loop)
            flat_children = torch.stack(children, dim=2).reshape(B, P * nb, 8, 3)
            d_exist = dedup_mask(flat_children, existing, existing_valid,
                                 self.cfg.edit.dedup_tol).reshape(B, P, nb)
            ok = torch.stack(passes, dim=2) & ~d_exist  # [B,P,nb]
            masked_gain = torch.stack(
                [gains[br][..., 0] for br in range(nb)], dim=2).masked_fill(~ok, -float("inf"))
            best_br = masked_gain.argmax(dim=2)  # [B,P]
            no_op = ~ok.any(dim=2)
            children_st = torch.stack(children, dim=2)        # [B,P,nb,8,3]
            deltas_st = torch.stack(deltas, dim=2)            # [B,P,nb,16]
            child = children_st.gather(2, best_br[:, :, None, None, None].expand(B, P, 1, 8, 3)).squeeze(2)
            child = torch.where(no_op[:, :, None, None], parent_geom, child)
            delta = deltas_st.gather(2, best_br[:, :, None, None].expand(B, P, 1, 16)).squeeze(2)
            delta = torch.where(no_op[:, :, None], torch.zeros_like(delta), delta)
            branch_sel = best_br
            if history_mask is not None:
                extra = ~history_mask
                child = torch.where(extra[:, :, None, None], parent_geom, child)
                delta = torch.where(extra[:, :, None], torch.zeros_like(delta), delta)
                no_op = no_op | extra
            rates = {
                "editable": editable.float().mean(),
                "finite": torch.stack(finite_list, dim=-1).float().mean(),
                "trust": torch.stack(trust_list, dim=-1).float().mean(),
                "geom_valid": torch.stack(valids, dim=2).any(dim=2).float().mean(),
                "dup": d_exist.float().mean(),
                "prefilter_pass": (~no_op).float().mean(),
            }
        # differentiable gain/nodes for the submitted branch (gather keeps grad)
        gains_st = torch.stack(gains, dim=2)            # [B,P,nb,4]
        nodes_st = torch.stack(nodes_list, dim=2)       # [B,P,nb,6]
        gain_diff = gains_st.gather(2, best_br[:, :, None, None].expand(B, P, 1, 4)).squeeze(2)
        submitted_nodes = nodes_st.gather(2, best_br[:, :, None, None].expand(B, P, 1, 6)).squeeze(2)
        return {
            "child": child.detach(),
            "no_op": no_op,
            "branch": branch_sel,
            "delta_full": delta,
            "gain_pred": gain_diff,
            "gains_both": gains_st,            # [B,P,nb,4] differentiable
            "nodes_both": nodes_st,            # [B,P,nb,6] differentiable
            "children_both": children_st.detach(),  # [B,P,nb,8,3]
            "submitted_nodes": submitted_nodes,
            "attempted_deltas": deltas_st.detach(),   # [B,P,nb,16]
            "attempted_valid": torch.stack(valids, dim=2),
            "attempted_exec": torch.stack(execs, dim=2),
            "editable": editable,
            "rates": rates,
        }

    @torch.no_grad()
    def _adjudicate(self, p1: torch.Tensor, probs2_p: Dict[str, torch.Tensor],
                    probs2_c: Dict[str, torch.Tensor], pdms2_p: torch.Tensor,
                    pdms2_c: torch.Tensor, child_valid: torch.Tensor,
                    no_op: torch.Tensor, parent_valid: torch.Tensor):
        scale = float(self.weights.get("ep", 5.0) + self.weights.get("ttc", 5.0)
                      + self.weights.get("comfort", 2.0))
        s_p, s_c = pdms2_p / scale, pdms2_c / scale
        delta = s_c - s_p
        finite = torch.isfinite(delta)
        gate = torch.ones_like(delta, dtype=torch.bool)
        for key, floor, tol in (
            ("no_at_fault_collisions", self.cfg.nc_floor, self.cfg.nc_tol),
            ("drivable_area_compliance", self.cfg.dac_floor, self.cfg.dac_tol),
            ("time_to_collision_within_bound", self.cfg.ttc_floor, self.cfg.ttc_tol),
        ):
            gate = gate & (probs2_c[key] >= floor) & (probs2_c[key] >= probs2_p[key] - tol)
        accept = (parent_valid & child_valid & finite & ~no_op
                  & (delta >= self.cfg.accept_margin) & gate)
        child_ids = torch.arange(48, 56, device=p1.device)[None].expand_as(p1)
        p2 = torch.where(accept, child_ids, p1)
        return p2, accept, delta

    def forward(self, proposals48: torch.Tensor, scene_features: torch.Tensor,
                ego_token: torch.Tensor, v0: torch.Tensor) -> Dict[str, torch.Tensor]:
        B = proposals48.shape[0]
        device, dtype = proposals48.device, proposals48.dtype
        # ego_status is a raw input feature (fp32 under mixed precision); keep the
        # whole geometry pipeline in the proposals dtype so bank scatters match.
        v0 = v0.to(dtype=dtype)
        bank = CandidateBank(B, 64, self.cfg.depth + 1, self.dim, device, dtype)
        geo_valid = torch.isfinite(proposals48).all(dim=(-1, -2))
        safe48 = torch.where(geo_valid[:, :, None, None], proposals48,
                             torch.zeros_like(proposals48))
        h0 = self.pos_embed(safe48.detach().reshape(B, 48, -1))
        bank.register(torch.arange(48, device=device), proposals48, h0,
                      parents=None, generation=0, geometry_valid=geo_valid)
        kv = self.shared.project_kv(scene_features)
        if self._wave_device != device:
            self._wave_tables_dev = {
                w: (t[0].to(device), t[1].to(device),
                    [(ids.to(device), tgt, sl) for ids, tgt, sl in t[2]], t[3].to(device))
                for w, t in self._wave_tables.items()}
            self._wave_device = device

        p1 = p2 = None
        edit1 = edit2 = None
        accept = None
        fallback = None
        readouts: Dict[str, object] = {}
        for wave, jobs in enumerate(WAVES, 1):
            h_rows, real, groups, src_depths = bank.pack(
                jobs, self.cfg.query_cap, precomputed=self._wave_tables_dev[wave - 1])
            out = self.shared.step(h_rows, src_depths, kv)
            out = torch.where(real[None, :, None], out, torch.zeros_like(out))
            bank.write_live(groups, out)

            if wave == 2:
                comp1, pdm1, pdms1, probs1 = self._readout(bank.h[1][:, :48], ego_token)
                readouts["h1"] = (comp1, pdm1, pdms1, probs1)
                p1, fallback = self._select_parents(bank, pdms1, probs1)
                hp1 = bank.h[1].gather(1, p1[:, :, None].expand(B, 8, self.dim))
                pp1 = {k: v.gather(1, p1) for k, v in probs1.items()}
                pdms_p1 = pdms1.gather(1, p1)
                edit1 = self._edit_round(bank, p1, 0, hp1, pp1, pdms_p1, v0, None)
                cvalid = (torch.isfinite(edit1["child"]).all(dim=(-1, -2))
                          & bank.geometry_valid.gather(1, p1))
                c1_geom = edit1["child"].to(dtype)
                bank.register(torch.arange(48, 56, device=device), c1_geom,
                              self._child_h0(c1_geom, hp1),
                              parents=p1, generation=1, geometry_valid=cvalid,
                              no_op=edit1["no_op"], branch=edit1["branch"])
            elif wave == 4:
                hp2 = bank.h[2].gather(1, p1[:, :, None].expand(B, 8, self.dim))
                hc2 = bank.h[2][:, 48:56]
                comp2p, pdm2p, pdms2p, probs2p = self._readout(hp2, ego_token)
                comp2c, pdm2c, pdms2c, probs2c = self._readout(hc2, ego_token)
                readouts["h2_parent"] = (comp2p, pdm2p, pdms2p, probs2p)
                readouts["h2_child"] = (comp2c, pdm2c, pdms2c, probs2c)
                parent_valid = bank.geometry_valid.gather(1, p1)
                child_valid = bank.geometry_valid[:, 48:56]
                p2, accept, delta_h2 = self._adjudicate(
                    p1, probs2p, probs2c, pdms2p, pdms2c, child_valid,
                    edit1["no_op"], parent_valid)
                hist = {
                    "edit_residual": edit1["delta_full"][..., [0, 3, 7, 8, 11, 15]],
                    "delta_h2": delta_h2,
                    "accepted": accept,
                    "rejected_delta": edit1["delta_full"],
                }
                hp2_keep = bank.h[2].gather(1, p2[:, :, None].expand(B, 8, self.dim))
                # kept-parent probs: choose parent or child readout per slot
                keep_child = accept
                pp2 = {}
                for k in COMPONENT_KEYS:
                    pp2[k] = torch.where(keep_child, probs2c[k], probs2p[k])
                pdms_keep = torch.where(keep_child, pdms2c, pdms2p)
                keep_finite = torch.isfinite(pdms_keep)
                for k in COMPONENT_KEYS:
                    keep_finite = keep_finite & torch.isfinite(pp2[k])
                edit2 = self._edit_round(bank, p2, 1, hp2_keep, pp2, pdms_keep, v0, hist,
                                         history_mask=keep_finite)
                cvalid2 = (torch.isfinite(edit2["child"]).all(dim=(-1, -2))
                           & bank.geometry_valid.gather(1, p2))
                c2_geom = edit2["child"].to(dtype)
                bank.register(torch.arange(56, 64, device=device), c2_geom,
                              self._child_h0(c2_geom, hp2_keep),
                              parents=p2, generation=2, geometry_valid=cvalid2,
                              no_op=edit2["no_op"], branch=edit2["branch"])

        comp3, pdm3, pdms3, probs3 = self._readout(bank.h[3], ego_token, pool=True)
        readouts["h3"] = (comp3, pdm3, pdms3, probs3)
        final_valid = bank.geometry_valid & torch.isfinite(pdm3)
        masked_score = pdm3.masked_fill(~final_valid, -float("inf"))
        emergency = ~final_valid.any(dim=1)
        selected = masked_score.argmax(dim=1)
        selected = torch.where(emergency, torch.zeros_like(selected), selected)
        trajectory = bank.geometry.gather(
            1, selected[:, None, None, None].expand(B, 1, 8, 3)).squeeze(1)
        trajectory = torch.where(emergency[:, None, None],
                                 torch.zeros_like(trajectory), trajectory)
        return {
            "bank": bank,
            "proposals": bank.geometry,
            "pdm_score": pdm3,
            "pred_pdms": pdms3,
            "pred_logit": comp3,
            "trajectory": trajectory,
            "selected": selected,
            "generation": bank.generation,
            "parent_id": bank.parent_id,
            "geometry_valid": bank.geometry_valid,
            "no_op": bank.no_op,
            "branch": bank.branch,
            "p1": p1, "p2": p2, "accept": accept,
            "fallback_scene": fallback,
            "emergency": emergency,
            "edit1": edit1, "edit2": edit2,
            "readouts": readouts,
        }