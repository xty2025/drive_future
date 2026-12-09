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


def build_waves(n_roots: int, parent_slots: int, width: int, n_rounds: int = 2):
    """General staged wave schedule for additive N-round evolution.

    pool = n_roots + n_rounds*parent_slots; depth = n_rounds+1. Roots advance one
    depth per phase; round k (k=1..N) is triggered once roots reach depth k (and the
    previous children reach depth k), creating C_k. The final phase advances every
    candidate to depth D=N+1. Returns (waves, triggers) where triggers maps the
    1-indexed trigger wave -> round number. For n_rounds=2 this reproduces the
    original select_wave/adjudicate_wave schedule exactly. All roots stay in the pool
    (additive evolution preserves coverage/generalization); the weight-shared block is
    reused at every depth/round (Loop advantage: recursion without parameter growth).
    """
    R, P, N = n_roots, parent_slots, n_rounds
    D = N + 1
    waves = []
    triggers = {}

    def chunks(n, start=0):
        for s in range(start, start + n, width):
            yield (s, min(s + width, start + n))

    def add(start, end, depth):
        waves.append(((start, end, depth),))

    for s, e in chunks(R):                      # phase 1: roots h0->h1
        add(s, e, 1)
    triggers[len(waves)] = 1                    # create C1
    for k in range(2, N + 1):                   # phase k: roots -> depth k
        for s, e in chunks(R):
            add(s, e, k)
        cstart = R + (k - 2) * P                # C_{k-1} advances h0->...->h(k)
        for d in range(1, k + 1):
            for s, e in chunks(P, cstart):
                add(s, e, d)
        for j in range(1, k - 1):               # older C_j advance depth k-1->k
            js = R + (j - 1) * P
            for s, e in chunks(P, js):
                add(s, e, k)
        triggers[len(waves)] = k                # create C_k
    for s, e in chunks(R):                      # final: roots -> depth D
        add(s, e, D)
    for j in range(1, N):                       # C_1..C_{N-1} -> depth D
        js = R + (j - 1) * P
        for s, e in chunks(P, js):
            add(s, e, D)
    cN = R + (N - 1) * P                        # C_N advances h0->...->hD
    for d in range(1, D + 1):
        for s, e in chunks(P, cN):
            add(s, e, d)
    return tuple(waves), triggers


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
    n_roots: int = 48
    evolve_score_threshold: float = 0.0
    router_enabled: bool = False
    router_hidden: int = 64
    router_margin: float = 0.01
    edit: EditThresholds = None

    @property
    def pool(self):
        return self.n_roots + self.repair_rounds * self.parent_slots

    def __post_init__(self):
        if self.edit is None:
            self.edit = EditThresholds()
        assert self.accept_margin >= 0, "plan §3: accept margin must be non-negative"
        assert self.repair_rounds >= 2 and self.query_cap >= 28, "plan §4: >=2 rounds, width>=28"
        # depth = rounds+1: the weight-shared block recurses once per round plus the
        # final ranking depth (Loop amplification adds recursion, not parameters).
        self.depth = self.repair_rounds + 1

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
            n_roots=int(cfg.get("n_roots", 48)),
            evolve_score_threshold=float(cfg.get("evolve_score_threshold", 0.0)),
            router_enabled=bool(cfg.get("router_enabled", False)),
            router_hidden=int(cfg.get("router_hidden", 64)),
            router_margin=float(cfg.get("router_margin", 0.01)),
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


def official_pdm(components: Dict[str, torch.Tensor], weights: Dict[str, float]):
    """Bit-identical replica of the upstream DrivoR pdm_score formula (sigmoid().log()
    and log(sum), NOT logsigmoid/logsumexp). Used for frozen-teacher root scoring so the
    baseline selection matches the official forward exactly (no fp near-tie argmax flips).
    """
    noc = float(weights.get("noc", 0.0)); dac = float(weights.get("dac", 0.0))
    ddc = float(weights.get("ddc", 0.0)); ttc = float(weights.get("ttc", 0.0))
    ep = float(weights.get("ep", 0.0)); comfort = float(weights.get("comfort", 0.0))
    return (noc * components["no_at_fault_collisions"].sigmoid().log()
            + dac * components["drivable_area_compliance"].sigmoid().log()
            + ddc * components["driving_direction_compliance"].sigmoid().log()
            + (ttc * components["time_to_collision_within_bound"].sigmoid()
               + ep * components["ego_progress"].sigmoid()
               + comfort * components["comfort"].sigmoid()).log())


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
        self.round_embedding = nn.Parameter(torch.randn(loop_cfg.repair_rounds, 8) * 0.02)
        self.n_branches = loop_cfg.n_branches
        nb = self.n_branches
        self.branch_embedding = nn.Parameter(torch.randn(nb, 8) * 0.02)
        # diverse initial edit directions across branches (accel spread + alternating curvature)
        branch_bias = torch.zeros(nb, 6)
        branch_bias[:, 0] = torch.linspace(-0.4, 0.4, nb)
        branch_bias[:, 3] = 0.006 * torch.where(torch.arange(nb) % 2 == 0, 1.0, -1.0)
        self.branch_bias = nn.Parameter(branch_bias)
        self.edit_hidden: Optional[torch.Tensor] = None
        # Loop router (adaptive computation): a tiny head on the Loop's own h1 root
        # representation + ego context decides per-scene how many evolution rounds to
        # admit (0=roots/baseline, 1=+C1, 2=+C2). Zero-init => route 0 (preserve) at
        # start, so warm-start begins baseline-equivalent and learns to evolve hard
        # scenes. Control layer, not capacity (Universal Transformer / ACT halting).
        self.router_enabled = loop_cfg.router_enabled
        if self.router_enabled:
            self.router_head = nn.Sequential(
                nn.Linear(2 * dim, loop_cfg.router_hidden), nn.GELU(),
                nn.Linear(loop_cfg.router_hidden, 3))
            nn.init.zeros_(self.router_head[-1].weight)
            nn.init.zeros_(self.router_head[-1].bias)
        # general N-round wave schedule (additive: pool = n_roots + rounds*parent_slots)
        self._waves, self._round_triggers = build_waves(
            self.cfg.n_roots, self.cfg.parent_slots, self.cfg.query_cap, self.cfg.repair_rounds)
        self._select_wave = min(self._round_triggers)
        self._adjudicate_wave = max(self._round_triggers)
        self._pool = self.cfg.pool
        self._wave_tables = {}
        for w, jobs in enumerate(self._waves):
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
            flat = all_src * self._pool + all_ids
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
        R = pdms1.shape[1]
        valid = bank.geometry_valid[:, :R] & finite
        fallback = valid.sum(dim=1) == 0
        if fallback.any():
            geo_valid = bank.geometry_valid[:, :R]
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
        # Batched over n_branches: one edit_mlp/gain_mlp forward + batched geometry
        # (removes the per-branch Python loop -> fewer kernel launches, lower latency).
        nb = self.n_branches
        branch_emb_all = self.branch_embedding[None, None, :, :].expand(B, P, nb, 8)
        trunk_rep = trunk_in[:, :, None, :].expand(B, P, nb, trunk_in.shape[-1])
        x_all = torch.cat([trunk_rep, branch_emb_all], dim=-1)  # [B,P,nb,302]
        hidden_all = self.edit_mlp[:-1](x_all)  # [B,P,nb,128]
        nodes_all = self.edit_mlp[-1](hidden_all) + self.branch_bias[None, None, :, :]  # [B,P,nb,6]
        nodes_flat = nodes_all.reshape(B, P * nb, 6)
        delta_flat = project_edit(nodes_flat, self.cfg.edit)  # [B,P*nb,16]
        parent_rep = parent_geom[:, :, None].expand(B, P, nb, 8, 3).reshape(B, P * nb, 8, 3)
        a_rep = a_p[:, :, None].expand(B, P, nb, 8).reshape(B, P * nb, 8)
        k_rep = k_p[:, :, None].expand(B, P, nb, 8).reshape(B, P * nb, 8)
        child_flat, finite_flat, trust_flat = apply_edit(parent_rep, a_rep, k_rep, v0,
                                                         delta_flat, self.cfg.edit)
        dup_flat = dedup_mask(child_flat, existing, existing_valid, self.cfg.edit.dedup_tol)
        if history is not None and "rejected_delta" in history:
            rej_rep = history["rejected_delta"][:, :, None].expand(B, P, nb, 16).reshape(B, P * nb, 16)
            acc_rep = history["accepted"][:, :, None].expand(B, P, nb).reshape(B, P * nb)
            same = (delta_flat - rej_rep).abs().amax(dim=-1) < self.cfg.edit.dedup_tol
            dup_flat = dup_flat | (same & ~acc_rep)
        gain_in_flat = torch.cat([delta_flat, hidden_all.reshape(B, P * nb, 128)], dim=-1)
        gain_flat = self.gain_mlp(gain_in_flat)  # [B,P*nb,4]
        editable_rep = editable[:, :, None].expand(B, P, nb).reshape(B, P * nb)
        ok_flat = editable_rep & finite_flat & trust_flat & ~dup_flat
        exec_flat = editable_rep & finite_flat & trust_flat
        # reshape back to per-branch lists [nb] of [B,P,...]
        child_b = child_flat.reshape(B, P, nb, 8, 3)
        delta_b = delta_flat.reshape(B, P, nb, 16)
        gain_b = gain_flat.reshape(B, P, nb, 4)
        finite_b = finite_flat.reshape(B, P, nb)
        trust_b = trust_flat.reshape(B, P, nb)
        ok_b = ok_flat.reshape(B, P, nb)
        exec_b = exec_flat.reshape(B, P, nb)
        for br in range(nb):
            nodes_list.append(nodes_all[:, :, br])
            finite_list.append(finite_b[:, :, br])
            trust_list.append(trust_b[:, :, br])
            children.append(child_b[:, :, br])
            gains.append(gain_b[:, :, br])
            deltas.append(delta_b[:, :, br])
            branch_ids.append(torch.full((B, P), br, dtype=torch.long, device=p.device))
            no_ops.append(~ok_b[:, :, br])
            valids.append(ok_b[:, :, br])
            execs.append(exec_b[:, :, br])
            hidden_last = hidden_all[:, :, br]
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
            # selective evolution (generalization): preserve already-optimal parents
            # (easy scenes) — only evolve parents with room to improve.
            if self.cfg.evolve_score_threshold > 0:
                no_op = no_op | (pdms_parent > self.cfg.evolve_score_threshold)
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
                    no_op: torch.Tensor, parent_valid: torch.Tensor,
                    child_start: Optional[int] = None):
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
        cs = self.cfg.n_roots if child_start is None else child_start
        child_ids = torch.arange(cs, cs + self.cfg.parent_slots,
                                 device=p1.device)[None].expand_as(p1)
        p2 = torch.where(accept, child_ids, p1)
        return p2, accept, delta

    def forward(self, proposals_roots: torch.Tensor, scene_features: torch.Tensor,
                ego_token: torch.Tensor, v0: torch.Tensor) -> Dict[str, torch.Tensor]:
        B = proposals_roots.shape[0]
        device, dtype = proposals_roots.device, proposals_roots.dtype
        R, P, pool = self.cfg.n_roots, self.cfg.parent_slots, self._pool
        v0 = v0.to(dtype=dtype)
        bank = CandidateBank(B, pool, self.cfg.depth + 1, self.dim, device, dtype)
        geo_valid = torch.isfinite(proposals_roots).all(dim=(-1, -2))
        safe_roots = torch.where(geo_valid[:, :, None, None], proposals_roots,
                                 torch.zeros_like(proposals_roots))
        h0 = self.pos_embed(safe_roots.detach().reshape(B, R, -1))
        bank.register(torch.arange(R, device=device), proposals_roots, h0,
                      parents=None, generation=0, geometry_valid=geo_valid)
        kv = self.shared.project_kv(scene_features)
        if self._wave_device != device:
            self._wave_tables_dev = {
                w: (t[0].to(device), t[1].to(device),
                    [(ids.to(device), tgt, sl) for ids, tgt, sl in t[2]], t[3].to(device))
                for w, t in self._wave_tables.items()}
            self._wave_device = device

        p_prev = None
        edit_prev = None
        accept = None
        fallback = None
        route_logits = None
        parents: Dict[int, torch.Tensor] = {}
        edits: Dict[int, object] = {}
        readouts: Dict[str, object] = {}
        for wave, jobs in enumerate(self._waves, 1):
            h_rows, real, groups, src_depths = bank.pack(
                jobs, self.cfg.query_cap, precomputed=self._wave_tables_dev[wave - 1])
            out = self.shared.step(h_rows, src_depths, kv)
            out = torch.where(real[None, :, None], out, torch.zeros_like(out))
            bank.write_live(groups, out)
            if wave not in self._round_triggers:
                continue
            k = self._round_triggers[wave]
            if k == 1:
                comp1, pdm1, pdms1, probs1 = self._readout(bank.h[1][:, :R], ego_token)
                readouts["h1"] = (comp1, pdm1, pdms1, probs1)
                if self.router_enabled:
                    vr = bank.geometry_valid[:, :R].clone()
                    denom = vr.sum(dim=1, keepdim=True).clamp(min=1).to(h0.dtype)
                    pooled = (bank.h[1][:, :R] * vr[..., None]).sum(dim=1) / denom
                    ego = ego_token.reshape(B, self.dim)
                    route_logits = self.router_head(torch.cat([pooled, ego], dim=-1))
                p1, fallback = self._select_parents(bank, pdms1, probs1)
                hp1 = bank.h[1].gather(1, p1[:, :, None].expand(B, P, self.dim))
                pp1 = {kk: v.gather(1, p1) for kk, v in probs1.items()}
                edit1 = self._edit_round(bank, p1, 0, hp1, pp1, pdms1.gather(1, p1), v0, None)
                cvalid = (torch.isfinite(edit1["child"]).all(dim=(-1, -2))
                          & bank.geometry_valid.gather(1, p1))
                c1_geom = edit1["child"].to(dtype)
                bank.register(torch.arange(R, R + P, device=device), c1_geom,
                              self._child_h0(c1_geom, hp1),
                              parents=p1, generation=1, geometry_valid=cvalid,
                              no_op=edit1["no_op"], branch=edit1["branch"])
                parents[1] = p1; edits[1] = edit1
                p_prev = p1; edit_prev = edit1
            else:
                # round k>=2: adjudicate C_{k-1} (slots cstart..cstart+P) vs kept parents
                cstart = R + (k - 2) * P
                hp = bank.h[k].gather(1, p_prev[:, :, None].expand(B, P, self.dim))
                hc = bank.h[k][:, cstart:cstart + P]
                comp_p, pdm_p, pdms_p, probs_p = self._readout(hp, ego_token)
                comp_c, pdm_c, pdms_c, probs_c = self._readout(hc, ego_token)
                readouts[f"h{k}_parent"] = (comp_p, pdm_p, pdms_p, probs_p)
                readouts[f"h{k}_child"] = (comp_c, pdm_c, pdms_c, probs_c)
                parent_valid = bank.geometry_valid.gather(1, p_prev)
                child_valid = bank.geometry_valid[:, cstart:cstart + P]
                p_k, accept, delta_k = self._adjudicate(
                    p_prev, probs_p, probs_c, pdms_p, pdms_c, child_valid,
                    edit_prev["no_op"], parent_valid, child_start=cstart)
                hist = {
                    "edit_residual": edit_prev["delta_full"][..., [0, 3, 7, 8, 11, 15]],
                    "delta_h2": delta_k,
                    "accepted": accept,
                    "rejected_delta": edit_prev["delta_full"],
                }
                hp_keep = bank.h[k].gather(1, p_k[:, :, None].expand(B, P, self.dim))
                pp_keep = {kk: torch.where(accept, probs_c[kk], probs_p[kk]) for kk in COMPONENT_KEYS}
                pdms_keep = torch.where(accept, pdms_c, pdms_p)
                keep_finite = torch.isfinite(pdms_keep)
                for kk in COMPONENT_KEYS:
                    keep_finite = keep_finite & torch.isfinite(pp_keep[kk])
                edit_k = self._edit_round(bank, p_k, k - 1, hp_keep, pp_keep, pdms_keep, v0, hist,
                                          history_mask=keep_finite)
                cvalid_k = (torch.isfinite(edit_k["child"]).all(dim=(-1, -2))
                            & bank.geometry_valid.gather(1, p_k))
                ck_geom = edit_k["child"].to(dtype)
                bank.register(torch.arange(R + (k - 1) * P, R + k * P, device=device), ck_geom,
                              self._child_h0(ck_geom, hp_keep),
                              parents=p_k, generation=k, geometry_valid=cvalid_k,
                              no_op=edit_k["no_op"], branch=edit_k["branch"])
                parents[k] = p_k; edits[k] = edit_k
                p_prev = p_k; edit_prev = edit_k

        D = self.cfg.depth
        comp3, pdm3, pdms3, probs3 = self._readout(bank.h[D], ego_token, pool=True)
        readouts[f"h{D}"] = (comp3, pdm3, pdms3, probs3)
        readouts["final"] = (comp3, pdm3, pdms3, probs3)
        final_valid = bank.geometry_valid & torch.isfinite(pdm3)
        route = None
        if self.router_enabled and route_logits is not None:
            route = route_logits.argmax(dim=1)
            final_valid = final_valid & (bank.generation <= route[:, None])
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
            "p1": parents.get(1), "p2": parents.get(2), "accept": accept,
            "fallback_scene": fallback,
            "emergency": emergency,
            "edit1": edits.get(1), "edit2": edits.get(2),
            "parents": parents, "edits": edits,
            "readouts": readouts,
            "route_logits": route_logits,
            "route": route,
        }