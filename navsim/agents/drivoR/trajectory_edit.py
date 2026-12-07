"""Pure-tensor trajectory geometry for Loop Evolution control edits.

Conventions (NAVSIM v1, DrivoR): trajectories are [8, 3] = (x, y, heading) in the
ego-local frame at 0.5 s spacing (dt=0.5), headings in radians. The ego starts at
the origin with heading 0 and current planar speed v0.

Control representation: per-segment acceleration a[8] and curvature kappa[8],
approximately inverted from the 8 displacements (origin prepended) and wrapped
heading differences. Reintegration uses the plan's forward model:
    v_next = max(0, v + a*dt); v_mid = (v + v_next)/2
    dpsi   = v_mid * kappa * dt; psi_mid = psi + dpsi/2
    pos   += v_mid * dt * (cos psi_mid, sin psi_mid); psi = wrap(psi + dpsi)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

DT = 0.5
TWO_PI = 2.0 * math.pi


def wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    return (angle + math.pi) % TWO_PI - math.pi


@dataclass
class EditThresholds:
    max_delta_a: float = 0.8          # m/s^2 per-segment edit clamp
    max_delta_kappa: float = 0.015    # 1/m per-segment edit clamp
    max_delta_a_rate: float = 0.6     # successive |Δa| change limit
    max_delta_kappa_rate: float = 0.01
    v_floor: float = 0.5              # m/s denominator floor for curvature
    trust_radius: float = 3.0         # max child-parent position deviation (m)
    recon_tol: float = 0.15           # max base reintegration error (m)
    dedup_tol: float = 0.01           # mean-L1 dedup tolerance (m); calibration start


def extract_controls(
    geometry: torch.Tensor,
    v0: torch.Tensor,
    thresholds: EditThresholds,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Invert per-segment (a, kappa) from geometry.

    geometry: [B, K, 8, 3]; v0: [B] current planar speed (m/s, signed longitudinal).
    Returns a[B,K,8], kappa[B,K,8], recon_err[B,K], editable[B,K] (bool).
    Reverse / low-speed / poorly-reconstructable parents are keep-only.
    """
    B, K = geometry.shape[:2]
    origin = torch.zeros(B, K, 1, 3, dtype=geometry.dtype, device=geometry.device)
    pts = torch.cat([origin, geometry], dim=2)  # [B,K,9,3]
    disp = pts[:, :, 1:, :2] - pts[:, :, :-1, :2]  # [B,K,8,2]
    seg_len = disp.norm(dim=-1)  # [B,K,8]
    seg_speed = seg_len / DT

    heading = geometry[:, :, :, 2]  # [B,K,8]
    psi_prev = torch.cat([torch.zeros(B, K, 1, dtype=heading.dtype, device=heading.device),
                          heading[:, :, :-1]], dim=2)  # psi_0 = 0
    dpsi = wrap_angle(heading - psi_prev)  # [B,K,8]
    psi_mid = psi_prev + dpsi / 2.0
    direction = torch.stack([psi_mid.cos(), psi_mid.sin()], dim=-1)  # [B,K,8,2]
    longitudinal = (disp * direction).sum(-1)  # signed longitudinal displacement
    sign = torch.where(longitudinal >= 0,
                       torch.ones_like(longitudinal), -torch.ones_like(longitudinal))
    v_seg = seg_speed * sign  # [B,K,8]

    # Exact inverse of the plan's forward model, tracking the forward velocity
    # state: v_next[i] = 2*v_seg[i] - v_state[i] makes v_mid = v_seg, so position
    # steps reproduce seg_len and heading steps reproduce dpsi. Where v_next would
    # be negative the forward clamp breaks exactness -> recon gate keeps parent.
    v_state = v0[:, None].expand(B, K)
    a_list = []
    for i in range(v_seg.shape[-1]):
        v_next = 2.0 * v_seg[:, :, i] - v_state
        a_list.append((v_next - v_state) / DT)
        v_state = v_next
    a = torch.stack(a_list, dim=-1)  # [B,K,8]
    kappa = dpsi / (v_seg.abs().clamp(min=thresholds.v_floor) * DT)

    recon = reintegrate(a, kappa, v0)
    recon_err = (recon[:, :, :, :2] - geometry[:, :, :, :2]).norm(dim=-1).amax(dim=-1)
    heading_err = wrap_angle(recon[:, :, :, 2] - geometry[:, :, :, 2]).abs().amax(dim=-1)
    reverse = (v_seg < -0.1).any(dim=-1)
    editable = (recon_err <= thresholds.recon_tol) & (heading_err <= 0.1) & ~reverse
    editable = editable & torch.isfinite(a).all(dim=-1) & torch.isfinite(kappa).all(dim=-1)
    return a, kappa, recon_err, editable


def reintegrate(a: torch.Tensor, kappa: torch.Tensor, v0: torch.Tensor) -> torch.Tensor:
    """Forward model: a,kappa [B,K,8], v0 [B] -> geometry [B,K,8,3]."""
    B, K = a.shape[:2]
    pos = torch.zeros(B, K, 2, dtype=a.dtype, device=a.device)
    psi = torch.zeros(B, K, dtype=a.dtype, device=a.device)
    v = v0[:, None].expand(B, K).clone()
    out = []
    for i in range(a.shape[-1]):
        v_next = (v + a[:, :, i] * DT).clamp(min=0.0)
        v_mid = (v + v_next) / 2.0
        dpsi = v_mid * kappa[:, :, i] * DT
        psi_mid = psi + dpsi / 2.0
        pos = pos + (v_mid * DT)[:, :, None] * torch.stack([psi_mid.cos(), psi_mid.sin()], dim=-1)
        psi = wrap_angle(psi + dpsi)
        v = v_next
        out.append(torch.cat([pos, psi[:, :, None]], dim=-1))
    return torch.stack(out, dim=2)


def project_edit(
    delta_nodes: torch.Tensor,
    thresholds: EditThresholds,
) -> torch.Tensor:
    """Clamp 3 acceleration + 3 curvature residual nodes (indices 0,3,7),
    rate-limit, then linearly interpolate to 8 segments. delta_nodes: [B,K,6]."""
    da = delta_nodes[..., :3].clamp(-thresholds.max_delta_a, thresholds.max_delta_a)
    dk = delta_nodes[..., 3:].clamp(-thresholds.max_delta_kappa, thresholds.max_delta_kappa)

    def rate_limit(x: torch.Tensor, limit: float) -> torch.Tensor:
        # sequential clamp on successive differences (nodes 0->1->2)
        x1 = x[..., :1] + (x[..., 1:2] - x[..., :1]).clamp(-limit, limit)
        x2 = x1 + (x[..., 2:3] - x1).clamp(-limit, limit)
        return torch.cat([x[..., :1], x1, x2], dim=-1)

    da = rate_limit(da, thresholds.max_delta_a_rate)
    dk = rate_limit(dk, thresholds.max_delta_kappa_rate)
    nodes = torch.cat([da, dk], dim=-1)  # [B,K,6]
    # interpolate nodes at indices 0,3,7 to 8 segments
    idx = torch.tensor([0.0, 3.0, 7.0], dtype=nodes.dtype, device=nodes.device)
    grid = torch.arange(8, dtype=nodes.dtype, device=nodes.device)
    # piecewise-linear weights [8,3]
    w = torch.zeros(8, 3, dtype=nodes.dtype, device=nodes.device)
    for j in range(8):
        t = float(grid[j])
        if t <= 3.0:
            f = t / 3.0
            w[j, 0], w[j, 1] = 1.0 - f, f
        else:
            f = (t - 3.0) / 4.0
            w[j, 1], w[j, 2] = 1.0 - f, f
    da8 = nodes[..., :3] @ w.t()
    dk8 = nodes[..., 3:] @ w.t()
    return torch.cat([da8, dk8], dim=-1)  # [B,K,16]


def apply_edit(
    parent_geometry: torch.Tensor,
    a_parent: torch.Tensor,
    kappa_parent: torch.Tensor,
    v0: torch.Tensor,
    delta_full: torch.Tensor,
    thresholds: EditThresholds,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reintegrate edited controls. Zero edit copies parent geometry exactly.
    Returns child_geometry[B,K,8,3], finite[B,K], in_trust[B,K]."""
    da = delta_full[..., :8]
    dk = delta_full[..., 8:]
    zero = (delta_full.abs().amax(dim=-1) == 0)
    child = reintegrate(a_parent + da, kappa_parent + dk, v0)
    child = torch.where(zero[:, :, None, None], parent_geometry, child)
    finite = torch.isfinite(child).all(dim=(-1, -2))
    dev = (child[:, :, :, :2] - parent_geometry[:, :, :, :2]).norm(dim=-1).amax(dim=-1)
    in_trust = dev <= thresholds.trust_radius
    return child, finite, in_trust


def dedup_mask(
    child: torch.Tensor,
    existing: torch.Tensor,
    existing_valid: torch.Tensor,
    tol: float,
) -> torch.Tensor:
    """True where child duplicates an existing valid geometry (mean-L1 < tol).
    child [B,K,8,3], existing [B,N,8,3], existing_valid [B,N]."""
    dist = (child[:, :, None] - existing[:, None]).abs().mean(dim=(-1, -2))  # [B,K,N]
    dist = dist.masked_fill(~existing_valid[:, None, :], float("inf"))
    return dist.amin(dim=-1) < tol