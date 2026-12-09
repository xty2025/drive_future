"""Loop Evolution regressions (plan v2 §8). CPU, deterministic, eval-mode unless noted.

Covers: 7-wave schedule vs sequential reference; padding/order invariance;
emergency/fallback/cycling parent rules; zero-edit exact copy; heading wrap;
low-speed parents; B>1 with per-scene parents; gradient flow from all three
exits into the one shared block; official->loop migration; label masking.
"""
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from navsim.agents.drivoR.loop_evolution import (  # noqa: E402
    WAVES, COMPONENT_KEYS, CandidateBank, LoopConfig, LoopEvolution, SharedCandidateBlock,
    score_readout, stable_topk,
)
from navsim.agents.drivoR.score_module.scorer import Scorer  # noqa: E402
from navsim.agents.drivoR.trajectory_edit import (  # noqa: E402
    EditThresholds, apply_edit, extract_controls, project_edit, reintegrate, wrap_angle,
)

DIM = 16
FFN = 32


def small_config(proposal_num=48):
    return OmegaConf.create({
        "tf_d_model": DIM, "tf_d_ffn": FFN, "refiner_num_heads": 1,
        "proposal_num": proposal_num, "num_poses": 8, "b2d": False,
        "double_score": False, "agent_pred": False, "area_pred": False,
        "bev_map": False, "bev_agent": False, "one_token_per_traj": True,
    })


def build_loop(seed=0, loop_cfg=None):
    torch.manual_seed(seed)
    cfg = small_config()
    pos_embed = nn.Sequential(nn.Linear(24, FFN), nn.ReLU(), nn.Linear(FFN, DIM))
    scorer = Scorer(cfg)
    weights = {"noc": 1.0, "dac": 1.0, "ddc": 0.0, "ttc": 5.0, "ep": 5.0, "comfort": 2.0}
    loop = LoopEvolution(cfg, loop_cfg or LoopConfig(), pos_embed, scorer, weights)
    loop.eval()
    return loop


def inputs(B=2, seed=1):
    g = torch.Generator().manual_seed(seed)
    proposals = torch.randn(B, 48, 8, 3, generator=g) * 0.5
    proposals[:, :, :, 2] = proposals[:, :, :, 2].clamp(-math.pi, math.pi)
    scene = torch.randn(B, 8, DIM, generator=g)
    ego = torch.randn(B, 1, DIM, generator=g)
    v0 = torch.rand(B, generator=g) * 5 + 1
    return proposals, scene, ego, v0


def sequential_reference(loop, proposals, scene, ego, v0):
    """Depth-ordered reference: all A h1 -> C1 -> A/C1 h2 -> C2 -> all h3.
    Uses the same modules; only the packing order differs from WAVES."""
    B = proposals.shape[0]
    device = proposals.device
    bank = CandidateBank(B, 64, 4, DIM, device, proposals.dtype)
    h0 = loop.pos_embed(proposals.detach().reshape(B, 48, -1))
    valid = torch.isfinite(proposals).all(dim=(-1, -2))
    bank.register(torch.arange(48), proposals, h0, None, 0, valid)
    kv = loop.shared.project_kv(scene)

    def step_rows(ids, src, dst):
        h = bank.h[src][:, ids]
        out = loop.shared.step(h, torch.full((len(ids),), src, dtype=torch.long), kv)
        idx = ids[None, :, None].expand(B, len(ids), DIM)
        bank.h[dst] = bank.h[dst].scatter(1, idx, out)

    step_rows(torch.arange(48), 0, 1)
    comp1, pdm1, pdms1, probs1 = loop._readout(bank.h[1][:, :48], ego)
    p1, fallback = loop._select_parents(bank, pdms1, probs1)
    hp1 = bank.h[1].gather(1, p1[:, :, None].expand(B, 8, DIM))
    pp1 = {k: v.gather(1, p1) for k, v in probs1.items()}
    edit1 = loop._edit_round(bank, p1, 0, hp1, pp1, pdms1.gather(1, p1), v0, None)
    cvalid = (torch.isfinite(edit1["child"]).all(dim=(-1, -2))
              & bank.geometry_valid.gather(1, p1))
    bank.register(torch.arange(48, 56), edit1["child"],
                  loop._child_h0(edit1["child"], hp1), p1, 1, cvalid,
                  edit1["no_op"], edit1["branch"])
    step_rows(torch.arange(48), 1, 2)
    step_rows(torch.arange(48, 56), 0, 1)
    step_rows(torch.arange(48, 56), 1, 2)
    hp2 = bank.h[2].gather(1, p1[:, :, None].expand(B, 8, DIM))
    comp2p, pdm2p, pdms2p, probs2p = loop._readout(hp2, ego)
    comp2c, pdm2c, pdms2c, probs2c = loop._readout(bank.h[2][:, 48:56], ego)
    p2, accept, delta = loop._adjudicate(
        p1, probs2p, probs2c, pdms2p, pdms2c,
        bank.geometry_valid[:, 48:56], edit1["no_op"], bank.geometry_valid.gather(1, p1))
    hist = {"edit_residual": edit1["delta_full"][..., [0, 3, 7, 8, 11, 15]],
            "delta_h2": delta, "accepted": accept, "rejected_delta": edit1["delta_full"]}
    hp2k = bank.h[2].gather(1, p2[:, :, None].expand(B, 8, DIM))
    pp2 = {k: torch.where(accept, probs2c[k], probs2p[k]) for k in probs2p}
    pdms_keep = torch.where(accept, pdms2c, pdms2p)
    keep_finite = torch.isfinite(pdms_keep)
    for k in pp2:
        keep_finite = keep_finite & torch.isfinite(pp2[k])
    edit2 = loop._edit_round(bank, p2, 1, hp2k, pp2, pdms_keep, v0, hist,
                             history_mask=keep_finite)
    cvalid2 = (torch.isfinite(edit2["child"]).all(dim=(-1, -2))
               & bank.geometry_valid.gather(1, p2))
    bank.register(torch.arange(56, 64), edit2["child"],
                  loop._child_h0(edit2["child"], hp2k), p2, 2, cvalid2,
                  edit2["no_op"], edit2["branch"])
    step_rows(torch.arange(56, 64), 0, 1)
    step_rows(torch.arange(56, 64), 1, 2)
    step_rows(torch.arange(64), 2, 3)
    comp3, pdm3, pdms3, probs3 = loop._readout(bank.h[3], ego, pool=True)
    final_valid = bank.geometry_valid & torch.isfinite(pdm3)
    masked = pdm3.masked_fill(~final_valid, -float("inf"))
    emergency = ~final_valid.any(dim=1)
    selected = masked.argmax(dim=1)
    selected = torch.where(emergency, torch.zeros_like(selected), selected)
    return {"bank": bank, "p1": p1, "p2": p2, "accept": accept, "selected": selected,
            "pdm3": pdm3, "pdms3": pdms3, "edit1": edit1, "edit2": edit2,
            "fallback": fallback, "emergency": emergency}


def test_wave_schedule_matches_sequential_reference():
    loop = build_loop(seed=3)
    proposals, scene, ego, v0 = inputs(B=3, seed=7)
    with torch.no_grad():
        out = loop(proposals, scene, ego, v0)
        ref = sequential_reference(loop, proposals, scene, ego, v0)
    assert torch.equal(out["p1"], ref["p1"])
    assert torch.equal(out["p2"], ref["p2"])
    assert torch.equal(out["accept"], ref["accept"])
    assert torch.equal(out["selected"], ref["selected"])
    assert torch.allclose(out["pdm_score"], ref["pdm3"], atol=1e-6)
    assert torch.allclose(out["bank"].geometry, ref["bank"].geometry, atol=1e-6)
    for d in range(4):
        assert torch.allclose(out["bank"].h[d], ref["bank"].h[d], atol=1e-5)
    for key in ("no_op", "branch", "generation", "parent_id"):
        assert torch.equal(out[key], getattr(ref["bank"], key))


def test_wave_matches_reference_with_carryover_and_film():
    cfg = LoopConfig(hidden_carryover=0.1, film_conditioning=True, scorer_adapters=True,
                     pool_context=True)
    loop = build_loop(seed=3, loop_cfg=cfg)
    proposals, scene, ego, v0 = inputs(B=3, seed=7)
    with torch.no_grad():
        out = loop(proposals, scene, ego, v0)
        ref = sequential_reference(loop, proposals, scene, ego, v0)
    assert torch.equal(out["p1"], ref["p1"])
    assert torch.equal(out["selected"], ref["selected"])
    assert torch.allclose(out["pdm_score"], ref["pdm3"], atol=1e-5)
    for d in range(4):
        assert torch.allclose(out["bank"].h[d], ref["bank"].h[d], atol=1e-4)
    # carryover makes child h0 differ from pure geometry embedding
    p1 = out["p1"]
    pure = loop.pos_embed(out["bank"].geometry[:, 48:56].reshape(3, 8, -1))
    assert not torch.allclose(out["bank"].h[0][:, 48:56], pure, atol=1e-6)


def test_independent_scorer_wave_matches_reference():
    cfg = LoopConfig(hidden_carryover=0.1, scorer_adapters=True, pool_context=True,
                     pool_self_attn=True, scorer_mode="independent")
    loop = build_loop(seed=3, loop_cfg=cfg)
    proposals, scene, ego, v0 = inputs(B=3, seed=7)
    with torch.no_grad():
        out = loop(proposals, scene, ego, v0)
        ref = sequential_reference(loop, proposals, scene, ego, v0)
    assert torch.equal(out["p1"], ref["p1"])
    assert torch.equal(out["selected"], ref["selected"])
    assert torch.allclose(out["pdm_score"], ref["pdm3"], atol=1e-5)
    for d in range(4):
        assert torch.allclose(out["bank"].h[d], ref["bank"].h[d], atol=1e-4)
    # independent blocks receive gradient from the readouts
    loop.train()
    out = loop(proposals, scene, ego, v0)
    out["pdm_score"].sum().backward()
    for d in range(3):
        assert loop.shared.blocks[d].q_proj.weight.grad.abs().sum() > 0


def test_additive_evolution_pool80():
    cfg = LoopConfig(n_roots=64, parent_slots=8, n_branches=4, scorer_mode="shared")
    loop = build_loop(seed=3, loop_cfg=cfg)
    g = torch.Generator().manual_seed(7)
    proposals = torch.randn(2, 64, 8, 3, generator=g) * 0.3
    scene = torch.randn(2, 8, DIM, generator=g)
    ego = torch.randn(2, 1, DIM, generator=g)
    v0 = torch.rand(2, generator=g) * 5 + 1
    with torch.no_grad():
        out = loop(proposals, scene, ego, v0)
    assert out["proposals"].shape == (2, 80, 8, 3)  # 64 roots + 8 C1 + 8 C2 (additive)
    assert torch.isfinite(out["pdm_score"]).all()
    assert out["pdm_score"].shape == (2, 80)
    # all 64 roots preserved in pool (coverage/generalization)
    assert torch.allclose(out["proposals"][:, :64], proposals, atol=1e-5)


def test_padding_width_invariance():
    proposals, scene, ego, v0 = inputs(B=2, seed=11)
    outs = []
    for cap in (32, 48, 64):
        loop = build_loop(seed=5, loop_cfg=LoopConfig(query_cap=cap))
        with torch.no_grad():
            outs.append(loop(proposals, scene, ego, v0))
    for o in outs[1:]:
        assert torch.equal(o["selected"], outs[0]["selected"])
        assert torch.allclose(o["pdm_score"], outs[0]["pdm_score"], atol=1e-6)
        assert torch.allclose(o["bank"].geometry, outs[0]["bank"].geometry, atol=1e-6)


def test_wave_table_row_counts():
    counts = [sum(e - s for (s, e, _) in jobs) for jobs in WAVES]
    assert counts == [28, 28, 28, 28, 28, 28, 24]
    assert sum(counts) == 192  # 64 candidates x 3 depths
    assert max(counts) <= 32


def test_emergency_all_invalid():
    loop = build_loop(seed=1)
    proposals, scene, ego, v0 = inputs(B=2, seed=2)
    proposals[:] = float("nan")
    with torch.no_grad():
        out = loop(proposals, scene, ego, v0)
    assert bool(out["emergency"].all())
    assert torch.isfinite(out["trajectory"]).all()
    assert (out["trajectory"] == 0).all()


def test_few_valid_roots_cycle():
    scores = torch.tensor([[0.9, float("-inf"), 0.5, float("-inf")]])
    valid = torch.tensor([[True, False, True, False]])
    ids = stable_topk(scores, valid, 8)
    assert ids.tolist() == [[0, 2, 0, 2, 0, 2, 0, 2]]


def test_zero_edit_copies_parent_exactly():
    th = EditThresholds()
    parent = torch.randn(1, 1, 8, 3) * 0.3
    v0 = torch.tensor([3.0])
    a, k, _, _ = extract_controls(parent, v0, th)
    child, finite, trust = apply_edit(parent, a, k, v0, torch.zeros(1, 1, 16), th)
    assert torch.equal(child, parent)
    assert bool(finite.all() and trust.all())


def test_heading_wrap_and_low_speed():
    th = EditThresholds()
    psi = torch.tensor([[[[3.0], [-3.0]]]])
    assert torch.allclose(wrap_angle(psi), psi, atol=1e-6)
    parent = torch.zeros(1, 1, 8, 3)  # stationary
    a, k, err, editable = extract_controls(parent, torch.zeros(1), th)
    assert torch.isfinite(a).all() and torch.isfinite(k).all()
    assert bool(editable.all())  # stationary parent reconstructs exactly
    child = reintegrate(a, k, torch.zeros(1))
    assert torch.allclose(child, parent, atol=1e-6)


def test_edit_clamps_and_interp():
    th = EditThresholds()
    nodes = torch.tensor([[10.0, -10.0, 10.0, 1.0, -1.0, 1.0]])
    full = project_edit(nodes, th)
    assert full[..., :8].abs().max() <= th.max_delta_a + 1e-6
    assert full[..., 8:].abs().max() <= th.max_delta_kappa + 1e-6
    assert full.shape == (1, 16)


def test_gradient_flow_three_exits():
    loop = build_loop(seed=9)
    loop.train()
    proposals, scene, ego, v0 = inputs(B=2, seed=4)
    out = loop(proposals, scene, ego, v0)
    loss = (out["readouts"]["h1"][1].sum() + out["readouts"]["h2_parent"][1].sum()
            + out["readouts"]["h2_child"][1].sum() + out["pdm_score"].sum()
            + out["edit1"]["gain_pred"].sum() + out["edit2"]["gain_pred"].sum())
    loss.backward()
    shared = loop.shared
    for name, p in shared.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"no grad: shared.{name}"
    assert shared.q_proj.weight.grad.abs().sum() > 0
    assert shared.depth_embedding.grad.abs().sum() > 0
    assert loop.edit_mlp[0].weight.grad.abs().sum() > 0
    assert loop.gain_mlp[0].weight.grad.abs().sum() > 0
    assert loop.branch_bias.grad.abs().sum() > 0


def test_score_readout_matches_upstream_formula():
    comp = {k: torch.randn(2, 5) for k in
            ("no_at_fault_collisions", "drivable_area_compliance",
             "time_to_collision_within_bound", "ego_progress",
             "driving_direction_compliance", "comfort")}
    w = {"noc": 1.0, "dac": 1.0, "ddc": 0.0, "ttc": 5.0, "ep": 5.0, "comfort": 2.0}
    pdm, pred_pdms, probs = score_readout(comp, w)
    nc = comp["no_at_fault_collisions"].sigmoid()
    dac = comp["drivable_area_compliance"].sigmoid()
    ep = comp["ego_progress"].sigmoid()
    ttc = comp["time_to_collision_within_bound"].sigmoid()
    c = comp["comfort"].sigmoid()
    expect = nc.log() + dac.log() + (5 * ep + 5 * ttc + 2 * c).log()
    assert torch.allclose(pdm, expect, atol=1e-5)
    assert torch.allclose(pred_pdms, nc * dac * (5 * ep + 5 * ttc + 2 * c), atol=1e-5)


def test_label_masking_and_non_inplace_mapping():
    from navsim.agents.drivoR.layers.losses.loop_evolution_loss import label_validity
    raw = torch.ones(1, 3, 7) * 0.5
    raw[0, 1, 3] = 2.0  # TTC sentinel
    raw[0, 2, 6] = float("nan")
    ok = label_validity(raw)
    assert ok.tolist() == [[True, False, False]]
    nc = raw[..., 0]
    mapped = torch.where(nc == 0.5, torch.zeros_like(nc), nc)
    assert (raw[..., 0] == 0.5).all()  # raw untouched
    assert (mapped == 0).all()


def test_rejected_children_stay_in_final_pool():
    loop = build_loop(seed=13)
    proposals, scene, ego, v0 = inputs(B=2, seed=17)
    with torch.no_grad():
        out = loop(proposals, scene, ego, v0)
    bank = out["bank"]
    assert bool(bank.registered.all())  # all 64 slots registered
    assert out["pdm_score"].shape[1] == 64  # final ranking covers rejected C1/C2 too
    assert bool((bank.generation[:, 48:56] == 1).all())
    assert bool((bank.generation[:, 56:64] == 2).all())
    assert bool((bank.parent_id[:, :48] == -1).all())


def test_reverse_parent_keep_only():
    th = EditThresholds()
    # moving backward: x decreasing while heading ~0
    g = torch.zeros(1, 1, 8, 3)
    g[0, 0, :, 0] = -torch.arange(1, 9) * 1.0
    a, k, err, editable = extract_controls(g, torch.tensor([-3.0]), th)
    assert not bool(editable.any())


def test_child_h0_changes_and_parent_preserved():
    loop = build_loop(seed=19)
    proposals, scene, ego, v0 = inputs(B=1, seed=23)
    with torch.no_grad():
        out = loop(proposals, scene, ego, v0)
    bank = out["bank"]
    p1 = out["p1"]
    # every registered child geometry equals its submitted geometry; parents intact
    assert torch.allclose(bank.geometry[:, :48], proposals, atol=1e-6)
    diff = (bank.h[0][:, 48:56] - bank.h[0].gather(
        1, p1[:, :, None].expand(1, 8, DIM))).abs().amax(dim=-1)[0]
    noop = out["edit1"]["no_op"][0]
    assert bool((diff[~noop] > 0).all()) if bool((~noop).any()) else True
    assert bool((diff[noop] == 0).all()) if bool(noop.any()) else True


def test_nonfinite_kept_parent_falls_back():
    loop = build_loop(seed=29)
    proposals, scene, ego, v0 = inputs(B=1, seed=31)
    with torch.no_grad():
        out = loop(proposals, scene, ego, v0)
    bank = out["bank"]
    p2 = out["p2"]
    h2 = bank.h[2].gather(1, p2[:, :, None].expand(1, 8, DIM))
    probs = {k: torch.full((1, 8), float("nan")) for k in COMPONENT_KEYS}
    pdms = torch.full((1, 8), float("nan"))
    hist = {"edit_residual": torch.zeros(1, 8, 6), "delta_h2": torch.zeros(1, 8),
            "accepted": torch.zeros(1, 8, dtype=torch.bool),
            "rejected_delta": torch.zeros(1, 8, 16)}
    mask = torch.zeros(1, 8, dtype=torch.bool)  # all kept parents non-finite
    edit = loop._edit_round(bank, p2, 1, h2, probs, pdms, v0, hist, history_mask=mask)
    assert bool(edit["no_op"].all())
    parent_geom = bank.geometry.gather(1, p2[:, :, None, None].expand(1, 8, 8, 3))
    assert torch.equal(edit["child"], parent_geom)


def test_loss_forward_shapes_and_edit_signal():
    from navsim.agents.drivoR.layers.losses.loop_evolution_loss import LoopEvolutionLoss
    B = 2
    g = torch.Generator().manual_seed(5)
    props = torch.randn(B, 64, 8, 3, generator=g) * 0.3
    comp64 = {k: torch.randn(B, 64, generator=g) for k in COMPONENT_KEYS}
    comp48 = {k: torch.randn(B, 48, generator=g) for k in COMPONENT_KEYS}
    comp8 = {k: torch.randn(B, 8, generator=g) for k in COMPONENT_KEYS}
    probs64 = {k: v.sigmoid() for k, v in comp64.items()}
    probs48 = {k: v.sigmoid() for k, v in comp48.items()}
    probs8 = {k: v.sigmoid() for k, v in comp8.items()}
    pdm = torch.randn(B, 64, generator=g)
    edit = {
        "gain_pred": (torch.randn(B, 8, 4, generator=g) * 0.1).requires_grad_(True),
        "gains_both": (torch.randn(B, 8, 2, 4, generator=g) * 0.1).requires_grad_(True),
        "nodes_both": (torch.randn(B, 8, 2, 6, generator=g) * 0.1).requires_grad_(True),
        "children_both": torch.randn(B, 8, 2, 8, 3, generator=g) * 0.3,
        "attempted_exec": torch.ones(B, 8, 2, dtype=torch.bool),
        "attempted_valid": torch.ones(B, 8, 2, dtype=torch.bool),
        "no_op": torch.zeros(B, 8, dtype=torch.bool),
        "submitted_nodes": (torch.randn(B, 8, 6, generator=g) * 0.1).requires_grad_(True),
        "child": torch.randn(B, 8, 8, 3, generator=g) * 0.3,
    }
    pred = {
        "proposals": props,
        "proposal_list": [torch.randn(B, 48, 8, 3, generator=g) * 0.3 for _ in range(5)],
        "pred_logit": comp64, "pdm_score": pdm, "pred_pdms": pdm.exp(),
        "selected": torch.zeros(B, dtype=torch.long),
        "generation": torch.zeros(B, 64, dtype=torch.long),
        "parent_id": torch.full((B, 64), -1, dtype=torch.long),
        "geometry_valid": torch.ones(B, 64, dtype=torch.bool),
        "no_op": torch.zeros(B, 64, dtype=torch.bool),
        "p1": torch.arange(8)[None].expand(B, 8),
        "p2": torch.arange(8)[None].expand(B, 8),
        "accept": torch.zeros(B, 8, dtype=torch.bool),
        "fallback_scene": torch.zeros(B, dtype=torch.bool),
        "emergency": torch.zeros(B, dtype=torch.bool),
        "v0": torch.tensor([5.0, 3.0]),
        "readouts": {"h1": (comp48, pdm[:, :48], pdm[:, :48].exp(), probs48),
                     "h2_parent": (comp8, pdm[:, :8], pdm[:, :8].exp(), probs8),
                     "h2_child": (comp8, pdm[:, :8], pdm[:, :8].exp(), probs8)},
        "edit1": edit, "edit2": edit,
    }
    targets = {"trajectory": torch.randn(B, 8, 3, generator=g) * 0.3,
               "token": ["a" * 16, "b" * 16]}

    def fake_score(t, p, test=False):
        n = p.shape[1]
        scores = torch.rand(B, n, 7, generator=g)
        scores[..., 3] = torch.where(scores[..., 3] > 0.9, 2.0, scores[..., 3])
        return scores[..., 6], scores[..., 6].amax(1), scores, None, None, None

    cfg = OmegaConf.create({"loop_evolution": {"edit": {}}})
    loss = LoopEvolutionLoss()
    out = loss(targets, pred, cfg, fake_score)
    assert torch.isfinite(out["loss"])
    assert out["edit_loss"].item() > 0  # GT-based dense edit signal must fire
    out["loss"].backward()
    assert edit["nodes_both"].grad is not None and edit["nodes_both"].grad.abs().sum() > 0


def test_router_zero_init_preserves_roots():
    cfg = LoopConfig(n_roots=64, parent_slots=8, n_branches=4, router_enabled=True)
    loop = build_loop(seed=3, loop_cfg=cfg)
    g = torch.Generator().manual_seed(7)
    proposals = torch.randn(2, 64, 8, 3, generator=g) * 0.3
    scene = torch.randn(2, 8, DIM, generator=g)
    ego = torch.randn(2, 1, DIM, generator=g)
    v0 = torch.rand(2, generator=g) * 5 + 1
    with torch.no_grad():
        out = loop(proposals, scene, ego, v0)
    assert out["route_logits"].shape == (2, 3)
    # zero-init router => route 0 (preserve) => selection restricted to roots
    assert bool((out["route"] == 0).all())
    assert bool((out["selected"] < 64).all())
    root_masked = out["pdm_score"][:, :64].masked_fill(
        ~out["geometry_valid"][:, :64], -float("inf"))
    assert torch.equal(out["selected"], root_masked.argmax(dim=1))


def test_router_disabled_returns_none():
    loop = build_loop(seed=3, loop_cfg=LoopConfig(n_roots=64, parent_slots=8, n_branches=4))
    g = torch.Generator().manual_seed(7)
    proposals = torch.randn(2, 64, 8, 3, generator=g) * 0.3
    scene = torch.randn(2, 8, DIM, generator=g)
    ego = torch.randn(2, 1, DIM, generator=g)
    v0 = torch.rand(2, generator=g) * 5 + 1
    with torch.no_grad():
        out = loop(proposals, scene, ego, v0)
    assert out["route_logits"] is None and out["route"] is None
    assert not hasattr(loop, "router_head")


def test_router_gradient_flow():
    cfg = LoopConfig(n_roots=64, parent_slots=8, n_branches=4, router_enabled=True)
    loop = build_loop(seed=9, loop_cfg=cfg)
    loop.train()
    g = torch.Generator().manual_seed(4)
    proposals = torch.randn(2, 64, 8, 3, generator=g) * 0.3
    scene = torch.randn(2, 8, DIM, generator=g)
    ego = torch.randn(2, 1, DIM, generator=g)
    v0 = torch.rand(2, generator=g) * 5 + 1
    out = loop(proposals, scene, ego, v0)
    out["route_logits"].sum().backward()
    # output layer learns first (zero-init); gradient must reach the router head
    assert loop.router_head[-1].weight.grad.abs().sum() > 0


def test_router_oracle_labels_and_loss():
    from navsim.agents.drivoR.layers.losses.loop_evolution_loss import LoopEvolutionLoss
    B, pool, P = 2, 64, 8
    g = torch.Generator().manual_seed(5)
    props = torch.randn(B, pool, 8, 3, generator=g) * 0.3
    comp = {k: torch.randn(B, pool, generator=g) for k in COMPONENT_KEYS}
    comp8 = {k: torch.randn(B, P, generator=g) for k in COMPONENT_KEYS}
    comp48 = {k: torch.randn(B, 48, generator=g) for k in COMPONENT_KEYS}
    pdm = torch.randn(B, pool, generator=g)
    edit = {
        "gain_pred": torch.randn(B, P, 4, generator=g) * 0.1,
        "gains_both": torch.randn(B, P, 2, 4, generator=g) * 0.1,
        "nodes_both": torch.randn(B, P, 2, 6, generator=g) * 0.1,
        "children_both": torch.randn(B, P, 2, 8, 3, generator=g) * 0.3,
        "attempted_exec": torch.ones(B, P, 2, dtype=torch.bool),
        "no_op": torch.zeros(B, P, dtype=torch.bool),
        "submitted_nodes": torch.randn(B, P, 6, generator=g) * 0.1,
        "child": torch.randn(B, P, 8, 3, generator=g) * 0.3,
        "delta_full": torch.zeros(B, P, 16),
    }
    # scene0: roots 0.5, C1 0.6, C2 0.9 -> gain1>eps, gain2>eps -> route 2
    # scene1: all 0.7 -> gain1=gain2=0 -> route 0
    true = torch.full((B, pool), 0.7)
    true[0, :48] = 0.5
    true[0, 48:56] = 0.6
    true[0, 56:64] = 0.9
    route_logits = torch.zeros(B, 3, requires_grad=True)

    def one_hot(labels):
        t = torch.zeros(B, 3)
        t[torch.arange(B), labels] = 10.0
        return t.requires_grad_(True)

    pred = {
        "proposals": props,
        "proposal_list": [torch.randn(B, 48, 8, 3, generator=g) * 0.3 for _ in range(5)],
        "pred_logit": comp, "pdm_score": pdm, "pred_pdms": pdm.exp(),
        "selected": torch.zeros(B, dtype=torch.long),
        "generation": torch.zeros(B, pool, dtype=torch.long),
        "parent_id": torch.full((B, pool), -1, dtype=torch.long),
        "geometry_valid": torch.ones(B, pool, dtype=torch.bool),
        "no_op": torch.zeros(B, pool, dtype=torch.bool),
        "p1": torch.arange(P)[None].expand(B, P),
        "p2": torch.arange(P)[None].expand(B, P),
        "accept": torch.zeros(B, P, dtype=torch.bool),
        "fallback_scene": torch.zeros(B, dtype=torch.bool),
        "emergency": torch.zeros(B, dtype=torch.bool),
        "v0": torch.tensor([5.0, 3.0]),
        "readouts": {"h1": (comp48, pdm[:, :48], pdm[:, :48].exp(), {k: v.sigmoid() for k, v in comp48.items()}),
                     "h2_parent": (comp8, pdm[:, :P], pdm[:, :P].exp(), {k: v.sigmoid() for k, v in comp8.items()}),
                     "h2_child": (comp8, pdm[:, :P], pdm[:, :P].exp(), {k: v.sigmoid() for k, v in comp8.items()})},
        "edit1": edit, "edit2": edit,
        "route_logits": route_logits,
    }
    targets = {"trajectory": torch.randn(B, 8, 3, generator=g) * 0.3, "token": ["a" * 16, "b" * 16]}

    def fake_score(t, p, test=False):
        n = p.shape[1]
        s = torch.full((B, n, 7), 0.8)
        s[..., 6] = true if n == pool else torch.full((B, n), 0.8)
        return s[..., 6], s[..., 6].amax(1), s, None, None, None

    cfg = OmegaConf.create({"loop_evolution": {"edit": {}}})
    loss = LoopEvolutionLoss(router_weight=0.5, router_margin=0.01)
    # correct one-hot routing => route_acc 1.0; gradient reaches route_logits
    pred["route_logits"] = one_hot(torch.tensor([2, 0]))
    out = loss(targets, pred, cfg, fake_score)
    assert out["route_acc"].item() == 1.0
    assert out["router_loss"].item() >= 0
    out["loss"].backward()
    assert pred["route_logits"].grad is not None and pred["route_logits"].grad.abs().sum() > 0
    # wrong routing => route_acc 0.0
    pred["route_logits"] = one_hot(torch.tensor([0, 2]))
    out2 = loss(targets, pred, cfg, fake_score)
    assert out2["route_acc"].item() == 0.0


def test_three_round_evolution():
    cfg = LoopConfig(n_roots=64, parent_slots=8, n_branches=4, repair_rounds=3,
                     scorer_mode="shared")
    assert cfg.depth == 4 and cfg.pool == 88
    loop = build_loop(seed=3, loop_cfg=cfg)
    g = torch.Generator().manual_seed(7)
    proposals = torch.randn(2, 64, 8, 3, generator=g) * 0.3
    scene = torch.randn(2, 8, DIM, generator=g)
    ego = torch.randn(2, 1, DIM, generator=g)
    v0 = torch.rand(2, generator=g) * 5 + 1
    with torch.no_grad():
        out = loop(proposals, scene, ego, v0)
    assert out["proposals"].shape == (2, 88, 8, 3)  # 64 roots + 3*8 children
    assert out["pdm_score"].shape == (2, 88)
    assert torch.isfinite(out["pdm_score"]).all()
    assert len(out["edits"]) == 3 and len(out["parents"]) == 3
    assert torch.allclose(out["proposals"][:, :64], proposals, atol=1e-5)
    assert bool((out["generation"][:, 80:88] == 3).all())
    # every wave respects the query cap
    for jobs in loop._waves:
        assert sum(e - s for (s, e, _) in jobs) <= cfg.query_cap
    loop.train()
    out = loop(proposals, scene, ego, v0)
    (out["pdm_score"].sum() + out["edits"][3]["gain_pred"].sum()).backward()
    assert loop.edit_mlp[0].weight.grad.abs().sum() > 0
    assert loop.round_embedding.grad is not None
    assert loop.round_embedding.grad[2].abs().sum() > 0  # round-3 embedding trained


def test_migration_from_official_state():
    from navsim.agents.drivoR.drivor_model import DrivoRModel
    from navsim.agents.drivoR.loop_warmstart import migrate_official_to_loop
    import tempfile
    cfg = OmegaConf.load(ROOT / "navsim/planning/script/config/common/agent/drivoR.yaml").config
    for cam in ("cam_f0", "cam_l0", "cam_l1", "cam_l2", "cam_r0", "cam_r1", "cam_r2", "cam_b0"):
        cfg[cam] = []
    cfg.lidar_pc = []
    cfg.num_scene_tokens = 4
    torch.manual_seed(0)
    base = DrivoRModel(cfg)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "official.ckpt"
        torch.save({"state_dict": {f"agent._drivor_model.{k}": v for k, v in base.state_dict().items()}}, path)
        cfg48 = OmegaConf.merge(cfg, {"proposal_num": 48, "loop_evolution": {"enabled": True}})
        loop_model = DrivoRModel(cfg48)
        report = migrate_official_to_loop(loop_model, str(path))
    sd = loop_model.state_dict()
    d = int(cfg.tf_d_model)
    assert torch.equal(sd["init_feature.weight"], base.state_dict()["init_feature.weight"][:48])
    src = base.state_dict()
    layer = "scorer_attention.layers.0."
    in_w = src[layer + "cross_attn.attn.in_proj_weight"]
    assert torch.equal(sd["loop_evolution.shared.q_proj.weight"], in_w[:d])
    assert torch.equal(sd["loop_evolution.shared.k_proj.weight"], in_w[d:2 * d])
    assert torch.equal(sd["loop_evolution.shared.v_proj.weight"], in_w[2 * d:])
    assert (sd["loop_evolution.shared.depth_embedding"] == 0).all()
    assert "loop_evolution.shared.q_proj.weight" in report["migrated"]
    assert any(k.startswith("loop_evolution.edit_mlp") for k in report["fresh"])