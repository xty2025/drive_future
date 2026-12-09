"""Loop Evolution training loss (plan v2 §7).

L = L_base + 0.25*L_BCE,h1 + 0.5*L_BCE,h2 + λrank*L_rank + λedit*L_edit + λgain*L_gain

L_base keeps the official generator imitation/diversity on proposal_list (5x48)
and the six-head weighted BCE at h3 over the 64 bank geometries. Labels come from
the official training oracle on the *executed* bank geometries; label_ok excludes
TTC sentinels (2.0), non-finite and out-of-range rows. The 0.5->0 mapping for
NC/DDC is non-in-place so raw labels stay intact for gain/regression/diagnostics.
Every term normalizes by its valid count per scene, then averages over scenes;
empty sets contribute zero. Discrete decisions never backpropagate.
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

COMPONENTS = (
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "time_to_collision_within_bound",
    "ego_progress",
    "driving_direction_compliance",
    "comfort",
)
# target_scores last-dim order: NC, DAC, EP, TTC, C, DDC, PDMS
LABEL_INDEX = {
    "no_at_fault_collisions": 0,
    "drivable_area_compliance": 1,
    "ego_progress": 2,
    "time_to_collision_within_bound": 3,
    "comfort": 4,
    "driving_direction_compliance": 5,
}


def _zero_like(x: torch.Tensor) -> torch.Tensor:
    return (x.sum() * 0.0)


def masked_bce(logits: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(logits, gt, reduction="none") * mask
    cnt = mask.sum(dim=1)
    per_scene = loss.sum(dim=1) / cnt.clamp(min=1.0)
    has = cnt > 0
    if not bool(has.any()):
        return _zero_like(logits)
    return per_scene[has].mean()


def six_head_bce(comp: Dict[str, torch.Tensor], raw: torch.Tensor,
                 label_ok: torch.Tensor) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """raw [B,K,7], label_ok [B,K]. Non-in-place 0.5->0 for NC/DDC."""
    parts = {}
    total = None
    for key in COMPONENTS:
        gt = raw[..., LABEL_INDEX[key]]
        if key in ("no_at_fault_collisions", "driving_direction_compliance"):
            gt = torch.where(gt == 0.5, torch.zeros_like(gt), gt)
        mask = label_ok & torch.isfinite(gt)
        if key == "time_to_collision_within_bound":
            mask = mask & (raw[..., 3] != 2.0)
        part = masked_bce(comp[key], gt.to(comp[key].dtype), mask.to(comp[key].dtype))
        parts[key] = part
        total = part if total is None else total + part
    return total, parts


def label_validity(raw: torch.Tensor) -> torch.Tensor:
    comps = raw[..., :6]
    ok = torch.isfinite(raw).all(dim=-1)
    ok = ok & (comps >= 0).all(dim=-1) & (comps <= 1).all(dim=-1)
    ok = ok & (raw[..., 3] != 2.0)
    ok = ok & (raw[..., 6] >= 0) & (raw[..., 6] <= 1)
    return ok


class LoopEvolutionLoss(nn.Module):
    def __init__(self,
                 trajectory_weight: float = 1.0,
                 inter_weight: float = 1.0,
                 final_score_weight: float = 1.0,
                 prev_weight: float = 0.0,
                 h1_weight: float = 0.25,
                 h2_weight: float = 0.5,
                 rank_weight: float = 0.1,
                 rank_margin: float = 0.01,
                 rank_tol: float = 0.02,
                 edit_weight: float = 0.1,
                 edit_min_gain: float = 0.001,
                 gain_weight: float = 0.1,
                 self_imitation_weight: float = 0.0,
                 distill_anchor_weight: float = 0.0,
                 router_weight: float = 0.0,
                 router_margin: float = 0.01,
                 anti_override_weight: float = 0.0,
                 distill_easy_thr: float = 0.0,
                 fusion_router_weight: float = 0.0,
                 **kwargs):
        super().__init__()
        self.trajectory_weight = trajectory_weight
        self.inter_weight = inter_weight
        self.final_score_weight = final_score_weight
        self.prev_weight = prev_weight
        self.h1_weight = h1_weight
        self.h2_weight = h2_weight
        self.rank_weight = rank_weight
        self.rank_margin = rank_margin
        self.rank_tol = rank_tol
        self.edit_weight = edit_weight
        self.edit_min_gain = edit_min_gain
        self.gain_weight = gain_weight
        self.self_imitation_weight = self_imitation_weight
        self.distill_anchor_weight = distill_anchor_weight
        self.router_weight = router_weight
        self.router_margin = router_margin
        self.anti_override_weight = anti_override_weight
        self.distill_easy_thr = distill_easy_thr
        self.fusion_router_weight = fusion_router_weight

    def diversity_loss(self, proposals: torch.Tensor) -> torch.Tensor:
        dist = torch.linalg.norm(proposals[:, :, None] - proposals[:, None], dim=-1, ord=1).mean(-1)
        dist = dist + (dist == 0)
        return -dist.amin(1).amin(1).mean()

    def forward(self, targets: Dict[str, torch.Tensor], pred: Dict[str, torch.Tensor],
                config, scoring_function=None) -> Dict[str, torch.Tensor]:
        proposals = pred["proposals"]  # [B,64,8,3] executed bank geometries
        proposal_list = pred["proposal_list"]
        target_trajectory = targets["trajectory"]
        target_trajectory_long = targets.get("trajectory_long")

        final_scores, best_scores, target_scores, gt_states, gt_valid, gt_ego_areas = \
            scoring_function(targets, proposals, test=False)
        raw = target_scores.detach().clone()  # [B,64,7]
        label_ok = label_validity(raw)

        # ---- generator imitation + diversity (official semantics, prev_weight=0) ----
        trajectory_loss = proposals.sum() * 0.0
        for proposals_i in proposal_list:
            min_loss = torch.linalg.norm(
                proposals_i - target_trajectory[:, None], dim=-1, ord=1).mean(-1).amin(1).mean()
            if target_trajectory_long is not None:
                min_loss = min_loss + torch.linalg.norm(
                    proposals_i - target_trajectory_long[:, None], dim=-1, ord=1).mean(-1).amin(1).mean()
            inter_loss = self.diversity_loss(proposals_i)
            trajectory_loss = self.prev_weight * trajectory_loss + min_loss + inter_loss * self.inter_weight

        readouts = pred["readouts"]
        comp3 = pred["pred_logit"]
        h3_loss, h3_parts = six_head_bce(comp3, raw, label_ok)

        B = proposals.shape[0]
        pool = proposals.shape[1]
        edits = pred.get("edits")
        if not edits:
            edits = {k: pred[f"edit{k}"] for k in (1, 2) if pred.get(f"edit{k}") is not None}
        parents_map = pred.get("parents")
        if not parents_map:
            parents_map = {k: pred[f"p{k}"] for k in (1, 2) if pred.get(f"p{k}") is not None}
        rounds = sorted(edits.keys())
        n_rounds = max(len(rounds), 1)
        p1 = parents_map.get(1, pred.get("p1"))
        P = p1.shape[1]
        n_roots = pool - n_rounds * P

        # ---- h1 exit: roots ----
        comp1, _, _, _ = readouts["h1"]
        h1_loss, _ = six_head_bce(comp1, raw[:, :n_roots], label_ok[:, :n_roots])

        # ---- h{k} exits (k>=2): kept parents p_{k-1} + C_{k-1} children ----
        h2_loss = raw.sum() * 0.0
        n_exit = 0
        for k in range(2, n_rounds + 1):
            pk, ck = f"h{k}_parent", f"h{k}_child"
            if pk not in readouts or ck not in readouts or (k - 1) not in parents_map:
                continue
            p_prev = parents_map[k - 1]
            raw_parent = raw.gather(1, p_prev[:, :, None].expand(B, P, 7))
            ok_parent = label_ok.gather(1, p_prev)
            comp_kp, _, _, _ = readouts[pk]
            comp_kc, _, _, _ = readouts[ck]
            cstart = n_roots + (k - 2) * P
            hkp, _ = six_head_bce(comp_kp, raw_parent, ok_parent)
            hkc, _ = six_head_bce(comp_kc, raw[:, cstart:cstart + P], label_ok[:, cstart:cstart + P])
            h2_loss = h2_loss + 0.5 * (hkp + hkc)
            n_exit += 1
        if n_exit > 0:
            h2_loss = h2_loss / n_exit

        # ---- rank loss at h3 (valid pairs with true-score gap > tol) ----
        true_pdms = raw[..., 6]
        pred_pdms = pred["pred_pdms"].float()
        gap = true_pdms[:, :, None] - true_pdms[:, None, :]
        pair_ok = (label_ok[:, :, None] & label_ok[:, None, :]
                   & (gap > self.rank_tol))
        diff = pred_pdms[:, :, None] - pred_pdms[:, None, :]
        rank_elem = F.relu(self.rank_margin - diff) * pair_ok
        cnt = pair_ok.sum(dim=(1, 2))
        per_scene = rank_elem.sum(dim=(1, 2)) / cnt.clamp(min=1)
        has = cnt > 0
        rank_loss = per_scene[has].mean() if bool(has.any()) else _zero_like(pred_pdms)

        # ---- Conservative Anti-Override: penalize the student for over-rating a child
        # that the oracle says is NOT better than the best root (core fix for OOD child
        # inflation). Doubled when the best root is already good (true>=0.9). ----
        anti_override = _zero_like(pred_pdms)
        if self.anti_override_weight > 0 and pool > n_roots:
            rt = raw[..., 6][:, :n_roots].masked_fill(~label_ok[:, :n_roots], -float("inf"))
            best_root_true = rt.amax(dim=1)
            rp = pred_pdms[:, :n_roots].masked_fill(~label_ok[:, :n_roots], -float("inf"))
            best_root_pred = rp.amax(dim=1)
            child_true = raw[..., 6][:, n_roots:]
            child_pred = pred_pdms[:, n_roots:]
            child_ok = label_ok[:, n_roots:] & torch.isfinite(child_true)
            not_better = child_true <= best_root_true[:, None] + 0.01
            overrate = child_pred > best_root_pred[:, None] - self.rank_margin
            penal = child_ok & not_better & overrate & torch.isfinite(best_root_true[:, None])
            hinge = F.relu(child_pred - best_root_pred[:, None] + self.rank_margin)
            w = torch.where(best_root_true[:, None] >= 0.9, 2.0, 1.0) * self.anti_override_weight
            elem = hinge * penal * w
            cnt = penal.sum(dim=1)
            ps = elem.sum(dim=1) / cnt.clamp(min=1)
            hasp = cnt > 0
            anti_override = ps[hasp].mean() if bool(hasp.any()) else _zero_like(pred_pdms)

        # ---- gain loss: BOTH attempted drafts per parent, online relabeling ----
        gain_anchor = raw.sum() * 0.0
        for k in rounds:
            gain_anchor = gain_anchor + edits[k]["gain_pred"].sum() * 0.0
        gain_loss = gain_anchor
        nb = edits[rounds[0]]["gains_both"].shape[2] if rounds else 2
        Pn = P * nb
        draft_geoms, draft_masks, parent_ids = [], [], []
        for k in rounds:
            edit = edits[k]
            parents = parents_map[k]
            parent_geom = proposals.gather(
                1, parents[:, :, None, None].expand(B, P, 8, 3))
            exec_mask = edit["attempted_exec"]
            safe = torch.where(exec_mask[:, :, :, None, None],
                               edit["children_both"], parent_geom[:, :, None])
            draft_geoms.append(safe.reshape(B, Pn, 8, 3))
            draft_masks.append(exec_mask.reshape(B, Pn))
            parent_ids.append(parents)
        if draft_geoms:
            drafts = torch.cat(draft_geoms, dim=1)  # [B,n_rounds*Pn,8,3]
            _, _, draft_raw, _, _, _ = scoring_function(targets, drafts, test=False)
            draft_raw = draft_raw.detach().clone()
            draft_ok = label_validity(draft_raw)
            par_idx = torch.cat([p.repeat_interleave(nb, dim=1) for p in parent_ids], dim=1)
            par_raw = raw.gather(1, par_idx[:, :, None].expand(B, par_idx.shape[1], 7))
            par_ok = label_ok.gather(1, par_idx)
            mask = torch.cat(draft_masks, dim=1) & draft_ok & par_ok
            actual = torch.stack([
                draft_raw[..., 6] - par_raw[..., 6],
                draft_raw[..., 0] - par_raw[..., 0],
                draft_raw[..., 1] - par_raw[..., 1],
                draft_raw[..., 3] - par_raw[..., 3],
            ], dim=-1)
            gains_both = torch.cat([edits[k]["gains_both"].reshape(B, Pn, 4) for k in rounds], dim=1)
            elem = F.smooth_l1_loss(gains_both.float(), actual, reduction="none").mean(-1) * mask
            cntg = mask.sum(dim=1)
            ps = elem.sum(dim=1) / cntg.clamp(min=1)
            hasg = cntg > 0
            if bool(hasg.any()):
                gain_loss = gain_loss + ps[hasg].mean()

        # ---- edit loss ----
        # Offline stage-B targets take priority when provided; otherwise ONLINE
        # beneficial-edit mining (iteration 1): per parent, the oracle-relabelled
        # draft with the highest actual PDMS (> parent + edit_min_gain) is the
        # target; the two branches match it by minimum node L2 cost (plan §7.2
        # one-to-one matching of beneficial edits). This gives the edit head a
        # gradient toward larger beneficial edits instead of collapsing to zero.
        edit_loss = _zero_like(pred_pdms)
        for k in rounds:
            edit_loss = edit_loss + edits[k]["submitted_nodes"].sum() * 0.0
        edit_targets = pred.get("edit_targets")
        if edit_targets is not None:
            terms = []
            for k in rounds:
                tgt = edit_targets.get(f"edit{k}")
                edit = edits[k]
                if tgt is None:
                    continue
                nodes = tgt["nodes"]
                vmask = tgt["valid"]
                submitted = edit["submitted_nodes"]
                elem = F.smooth_l1_loss(submitted, nodes, reduction="none").mean(-1) * vmask
                cnte = vmask.sum(dim=1)
                ps = elem.sum(dim=1) / cnte.clamp(min=1)
                if bool((cnte > 0).any()):
                    terms.append(ps[cnte > 0].mean())
            if terms:
                edit_loss = edit_loss + torch.stack(terms).mean()
        elif draft_geoms:
            # ONLINE edit supervision: dense GT control residual (GT - parent) clamped to
            # the reachable edit domain, overridden by any oracle-verified beneficial draft.
            from navsim.agents.drivoR.trajectory_edit import extract_controls, EditThresholds
            th = EditThresholds(**{k: float(v) for k, v in
                                   (config.get("loop_evolution", {}).get("edit", {}) or {}).items()})
            v0 = pred["v0"].float()
            gt_geom = targets["trajectory"][:, None].float()
            a_gt, k_gt, _, gt_editable = extract_controls(gt_geom, v0, th)
            edit_terms = []
            NR = len(rounds)
            draft_pdms = draft_raw[..., 6].reshape(B, NR, P, nb)
            draft_ok_r = draft_ok.reshape(B, NR, P, nb)
            exec_r = torch.cat(draft_masks, dim=1).reshape(B, NR, P, nb)
            for r, k in enumerate(rounds):
                edit = edits[k]
                parents = parents_map[k]
                par_geom = proposals.gather(
                    1, parents[:, :, None, None].expand(B, P, 8, 3)).float()
                a_par, k_par, _, par_editable = extract_controls(par_geom, v0, th)
                da = (a_gt[:, 0][:, None, :] - a_par).clamp(-th.max_delta_a, th.max_delta_a)
                dk = (k_gt[:, 0][:, None, :] - k_par).clamp(-th.max_delta_kappa, th.max_delta_kappa)
                full = torch.cat([da, dk], dim=-1)  # [B,8,16]
                gt_nodes = full[..., [0, 3, 7, 8, 11, 15]]  # [B,8,6]
                # GT fallback only when the parent is within the trust region of GT
                # (avoids dragging far/multi-modal parents toward a mismatched GT edit).
                gt_dist = (par_geom - gt_geom).abs().mean(dim=(-1, -2))
                gt_close = gt_dist < th.trust_radius
                par_pdms = raw[..., 6].gather(1, parents)
                beneficial = exec_r[:, r] & draft_ok_r[:, r] & \
                    (draft_pdms[:, r] > par_pdms[:, :, None] + self.edit_min_gain)
                has_b = beneficial.any(dim=-1)
                masked_pdms = draft_pdms[:, r].masked_fill(~beneficial, -float("inf"))
                best_br = masked_pdms.argmax(dim=-1)
                nodes_both = edit["nodes_both"]  # [B,8,nb,6]
                draft_target = nodes_both.gather(
                    2, best_br[:, :, None, None].expand(B, P, 1, 6)).squeeze(2).detach()
                target = torch.where(has_b[:, :, None], draft_target, gt_nodes)
                usable = (par_editable & gt_editable[:, 0][:, None] & gt_close) | has_b
                dist = (nodes_both - target[:, :, None, :]).pow(2).sum(-1)  # [B,8,nb]
                matched = dist.argmin(dim=-1)
                # AWR / top-1 masked: supervise the matched branch AND any beneficial
                # branch toward the target; NEVER regress non-winning branches to zero
                # (the old zero-collapse killed branch diversity => n_branches scaled badly).
                branch_mask = (matched[:, :, None] == torch.arange(nb, device=proposals.device)[None, None, :]) | beneficial
                bmask = usable[:, :, None] & branch_mask
                elem = F.smooth_l1_loss(nodes_both, target[:, :, None, :].expand_as(nodes_both),
                                        reduction="none").mean(-1)
                elem = elem * bmask
                cnte = bmask.sum(dim=(1, 2))
                ps = elem.sum(dim=(1, 2)) / cnte.clamp(min=1)
                if bool((cnte > 0).any()):
                    edit_terms.append(ps[cnte > 0].mean())
            if edit_terms:
                edit_loss = edit_loss + torch.stack(edit_terms).mean()

        # ---- data flywheel / RSI: generator imitates its own oracle-best evolved output ----
        # The verified-best trajectory in the evolved pool becomes a supervision target for
        # the generator, so the next round starts from better proposals -> evolution refines
        # further -> recursive self-improvement (DriveSTA refined-distribution retraining).
        self_imi_loss = _zero_like(pred_pdms)
        if self.self_imitation_weight > 0:
            oracle_score = raw[..., 6].masked_fill(~label_ok, -float("inf"))
            has_oracle = label_ok.any(dim=1)
            oracle_idx = oracle_score.argmax(dim=1)
            oracle_geom = proposals.gather(
                1, oracle_idx[:, None, None, None].expand(B, 1, 8, 3)).squeeze(1).detach()
            gen_final = proposal_list[-1]  # [B,48,8,3]
            si = torch.linalg.norm(gen_final - oracle_geom[:, None], dim=-1, ord=1).mean(-1).amin(1)
            self_imi_loss = si[has_oracle].mean() if bool(has_oracle.any()) else _zero_like(pred_pdms)

        loss = (self.trajectory_weight * trajectory_loss
                + self.final_score_weight * h3_loss
                + self.h1_weight * h1_loss
                + self.h2_weight * h2_loss
                + self.rank_weight * rank_loss
                + self.edit_weight * edit_loss
                + self.gain_weight * gain_loss
                + self.self_imitation_weight * self_imi_loss
                + anti_override)

        # ---- distillation anchor: keep root scoring calibrated to pretrained teacher ----
        # Oracle-gated easy-root distillation: when distill_easy_thr>0, only pull the
        # student's EASY roots (oracle PDMS > thr) toward the teacher, preserving easy
        # calibration while leaving hard roots free to generalize (Loop hard-scene红利).
        distill_loss = _zero_like(pred_pdms)
        if self.distill_anchor_weight > 0 and "root_teacher_logit" in pred:
            teacher = pred["root_teacher_logit"]
            student_roots = {k: pred["pred_logit"][k][:, :n_roots] for k in teacher}
            if self.distill_easy_thr > 0:
                easy = (raw[..., 6][:, :n_roots] > self.distill_easy_thr) & label_ok[:, :n_roots]
                if bool(easy.any()):
                    distill_loss = torch.stack([
                        F.mse_loss(student_roots[k][easy], teacher[k].detach()[easy])
                        for k in teacher]).mean()
            else:
                distill_loss = torch.stack([
                    F.mse_loss(student_roots[k], teacher[k].detach()) for k in teacher]).mean()
            loss = loss + self.distill_anchor_weight * distill_loss

        # ---- Fusion router: per-scene choice of DrivoR scorer (easy) vs Loop block (hard) ----
        # Oracle label = 1 when the Loop block's best root is truly better than the DrivoR
        # scorer's best root. Both classes occur naturally (easy->DrivoR, hard->Loop), so
        # no collapse. Judges intrinsically from the scene at inference (zero-shot).
        fusion_loss = _zero_like(pred_pdms)
        fusion_acc = _zero_like(pred_pdms)
        if self.fusion_router_weight > 0 and "fusion_alpha_logit" in pred:
            di = pred["fusion_drivor_idx"]
            li = pred["fusion_loop_idx"]
            d_true = raw[..., 6].gather(1, di[:, None]).squeeze(1)
            l_true = raw[..., 6].gather(1, li[:, None]).squeeze(1)
            d_ok = label_ok.gather(1, di[:, None]).squeeze(1)
            l_ok = label_ok.gather(1, li[:, None]).squeeze(1)
            valid = d_ok & l_ok & torch.isfinite(d_true) & torch.isfinite(l_true)
            label = (l_true > d_true + 1e-6).float()
            if bool(valid.any()):
                fusion_loss = F.binary_cross_entropy_with_logits(
                    pred["fusion_alpha_logit"][valid], label[valid])
                loss = loss + self.fusion_router_weight * fusion_loss
                with torch.no_grad():
                    pa = (pred["fusion_alpha_logit"][valid] > 0).float()
                    fusion_acc = (pa == label[valid]).float().mean()

        # ---- Loop router: learn per-scene how many evolution rounds are worth running ----
        # Oracle-gain labels from the executed pool's true PDMS (raw[...,6], normalized
        # [0,1]): gain1 = best(roots+C1) - best(roots); gain2 = best(pool) - best(roots+C1).
        # route 0 if gain1<=eps (preserve/baseline), 1 if gain2<=eps, else 2. The router
        # thus learns WHICH scenes benefit from evolution and HOW DEEP — a data-flywheel
        # control signal, supervised by the same oracle that drives the gain/edit heads.
        router_loss = _zero_like(pred_pdms)
        route_acc = _zero_like(pred_pdms)
        route_frac = torch.zeros(3, device=proposals.device)
        if self.router_weight > 0 and pred.get("route_logits") is not None:
            true = raw[..., 6]

            def _best(end):
                t = true[:, :end].masked_fill(~label_ok[:, :end], -float("inf"))
                return t.amax(dim=1)

            root_best = _best(n_roots)
            c1_best = _best(n_roots + P)
            c2_best = _best(pool)
            has = label_ok.any(dim=1)
            gain1 = c1_best - root_best
            gain2 = c2_best - c1_best
            eps = self.router_margin
            label = torch.where(gain1 <= eps, torch.zeros_like(gain1),
                                torch.where(gain2 <= eps, torch.ones_like(gain1),
                                            torch.full_like(gain1, 2.0))).long()
            rl = pred["route_logits"]
            if bool(has.any()):
                router_loss = F.cross_entropy(rl[has].float(), label[has])
                loss = loss + self.router_weight * router_loss
                with torch.no_grad():
                    pr = rl[has].argmax(dim=1)
                    route_acc = (pr == label[has]).float().mean()
                    route_frac = torch.bincount(pr, minlength=3).float() / float(has.sum())

        # ---- diagnostics ----
        selected = pred["selected"]
        sel_ok = label_ok.gather(1, selected[:, None]).squeeze(1)
        sel_true = raw[..., 6].gather(1, selected[:, None]).squeeze(1)
        score = sel_true[sel_ok].mean() if bool(sel_ok.any()) else _zero_like(pred_pdms)
        oracle_masked = raw[..., 6].masked_fill(~label_ok, -float("inf"))
        oracle = oracle_masked.amax(dim=1)
        has_oracle = label_ok.any(dim=1)
        # plan §8: full Oracle only for scenes where EVERY valid geometry is labeled;
        # the labeled-subset maximum is reported separately, never as full Oracle.
        complete = (label_ok | ~pred["geometry_valid"]).all(dim=1)
        best_score = oracle[complete].mean() if bool(complete.any()) else _zero_like(pred_pdms)
        subset = has_oracle & ~complete
        subset_max = oracle[subset].mean() if bool(subset.any()) else _zero_like(pred_pdms)
        regret = (oracle - sel_true)[complete & sel_ok].mean() if bool((complete & sel_ok).any()) \
            else _zero_like(pred_pdms)
        accept = pred["accept"]
        accept_rate = accept.float().mean() if accept is not None else _zero_like(pred_pdms)
        no_op_rate = pred["no_op"][:, n_roots:].float().mean()
        fallback_rate = pred["fallback_scene"].float().mean()

        loss_dict = {
            "loss": loss,
            "trajectory_loss": trajectory_loss,
            "final_score_loss": h3_loss,
            "h1_score_loss": h1_loss,
            "h2_score_loss": h2_loss,
            "rank_loss": rank_loss,
            "anti_override": anti_override,
            "edit_loss": edit_loss,
            "gain_loss": gain_loss,
            "self_imi_loss": self_imi_loss,
            "distill_loss": distill_loss,
            "fusion_loss": fusion_loss,
            "fusion_acc": fusion_acc,
            "router_loss": router_loss,
            "route_acc": route_acc,
            "route0_frac": route_frac[0],
            "route1_frac": route_frac[1],
            "route2_frac": route_frac[2],
            "score": score,
            "best_score": best_score,
            "subset_max": subset_max,
            "oracle_complete_rate": complete.float().mean(),
            "regret": regret,
            "accept_rate": accept_rate,
            "no_op_rate": no_op_rate,
            "fallback_rate": fallback_rate,
        }
        for key, part in h3_parts.items():
            loss_dict[f"{key}_loss"] = part
        return loss_dict