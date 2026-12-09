from typing import Dict
import numpy as np
import torch
import torch.nn as nn
from .score_module.scorer import Scorer
from .transformer_decoder import TransformerDecoder, TransformerDecoderScorer
from .layers.image_encoder.dinov2_lora import ImgEncoder
from .layers.utils.mlp import MLP
from navsim.agents.drivoR.utils import pylogger
log = pylogger.get_pylogger(__name__)
import logging
# log.setLevel(logging.DEBUG)

class DrivoRModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self._config = config
        self.poses_num=config.num_poses
        self.state_size=3
        self.embed_dims = self._config.tf_d_model

        ###########################################
        # camera embedding
        self.num_cams = 0
        if len(self._config["cam_f0"]) > 0:
            self.num_cams += 1
        if len(self._config["cam_l0"]) > 0:
            self.num_cams += 1
        if len(self._config["cam_l1"]) > 0:
            self.num_cams += 1
        if len(self._config["cam_l2"]) > 0:
            self.num_cams += 1
        if len(self._config["cam_r0"]) > 0:
            self.num_cams += 1
        if len(self._config["cam_r1"]) > 0:
            self.num_cams += 1
        if len(self._config["cam_r2"]) > 0:
            self.num_cams += 1
        if len(self._config["cam_b0"]) > 0:
            self.num_cams += 1

        ############################################
        # lidar embedding
        self.num_lidar = 0
        if len(self._config["lidar_pc"]) > 0:
            self.num_lidar += 1

        # create the image backbone
        if self.num_cams > 0:
            config_image_backbone = config["image_backbone"]
            config_image_backbone["image_size"] = config["image_size"]
            config_image_backbone["num_scene_tokens"] = config["num_scene_tokens"]
            config_image_backbone["tf_d_model"] = config["tf_d_model"]
            self.image_backbone = ImgEncoder(config_image_backbone)
            self.scene_embeds = nn.Parameter(torch.randn(1, self.num_cams, self._config.num_scene_tokens, self.image_backbone.num_features)*1e-6, requires_grad=True)

            # print("self.scene_embeds ", self.scene_embeds)

        # create the lidar backbone
        if self.num_lidar > 0:
            config_lidar_backbone = config["lidar_backbone"]
            config_lidar_backbone["image_size"] = config["lidar_image_size"]
            config_lidar_backbone["num_scene_tokens"] = config["num_scene_tokens"]
            config_lidar_backbone["tf_d_model"] = config["tf_d_model"]
            self.lidar_backbone = ImgEncoder(config_lidar_backbone)
            self.lidar_scene_embeds = nn.Parameter(torch.randn(1, self.num_lidar, self._config.num_scene_tokens, self.image_backbone.num_features)*1e-6, requires_grad=True)

        # ego status encoder
        if self._config.full_history_status:
            self.hist_encoding = nn.Linear(11*4, config.tf_d_model)
        else:
            self.hist_encoding = nn.Linear(11, config.tf_d_model)

        # trajectory embdedding
        if self._config.one_token_per_traj:
            self.init_feature = nn.Embedding(config.proposal_num, config.tf_d_model)
            traj_head_output_size = self.poses_num*self.state_size
        else:
            self.init_feature = nn.Embedding(self.poses_num * config.proposal_num, config.tf_d_model)
            traj_head_output_size =self.state_size

        # trajectory decoder
        self.trajectory_decoder = TransformerDecoder(proj_drop=0.1, drop_path=0.2, config=config)

        # Loop Evolution branch (mutually exclusive with the baseline scorer path)
        self.loop_enabled = bool(config.get("loop_evolution", {}).get("enabled", False))
        self.final_scorer_official = bool(config.get("loop_evolution", {}).get("final_scorer_official", False))
        if self.loop_enabled:
            from .loop_evolution import LoopConfig, LoopEvolution
            self.loop_cfg = LoopConfig.from_omegaconf(config["loop_evolution"])
            # Iteration 17: optional full official scorer for final ranking of the
            # evolved pool (4 blocks with candidate self-attention), migrated intact.
            if self.final_scorer_official:
                self.scorer_attention = TransformerDecoderScorer(num_layers=config.scorer_ref_num, d_model=config.tf_d_model, proj_drop=0.1, drop_path=0.2, config=config)
            else:
                self.scorer_attention = None
        else:
            # scorer decoder
            self.scorer_attention = TransformerDecoderScorer(num_layers=config.scorer_ref_num, d_model=config.tf_d_model, proj_drop=0.1, drop_path=0.2, config=config)

        self.pos_embed = nn.Sequential(
                nn.Linear(self.poses_num * 3, config.tf_d_ffn),
                nn.ReLU(),
                nn.Linear(config.tf_d_ffn, config.tf_d_model),
            )


        # get the trajectory decoders
        self.poses_num=config.num_poses
        self.state_size=3
        ref_num=config.ref_num
        self.traj_head = nn.ModuleList([MLP(config.tf_d_model, config.tf_d_ffn,  traj_head_output_size) for _ in range(ref_num+1)])

        # scorer
        self.scorer = Scorer(config)

        if self.loop_enabled:
            weights = {
                "noc": float(config.noc), "dac": float(config.dac),
                "ddc": float(config.ddc), "ttc": float(config.ttc),
                "ep": float(config.ep), "comfort": float(config.comfort),
            }
            self.loop_evolution = LoopEvolution(config, self.loop_cfg, self.pos_embed,
                                                self.scorer, weights)
            # Fusion router: per-scene choice between the calibrated DrivoR scorer (easy,
            # preserves baseline) and the weight-shared Loop block scorer (hard generalization).
            # Reads the scene's root representation; judges intrinsically (zero-shot).
            if bool(config.get("loop_evolution", {}).get("fusion_router_enabled", False)):
                # Pure competence input (no ego/scene identity) + dropout => the router
                # must judge from intrinsic scorer competence, not memorize scenes
                # (zero-shot generalization; NAVSIM has no good/bad scene labels).
                self.fusion_router = nn.Sequential(
                    nn.Linear(5, 32), nn.GELU(), nn.Dropout(0.3), nn.Linear(32, 1))
                nn.init.zeros_(self.fusion_router[-1].weight)
                nn.init.constant_(self.fusion_router[-1].bias, -3.0)

        self.b2d=config.b2d


    def forward(self, features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        
        # ego status and initial traj tokens
        if self._config.full_history_status:
            ego_status: torch.Tensor = features["ego_status"].flatten(-2)
        else:
            ego_status: torch.Tensor = features["ego_status"][:, -1]
        
        ego_token = self.hist_encoding(ego_status)[:, None]
        log.debug(f"Ego features - {ego_token.shape}")
        traj_tokens = ego_token + self.init_feature.weight[None]
        log.debug(f"Traj tokens initial - {traj_tokens.shape}")


        batch_size = ego_status.shape[0]



        scene_features = []
        # image features
        if self.num_cams > 0:
            
            if "image" in features :
                img = features["image"]
            elif "camera_feature" in features:
                img = features["camera_feature"]
            else:
                raise ValueError

            scene_tokens = self.scene_embeds.repeat(batch_size, 1, 1, 1)
            image_scene_tokens = self.image_backbone(img, scene_tokens)

            log.debug(f"Backbone image - {image_scene_tokens.shape}")
            scene_features.append(image_scene_tokens)

        # lidar features
        if self.num_lidar > 0:
            img = features["lidar_feature"]
            scene_tokens = self.lidar_scene_embeds.repeat(batch_size, 1, 1, 1)
            lidar_scene_tokens = self.lidar_backbone(img, scene_tokens)
            log.debug(f"Backbone lidar - {lidar_scene_tokens.shape}")
            scene_features.append(lidar_scene_tokens)

        scene_features = torch.cat(scene_features, dim=1)
        log.debug(f"Scene features - {scene_features.shape}")

        # initial trajectories
        proposals = self.traj_head[0](traj_tokens).reshape(traj_tokens.shape[0], -1, self.poses_num, self.state_size)
        proposal_list = [proposals]
        log.debug(f"Proposals initial - {proposals.shape}")

        # decode the trajectories at each step of the decoder
        token_list = self.trajectory_decoder(traj_tokens, scene_features)
        log.debug(f"Trajectory decoder - {len(token_list)}")
        for i in range(self._config.ref_num):
            tokens = token_list[i]
            proposals = self.traj_head[i+1](tokens).reshape(tokens.shape[0], -1, self.poses_num, self.state_size)
            proposal_list.append(proposals)
        
        traj_tokens = token_list[-1]
        proposals=proposal_list[-1]
        

        output={}
        output["proposal_list"] = proposal_list

        if self.loop_enabled:
            v0 = features["ego_status"][:, -1, 3]
            loop_out = self.loop_evolution(proposals, scene_features, ego_token, v0)
            output["v0"] = v0
            output["proposals"] = loop_out["proposals"]
            output["pred_logit"] = loop_out["pred_logit"]
            output["pdm_score"] = loop_out["pdm_score"]
            output["pred_pdms"] = loop_out["pred_pdms"]
            output["trajectory"] = loop_out["trajectory"]
            for key in ("selected", "generation", "parent_id", "geometry_valid",
                        "no_op", "branch", "p1", "p2", "accept",
                        "fallback_scene", "emergency", "edit1", "edit2", "readouts",
                        "route_logits", "route", "parents", "edits"):
                output[key] = loop_out[key]
            if hasattr(self, "teacher_scorer_attention") and not self.final_scorer_official:
                Bb0 = output["proposals"].shape[0]
                nr0 = self.loop_cfg.n_roots
                with torch.no_grad():
                    emb_r0 = self.pos_embed(output["proposals"][:, :nr0].reshape(Bb0, nr0, -1).detach())
                    t_out0 = self.teacher_scorer_attention(emb_r0, scene_features) + ego_token
                    output["root_teacher_logit"] = self.teacher_scorer.score_components(t_out0)
                # Safety-gated fusion: easy/safe scenes (teacher best root has no safety
                # risk) keep the EXACT teacher root (= baseline, zero drift); hard/risky
                # scenes keep the loop block's choice (weight-shared hard generalization).
                # Zero-shot: the gate is the pretrained model's own safety survival, no
                # difficulty labels / no per-dataset calibration.
                fusion_thr = float(self._config.get("loop_evolution", {}).get("fusion_safe_thr", 0.0))
                if fusion_thr > 0:
                    from .loop_evolution import official_pdm
                    w0 = {"noc": float(self._config.noc), "dac": float(self._config.dac),
                          "ddc": float(self._config.ddc), "ttc": float(self._config.ttc),
                          "ep": float(self._config.ep), "comfort": float(self._config.comfort)}
                    rt = output["root_teacher_logit"]
                    t_pdm0 = official_pdm(rt, w0)
                    t_valid0 = output["geometry_valid"][:, :nr0] & torch.isfinite(t_pdm0)
                    t_masked0 = t_pdm0.masked_fill(~t_valid0, -float("inf"))
                    best_root_t = t_masked0.argmax(dim=1)
                    safe_keys = ("no_at_fault_collisions", "drivable_area_compliance",
                                 "time_to_collision_within_bound")
                    s_safe0 = torch.stack([rt[k].sigmoid() for k in safe_keys], dim=-1).min(dim=-1).values
                    s_best0 = s_safe0.gather(1, best_root_t[:, None]).squeeze(1)
                    easy0 = (s_best0 > fusion_thr) & t_valid0.any(dim=1)
                    bank0 = output["proposals"]
                    traj_t = bank0.gather(1, best_root_t[:, None, None, None].expand(Bb0, 1, 8, 3)).squeeze(1)
                    output["selected"] = torch.where(easy0, best_root_t, output["selected"])
                    output["trajectory"] = torch.where(easy0[:, None, None], traj_t, output["trajectory"])
            if self.final_scorer_official:
                from .loop_evolution import score_readout, official_pdm
                Bb = output["proposals"].shape[0]
                bank_geom = output["proposals"]
                pool_n = bank_geom.shape[1]
                nr = self.loop_cfg.n_roots
                weights = {"noc": float(self._config.noc), "dac": float(self._config.dac),
                           "ddc": float(self._config.ddc), "ttc": float(self._config.ttc),
                           "ep": float(self._config.ep), "comfort": float(self._config.comfort)}
                # Student readout over the pool: always produced for the training loss.
                emb = self.pos_embed(bank_geom.reshape(Bb, pool_n, -1).detach())
                tr_out = self.scorer_attention(emb, scene_features) + ego_token
                comp = self.scorer.score_components(tr_out)
                pdm, pred_pdms, _ = score_readout(comp, weights)
                output["pred_logit"] = comp
                output["pdm_score"] = pdm
                output["pred_pdms"] = pred_pdms
                valid = output["geometry_valid"] & torch.isfinite(pdm)
                masked = pdm.masked_fill(~valid, -float("inf"))
                emergency = ~valid.any(dim=1)
                arbiter = str(self._config.get("loop_evolution", {}).get("final_arbiter", "student"))
                preserve_thr = float(self._config.get("loop_evolution", {}).get("preserve_score_threshold", 0.0))
                # Frozen pretrained scorer = generalization anchor (identical to baseline).
                # Roots are scored in the EXACT official shape (batch nr) so the baseline
                # selection is bit-identical (no fp drift from batching the larger pool).
                t_comp_r = t_comp_c = None
                t_out_r = t_out_c = None
                if hasattr(self, "teacher_scorer_attention"):
                    with torch.no_grad():
                        emb_r = self.pos_embed(bank_geom[:, :nr].reshape(Bb, nr, -1).detach())
                        if arbiter == "lcb" and pool_n > nr:
                            # Joint scoring with asymmetric mask: roots attend only roots
                            # (baseline context preserved), children attend roots + selves
                            # (fixes the OOD inflation from scoring children in isolation).
                            emb_c = self.pos_embed(bank_geom[:, nr:].reshape(Bb, pool_n - nr, -1).detach())
                            emb_joint = torch.cat([emb_r, emb_c], dim=1)
                            amask = torch.zeros(pool_n, pool_n, dtype=torch.bool, device=emb_joint.device)
                            amask[:nr, nr:] = True
                            t_out_joint = self.teacher_scorer_attention(emb_joint, scene_features, attn_mask=amask) + ego_token
                            t_out_r = t_out_joint[:, :nr]
                            t_out_c = t_out_joint[:, nr:]
                            t_comp_r = self.teacher_scorer.score_components(t_out_r)
                            t_comp_c = self.teacher_scorer.score_components(t_out_c)
                        else:
                            t_out_r = self.teacher_scorer_attention(emb_r, scene_features) + ego_token
                            t_comp_r = self.teacher_scorer.score_components(t_out_r)
                            if arbiter == "teacher" and pool_n > nr:
                                emb_c = self.pos_embed(bank_geom[:, nr:].reshape(Bb, pool_n - nr, -1).detach())
                                t_out_c = self.teacher_scorer_attention(emb_c, scene_features) + ego_token
                                t_comp_c = self.teacher_scorer.score_components(t_out_c)
                    output["root_teacher_logit"] = t_comp_r
                    _tp, _tpr, _ = score_readout(t_comp_r, weights)
                    _tv = output["geometry_valid"][:, :nr] & torch.isfinite(_tp)
                    output["teacher_root_pred"] = _tpr.masked_fill(~_tv, -float("inf")).amax(dim=1)
                if arbiter == "teacher" and t_comp_r is not None:
                    # Zero-shot verify-before-replace: default to the EXACT baseline root
                    # choice (frozen scorer, official-shaped => bit-identical). A refined
                    # child overrides only when the frozen pretrained scorer judges it
                    # better than the best root by a universal margin (accept_margin) —
                    # decided by the running intermediate readout, no learned difficulty
                    # classifier, no per-dataset calibration. Easy scenes keep baseline
                    # exactly; hard scenes gain from verified refinements.
                    r_pdm = official_pdm(t_comp_r, weights)
                    r_valid = output["geometry_valid"][:, :nr] & torch.isfinite(r_pdm)
                    r_masked = r_pdm.masked_fill(~r_valid, -float("inf"))
                    best_root_idx = r_masked.argmax(dim=1)
                    best_root_pdm = r_masked.gather(1, best_root_idx[:, None]).squeeze(1)
                    selected = best_root_idx
                    emergency = ~r_valid.any(dim=1)
                    if t_comp_c is not None:
                        c_pdm = official_pdm(t_comp_c, weights)
                        c_valid = output["geometry_valid"][:, nr:] & torch.isfinite(c_pdm)
                        c_masked = c_pdm.masked_fill(~c_valid, -float("inf"))
                        best_child_local = c_masked.argmax(dim=1)
                        best_child_pdm = c_masked.gather(1, best_child_local[:, None]).squeeze(1)
                        margin = float(self.loop_cfg.accept_margin)
                        override = best_child_pdm > best_root_pdm + margin
                        selected = torch.where(override, best_child_local + nr, best_root_idx)
                        emergency = emergency & ~c_valid.any(dim=1)
                    output["teacher_pdm_score"] = r_pdm
                    output["teacher_pred_pdms"] = r_pdm.exp()
                elif arbiter == "lcb" and t_comp_r is not None:
                    # LCB arbitration (decouples OOD-inflation detection from real
                    # improvement). All quantities are dimensionless / normalized within
                    # the scene => zero-shot, no per-dataset threshold. A child overrides
                    # the baseline root only if its pessimistic score beats the best root
                    # AND its safety survival is no worse. Easy: OOD-inflated children have
                    # high manifold distance / teacher-student disagreement => penalized.
                    # Hard: genuine near-manifold fixes both scorers agree => admitted.
                    r_pdm = official_pdm(t_comp_r, weights)
                    r_valid = output["geometry_valid"][:, :nr] & torch.isfinite(r_pdm)
                    r_masked = r_pdm.masked_fill(~r_valid, -float("inf"))
                    best_root_idx = r_masked.argmax(dim=1)
                    best_root_pdm = r_masked.gather(1, best_root_idx[:, None]).squeeze(1)
                    selected = best_root_idx
                    emergency = ~r_valid.any(dim=1)
                    if t_comp_c is not None:
                        c_pdm = official_pdm(t_comp_c, weights)
                        c_valid = output["geometry_valid"][:, nr:] & torch.isfinite(c_pdm)
                        z_mean = t_out_r.mean(dim=1, keepdim=True)
                        disp = (t_out_r - z_mean).pow(2).sum(-1).mean(dim=1).sqrt().clamp(min=1e-6)
                        d2 = (t_out_c[:, :, None, :] - t_out_r[:, None, :, :]).pow(2).sum(-1)
                        d_ood = d2.min(dim=2).values.sqrt() / disp[:, None]
                        s_comp_c = {k: comp[k][:, nr:] for k in comp}
                        s_pdm_c = official_pdm(s_comp_c, weights)
                        u_epi = (c_pdm - s_pdm_c).abs()
                        safe_keys = ("no_at_fault_collisions", "drivable_area_compliance",
                                     "time_to_collision_within_bound")
                        for k in safe_keys:
                            u_epi = u_epi + (t_comp_c[k].sigmoid() - s_comp_c[k].sigmoid()).abs()
                        lam1 = float(self._config.get("loop_evolution", {}).get("lcb_lambda_ood", 1.0))
                        lam2 = float(self._config.get("loop_evolution", {}).get("lcb_lambda_epi", 1.0))
                        score_lcb = c_pdm - lam1 * torch.relu(d_ood - 1.0) - lam2 * u_epi
                        score_lcb = score_lcb.masked_fill(~c_valid, -float("inf"))
                        best_child_local = score_lcb.argmax(dim=1)
                        best_child_lcb = score_lcb.gather(1, best_child_local[:, None]).squeeze(1)

                        def _s_safe(cmp):
                            return torch.stack([cmp[k].sigmoid() for k in safe_keys], dim=-1).min(dim=-1).values
                        s_root = _s_safe(t_comp_r).gather(1, best_root_idx[:, None]).squeeze(1)
                        s_child = _s_safe(t_comp_c).gather(1, best_child_local[:, None]).squeeze(1)
                        delta_tiny = float(self.loop_cfg.accept_margin)
                        override = ((best_child_lcb > best_root_pdm + delta_tiny)
                                    & (s_child >= s_root)
                                    & c_valid.gather(1, best_child_local[:, None]).squeeze(1))
                        selected = torch.where(override, best_child_local + nr, best_root_idx)
                        emergency = emergency & ~c_valid.any(dim=1)
                    output["teacher_pdm_score"] = r_pdm
                    output["teacher_pred_pdms"] = r_pdm.exp()
                else:
                    gen = output["generation"]  # [B,pool] in {0,1,2}
                    route = output.get("route")
                    if route is not None:
                        gmax = route
                    else:
                        gmax = torch.full((Bb,), 2, device=pdm.device, dtype=torch.long)
                    best_root_idx = masked[:, :nr].argmax(dim=1)
                    if "root_teacher_logit" in output:
                        t_pdm, t_pred, _ = score_readout(output["root_teacher_logit"], weights)
                        t_valid = output["geometry_valid"][:, :nr] & torch.isfinite(t_pdm)
                        t_masked = t_pdm.masked_fill(~t_valid, -float("inf"))
                        best_root_idx = t_masked.argmax(dim=1)
                        if preserve_thr > 0:
                            root_pred = t_pred.gather(1, best_root_idx[:, None]).squeeze(1)
                            preserve = (root_pred > preserve_thr) & t_valid.any(dim=1)
                            gmax = torch.where(preserve, torch.zeros_like(gmax), gmax)
                    elif preserve_thr > 0:
                        root_pred = pred_pdms.gather(1, best_root_idx[:, None]).squeeze(1)
                        preserve = (root_pred > preserve_thr) & valid[:, :nr].any(dim=1)
                        gmax = torch.where(preserve, torch.zeros_like(gmax), gmax)
                    eligible = gen <= gmax[:, None]
                    stud_masked = pdm.masked_fill(~(valid & eligible), -float("inf"))
                    pool_idx = stud_masked.argmax(dim=1)
                    selected = torch.where(gmax == 0, best_root_idx, pool_idx)
                    output["gmax"] = gmax
                selected = torch.where(emergency, torch.zeros_like(selected), selected)
                traj = bank_geom.gather(1, selected[:, None, None, None].expand(Bb, 1, 8, 3)).squeeze(1)
                traj = torch.where(emergency[:, None, None], torch.zeros_like(traj), traj)
                output["selected"] = selected
                output["trajectory"] = traj
                if hasattr(self, "fusion_router"):
                    nr_f = self.loop_cfg.n_roots
                    d_pdm = official_pdm({k: comp[k][:, :nr_f] for k in comp}, weights)
                    d_valid = output["geometry_valid"][:, :nr_f] & torch.isfinite(d_pdm)
                    drivor_best = d_pdm.masked_fill(~d_valid, -float("inf")).argmax(dim=1)
                    l_pdm = output["readouts"]["h3"][1][:, :nr_f]
                    l_valid = output["geometry_valid"][:, :nr_f] & torch.isfinite(l_pdm)
                    loop_best = l_pdm.masked_fill(~l_valid, -float("inf")).argmax(dim=1)
                    # Router input = intrinsic scorer-competence signal (no difficulty labels):
                    # DrivoR root quality (max/mean pred PDMS), its best-root safety survival,
                    # Loop block quality, and their disagreement. Easy => DrivoR high & safe.
                    d_pred = torch.exp(d_pdm.masked_fill(~d_valid, -float("inf"))) / 12.0
                    l_pred = torch.exp(l_pdm.masked_fill(~l_valid, -float("inf"))) / 12.0
                    d_max = d_pred.max(dim=1).values
                    l_max = l_pred.max(dim=1).values
                    d_mean = d_pred.sum(dim=1) / d_valid.sum(dim=1).clamp(min=1)
                    safe_keys_f = ("no_at_fault_collisions", "drivable_area_compliance",
                                   "time_to_collision_within_bound")
                    d_safe_all = torch.stack([comp[k][:, :nr_f].sigmoid() for k in safe_keys_f],
                                             dim=-1).min(dim=-1).values
                    d_safe = d_safe_all.gather(1, drivor_best[:, None]).squeeze(1)
                    disagree = (d_max - l_max).abs()
                    feat = torch.stack([d_max, d_mean, l_max, d_safe, disagree], dim=-1)
                    alpha_logit = self.fusion_router(feat).squeeze(-1)
                    alpha = torch.sigmoid(alpha_logit)
                    fusion_selected = torch.where(alpha > 0.5, loop_best, drivor_best)
                    fusion_traj = bank_geom.gather(
                        1, fusion_selected[:, None, None, None].expand(Bb, 1, 8, 3)).squeeze(1)
                    output["selected"] = fusion_selected
                    output["trajectory"] = fusion_traj
                    output["fusion_alpha"] = alpha
                    output["fusion_alpha_logit"] = alpha_logit
                    output["fusion_drivor_idx"] = drivor_best
                    output["fusion_loop_idx"] = loop_best
            output["pred_logit2"] = None
            output["pred_agents_states"] = None
            output["pred_area_logit"] = None
            output["bev_semantic_map"] = None
            output["agent_states"] = None
            output["agent_labels"] = None
            return output

        output["proposals"] = proposals

        # scoring
        B,N,_,_=proposals.shape

        embedded_traj = self.pos_embed(proposals.reshape(B, N, -1).detach())  # (B, N, d_model)
        tr_out = self.scorer_attention(embedded_traj, scene_features)  # (B, N, d_model)
        tr_out = tr_out+ego_token
        pred_logit,pred_logit2, pred_agents_states, pred_area_logit ,bev_semantic_map,agent_states,agent_labels= self.scorer(proposals, tr_out)

        output["pred_logit"]=pred_logit
        output["pred_logit2"]=pred_logit2
        output["pred_agents_states"]=pred_agents_states
        output["pred_area_logit"]=pred_area_logit
        output["bev_semantic_map"]=bev_semantic_map
        output["agent_states"]=agent_states
        output["agent_labels"]=agent_labels

        pdm_score = (
        self._config.noc * pred_logit['no_at_fault_collisions'].sigmoid().log() +
        self._config.dac * pred_logit['drivable_area_compliance'].sigmoid().log() +
        self._config.ddc * pred_logit['driving_direction_compliance'].sigmoid().log() +    
        (self._config.ttc * pred_logit['time_to_collision_within_bound'].sigmoid() +
        self._config.ep * pred_logit['ego_progress'].sigmoid()  
        + self._config.comfort * pred_logit['comfort'].sigmoid()).log()
        )

        token = torch.argmax(pdm_score, dim=1)
        trajectory = proposals[torch.arange(batch_size), token]

        output["trajectory"] = trajectory
        output["pdm_score"] = pdm_score

        return output



