"""Joint Action/Register denoising, optional register-conditioned DrivoR scoring."""

import torch
from torch import nn

from navsim.agents.drivoR.multi_gt import multi_gt_enabled, valid_multi_gt, balanced_gt_inputs, multi_gt_velocity_loss, matched_proposal_count
from navsim.agents.drivoR_action_dit.flow import normalize_trajectory, denormalize_trajectory
from navsim.agents.drivoR_action_dit.model import DrivoRActionDiTModel
from navsim.agents.drivoR_action_dit.x_l1 import physical_x_l1_loss

from .dit import ActionRegisterDiT
from .losses import assigned_register_loss, matched_register_loss
from .diverse_losses import physical_gt_matches
from .teacher import build_future_teacher
from .future_time_grid import FULL_FUTURE_INDICES, future_frame_indices, select_future_inputs


class DrivoRActionRegisterModel(DrivoRActionDiTModel):
    def __init__(self, config):
        super().__init__(config)
        image_family = config.image_backbone.get('family', 'dinov2')
        if image_family not in ('dinov2', 'dinov3', 'sam1', 'sam3', 'vjepa2', 'vjepa2_1', 'wan_vae', 'native_video_vae'):
            raise ValueError('Unsupported current encoder for future-register experiments')
        options = config.future_register
        self.future_stage = str(options.stage)
        if self.future_stage not in ('joint','future_only'):
            raise ValueError('future_register.stage must be joint or future_only')
        self.future_frame_indices = future_frame_indices(options)
        self.register_frames = len(self.future_frame_indices)
        self.register_loss_type = str(options.loss_type)
        self.use_register_scorer = bool(options.scorer.enabled)
        self.register_fusion = str(options.scorer.fusion)
        if config.multi_gt.get('input_gt_assignment','original') != 'original':
            raise ValueError('These register variants keep original-human Action and future-register noise anchors')
        self._validate_auxiliary_config(config)
        if image_family in ('wan_vae', 'native_video_vae'):
            if (options.get('target_kind') != image_family or options.get('teacher_mode') != 'frozen'
                    or options.get('freeze_current_vit', False)):
                raise ValueError('Dual VAE requires a permanently frozen VAE future teacher')
            if dict(config.image_backbone.vae) != dict(options.vae):
                raise ValueError('Dual VAE must load the same official checkpoint on both ends')
            teacher_source = None  # VAE targets load their own frozen pretrained encoder.
        else:
            teacher_source = self.image_backbone.native_vit
        if options.get('freeze_current_vit', False):
            self.image_backbone.native_vit.requires_grad_(False)
        self.ema_teacher = build_future_teacher(teacher_source, options,
                                               source_family=image_family)
        self.registers_per_frame = self.ema_teacher.register_count
        self.register_dim = self.ema_teacher.dim
        self.register_count = self.register_frames*self.registers_per_frame
        generator_kind = options.get('generator_kind', 'joint')
        if generator_kind == 'mot':
            if self.future_frame_indices != FULL_FUTURE_INDICES:
                raise ValueError('Future-time subset experiments currently require the joint Action-DiT')
            from .mot import ActionRegisterMoT
            self.action_dit = ActionRegisterMoT(self.action_dit, options.mot.video_dit,
                self.register_dim, context_dim=config.tf_d_model, action_tokens=self.poses_num,
                future_frames=self.register_frames, registers_per_frame=self.registers_per_frame)
        elif generator_kind == 'native_video':
            if (image_family != 'native_video_vae' or self.future_stage != 'joint'
                    or self.future_frame_indices != FULL_FUTURE_INDICES
                    or options.get('token_order') != 'action_first'
                    or options.get('attention_mode') != 'register_reads_action'
                    or self.action_dit.register_dim != self.register_dim
                    or self.action_dit.register_count != self.register_count):
                raise ValueError('Native video A28 must preserve eight frames, four cells and directed Action/Future attention')
        elif generator_kind == 'joint':
            self.action_dit = ActionRegisterDiT(self.action_dit,self.register_dim,self.poses_num,
                self.register_frames,self.registers_per_frame,
                token_order=options.get('token_order', 'action_first'),
                attention_mode=options.get('attention_mode', 'register_reads_action'),
                rope_mode=options.get('rope_mode', 'continuous'),
                action_pe=options.get('action_pe', 'none'),
                future_frame_indices=(None if self.future_frame_indices == FULL_FUTURE_INDICES
                                      else self.future_frame_indices))
        else:
            raise ValueError(f'Unknown future-register generator_kind: {generator_kind}')
        if self.use_register_scorer:
            width = self.register_count*self.register_dim
            if self.register_fusion == 'flatten':
                self.pos_embed = nn.Sequential(nn.Linear(self.poses_num*3+width,config.tf_d_ffn),
                                               nn.ReLU(),nn.Linear(config.tf_d_ffn,config.tf_d_model))
            elif self.register_fusion == 'project':
                self.register_score_projection = nn.Sequential(nn.Linear(width,config.tf_d_model),nn.ReLU())
                self.score_fusion = nn.Sequential(nn.Linear(2*config.tf_d_model,config.tf_d_ffn),nn.ReLU(),
                                                  nn.Linear(config.tf_d_ffn,config.tf_d_model))
            else:
                raise ValueError('Register scorer fusion must be flatten or project')
        if self.future_stage == 'future_only':
            # GT actions are context; their final output head and the entire
            # scoring branch have no role in Stage1's future denoising loss.
            self.action_dit.head.requires_grad_(False)
            for name in ('pos_embed','scorer_attention','scorer','register_score_projection','score_fusion'):
                module = getattr(self,name,None)
                if module is not None:
                    module.requires_grad_(False)
        alignment = options.get('alignment')
        if alignment is not None:
            if (self.future_stage != 'joint' or generator_kind != 'joint'
                    or not hasattr(self, 'register_supervision_scope')
                    or options.get('human_loss_type') != 'l1'
                    or self.input_gt_assignment != 'original'):
                raise ValueError('Query alignment requires joint A28 human+D8 L1 with original anchors')
            action_mode, register_mode = alignment.action, alignment.register
            if register_mode == 'query' and self.register_loss_type != 'x_l1':
                raise ValueError('Query Register alignment requires unweighted clean-feature x_l1 loss')
            # Initialize queries last, retaining all shared A28/scorer weights.
            self.action_dit.configure_alignment(action_mode, register_mode, self.proposal_num)

    def _validate_auxiliary_config(self, config):
        experts = config.get('pseudo_expert', {})
        if experts.get('enabled', False) and experts.get('loss_type') != 'velocity':
            raise ValueError('Register pseudo-experts use pseudo_expert.loss_type=velocity')

    def score_proposals(self, proposals, scene, ego, predicted_registers=None):
        if not self.use_register_scorer:
            return super().score_proposals(proposals,scene,ego)
        if predicted_registers is None:
            raise ValueError('Register-conditioned scorer needs predicted future registers')
        action = proposals.detach().float().flatten(-2)
        registers = predicted_registers.detach().float().flatten(2)
        if self.register_fusion == 'flatten':
            embedding = self.pos_embed(torch.cat((action,registers),dim=-1))
        else:
            embedding = self.score_fusion(torch.cat((self.pos_embed(action),
                                                      self.register_score_projection(registers)),dim=-1))
        return self._score_embedded_proposals(proposals,embedding,scene,ego)

    def forward_train(self, features, targets):
        targets = select_future_inputs(targets, self.future_frame_indices)
        scene,ego = self.encode_scene(features)
        human = normalize_trajectory(targets['trajectory'].detach().float())
        human_valid = targets['human_future_register_valid'].bool()
        if multi_gt_enabled(self._config):
            gt,valid = valid_multi_gt(targets)
            normalized_gt = normalize_trajectory(gt)
            future_valid = targets['future_register_valid'].bool() & valid[...,None]
            pixels = torch.cat((targets['human_future_register_images'][:,None],targets['future_register_images']),dim=1)
            image_valid = torch.cat((human_valid[:,None],future_valid),dim=1)
            teacher_all = self.ema_teacher(pixels,image_valid)
            human_registers,teacher = teacher_all[:,0],teacher_all[:,1:]
        else:
            # A single logged-human trajectory supplies both the action target
            # and paired future targets. Encode its 8 frames once, reusing the
            # clean registers as the noise anchor and the regression target.
            normalized_gt = human[:,None]
            valid = torch.ones((len(scene),1),dtype=torch.bool,device=scene.device)
            future_valid = human_valid[:,None]
            teacher = self.ema_teacher(targets['human_future_register_images'][:,None],future_valid)
            human_registers = teacher[:,0]
        # All candidate register inputs use the ORIGINAL logged-human future frames.
        # Cosmos GT identity affects only output supervision, not the anchors.
        anchor_registers = human_registers.flatten(1,2)[:,None].expand(-1,self.proposal_num,-1,-1)
        times = self.schedule.sample_timesteps(len(scene),self.proposal_num,scene.device)
        future_only = self.future_stage == 'future_only'
        if future_only:
            paired_actions,assignment = balanced_gt_inputs(normalized_gt,valid,self.proposal_num,human)
            action_input = paired_actions
        else:
            anchors = human[:,None].expand(-1,self.proposal_num,-1,-1)
            action_noise = torch.randn_like(anchors)
            action_input = self.schedule.add_noise(anchors,action_noise,times)
        register_noise = torch.randn_like(anchor_registers)
        noisy_registers = self.schedule.add_noise(anchor_registers, register_noise, times)
        predicted_action,predicted_registers = self.action_dit(
            action_input,noisy_registers,times,scene,ego,clean_action=future_only)
        predicted_registers = predicted_registers.reshape(len(scene),self.proposal_num,
                                                          self.register_frames,self.registers_per_frame,self.register_dim)
        if future_only:
            register_loss = assigned_register_loss(predicted_registers,teacher,future_valid,assignment,
                                                     times,self.schedule,self.register_loss_type)
            # These are input GTs for logging, not generated or scored plans.
            output = {'proposals':denormalize_trajectory(paired_actions).detach(),
                      '_flow_loss':register_loss.detach()*0.}
        else:
            proposals = denormalize_trajectory(predicted_action.detach().float())
            if (not multi_gt_enabled(self._config)
                    and self._config.future_register.get('human_loss_type', 'velocity') == 'l1'):
                # Opt-in single-human counterpart of the H+D8 physical L1 path.
                # Future supervision must use this same physical-L1 winner.
                action_loss = physical_x_l1_loss(predicted_action, targets['trajectory'], self.flow_reduction)
                matched = physical_gt_matches(proposals, targets['trajectory'][:, None], valid)
            else:
                action_loss,matched = multi_gt_velocity_loss(predicted_action,normalized_gt,valid,times,
                                                               self.schedule,matching='nearest')
            register_loss = matched_register_loss(predicted_registers,teacher,future_valid,matched,
                                                    times,self.schedule,self.register_loss_type)
            output = self.score_proposals(proposals,scene,ego,predicted_registers)
            output['_flow_loss'] = action_loss
            output['_register_matched_indices'] = matched
        output['_register_loss'] = register_loss
        output['predicted_registers'] = predicted_registers
        diagnostics = {'flow_time_mean':times.detach().float().mean(),
                       'multi_gt_count':valid.sum(-1).float().mean(),
                       'future_register_gt_count':future_valid.any(-1).sum(-1).float().mean(),
                       'future_register_frame_fraction':future_valid.float().mean(),
                       'ema_updates':self.ema_teacher.updates.detach().float().clone()}
        if not future_only:
            diagnostics['flow_multi_gt_loss'] = action_loss.detach()
            diagnostics['multi_gt_matched_proposals'] = matched_proposal_count(matched,matched>=0,self.proposal_num)
            # CLOVER experts have trajectory targets but no paired future
            # videos. Reuse this same X prediction/time for their action loss;
            # keep future matching restricted to the original video-backed GTs.
            self._add_pseudo_expert_velocity_loss(targets,predicted_action,times,diagnostics)
            if '_pseudo_expert_velocity_loss' in diagnostics:
                output['_pseudo_expert_velocity_loss'] = diagnostics.pop('_pseudo_expert_velocity_loss')
        if 'multi_gt_fallback' in targets:
            diagnostics['multi_gt_fallback_fraction'] = targets['multi_gt_fallback'].float().mean()
        output['_flow_diagnostics'] = diagnostics
        return output

    def sample_joint(self, scene, ego, action_noise=None, register_noise=None):
        b = len(scene)
        if self._config.action_dit.get('backend', 'wan') in ('ltx', 'cogvideox'):
            action = (torch.randn(b, self.proposal_num, self.poses_num, 3, device=scene.device)
                      if action_noise is None else action_noise.float())
            registers = (torch.randn(b, self.proposal_num, self.register_count, self.register_dim, device=scene.device)
                         if register_noise is None else register_noise.float())
            steps = self.schedule.inference_timesteps(self.num_inference_steps, scene.device)
            for index, time in enumerate(steps):
                times = time.expand(b, self.proposal_num)
                action_x, register_x = self.action_dit(action, registers, times, scene, ego)
                if index == len(steps)-1:
                    return action_x.float(), register_x.float()
                following = steps[index+1].expand_as(times)
                action = self.schedule.step(action_x, action, times, following)
                registers = self.schedule.step(register_x, registers, times, following)
            raise ValueError('Native inference schedule must contain at least one step')
        action_query = getattr(self.action_dit, 'action_mode', 'flow') == 'query'
        register_query = getattr(self.action_dit, 'register_mode', 'flow') == 'query'
        if (action_query and action_noise is not None) or (register_query and register_noise is not None):
            raise ValueError('Query alignment branches do not accept inference noise')
        action = (None if action_query else
                  torch.randn(b,self.proposal_num,self.poses_num,3,device=scene.device)
                  if action_noise is None else action_noise.float())
        registers = (None if register_query else
                     torch.randn(b,self.proposal_num,self.register_count,self.register_dim,device=scene.device)
                     if register_noise is None else register_noise.float())
        prepare = getattr(self.action_dit, 'prepare_inference_context', None)
        context = (prepare(scene, ego) if not torch.is_grad_enabled()
                   and getattr(self, 'inference_kv_cache', True) and prepare else None)
        extra = {'inference_context': context} if context is not None else {}
        if action_query and register_query:
            timestep = scene.new_zeros(b,self.proposal_num)
            action_x,register_x = self.action_dit(None,None,timestep,scene,ego,**extra)
            return action_x.float(),register_x.float()
        times,deltas = self.schedule.inference_schedule(self.num_inference_steps,scene.device)
        for index,(time,delta) in enumerate(zip(times,deltas)):
            timestep = time.expand(b,self.proposal_num)
            action_x,register_x = self.action_dit(action,registers,timestep,scene,ego,**extra)
            action_x,register_x = action_x.float(),register_x.float()
            if index == self.num_inference_steps-1:
                return action_x,register_x
            sigma = self.schedule.sigma(timestep)[...,None,None]
            # Inference uses the actual sigma; the loss floor is training-only.
            if not action_query:
                action = action+(action-action_x)/sigma*delta
            if not register_query:
                registers = registers+(registers-register_x)/sigma*delta
        return action,registers

    def forward(self, features, targets=None):
        if targets is not None:
            return self.forward_train(features,targets)
        if self.future_stage == 'future_only':
            raise ValueError('Stage1 requires GT action context; use Stage2 for planning inference')
        scene,ego = self.encode_scene(features)
        with torch.no_grad(),torch.autocast(device_type=scene.device.type,
                enabled=torch.is_autocast_enabled(scene.device.type),dtype=torch.get_autocast_dtype(scene.device.type),
                cache_enabled=False):
            action,registers = self.sample_joint(scene.detach(),ego.detach())
        registers = registers.reshape(len(scene),self.proposal_num,self.register_frames,self.registers_per_frame,self.register_dim)
        output = self.score_proposals(denormalize_trajectory(action),scene,ego,registers)
        output['predicted_registers'] = registers
        return output
