"""Pretrained Action-DiT blocks with directed Action/Register self-attention."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from navsim.agents.drivoR_action_dit.action_dit import apply_rope, sinusoidal_embedding_1d, prepare_inference_context
from navsim.agents.drivoR_action_dit.inference_attention import inference_mode, self_attention as inference_self_attention
from .future_time_grid import SOURCE_FUTURE_FRAMES, FULL_FUTURE_INDICES, future_frame_indices as check_frame_indices


def directed_self_attention(attention, x, mask, rope_split=None, use_rope=True, rope_positions=None):
    if inference_mode(attention) != 'default':
        return inference_self_attention(attention, x, mask, rope_split, use_rope, rope_positions)
    b, candidates, tokens, dim = x.shape
    flat = x.reshape(b*candidates,tokens,dim)
    q = attention.norm_q(attention.q(flat))
    k = attention.norm_k(attention.k(flat))
    if not use_rope:
        # Learned input PE only: leave the projected, normalized Q/K unrotated.
        pass
    elif rope_positions is not None:
        q = apply_rope(q, attention.num_heads, positions=rope_positions)
        k = apply_rope(k, attention.num_heads, positions=rope_positions)
    elif rope_split is None:
        # Original joint sequence: positions 0..(A+R-1).
        q = apply_rope(q,attention.num_heads)
        k = apply_rope(k,attention.num_heads)
    else:
        # Rotate each branch from position zero, then keep the same single
        # masked attention over all tokens. V and token order are unchanged.
        q = torch.cat((apply_rope(q[:,:rope_split],attention.num_heads),
                       apply_rope(q[:,rope_split:],attention.num_heads)),dim=1)
        k = torch.cat((apply_rope(k[:,:rope_split],attention.num_heads),
                       apply_rope(k[:,rope_split:],attention.num_heads)),dim=1)
    v = attention.v(flat)
    def split(value):
        return value.reshape(b*candidates,tokens,attention.num_heads,attention.attn_head_dim).transpose(1,2)
    value = F.scaled_dot_product_attention(split(q),split(k),split(v),attn_mask=mask)
    value = value.transpose(1,2).reshape(b,candidates,tokens,-1)
    return attention.o(value)


def joint_block(block, tokens, scene, modulation, mask, rope_split=None, use_rope=True, scene_kv=None,
                rope_positions=None):
    shift_sa,scale_sa,gate_sa,shift_ff,scale_ff,gate_ff = (
        modulation + block.modulation.to(modulation)).unbind(dim=-2)
    tokens = tokens + gate_sa * directed_self_attention(
        block.self_attn,block.norm1(tokens)*(1+scale_sa)+shift_sa,mask,rope_split,use_rope,rope_positions)
    tokens = tokens + block.cross_attn(block.norm3(tokens),scene,scene_kv)
    return tokens + gate_ff * block.ffn(block.norm2(tokens)*(1+scale_ff)+shift_ff)


class ActionRegisterDiT(nn.Module):
    def __init__(self, action_dit, register_dim, action_tokens=8, future_frames=8, registers_per_frame=4,
                 token_order='action_first', attention_mode='register_reads_action',
                 rope_mode='continuous', action_pe='none', future_frame_indices=None):
        super().__init__()
        # Reuse pretrained modules and their parameter names without creating
        # or loading a second Action-DiT. New register adapters start randomly.
        for name in ('action_encoder','time_embedding','time_projection','blocks','head',
                     'scene_projection','ego_projection'):
            setattr(self,name,getattr(action_dit,name))
        self.hidden_dim = action_dit.hidden_dim
        self.freq_dim = action_dit.freq_dim
        self.use_gradient_checkpointing = action_dit.use_gradient_checkpointing
        self.load_report = action_dit.load_report
        self.action_tokens = int(action_tokens)
        self.future_frames = int(future_frames)
        self.registers_per_frame = int(registers_per_frame)
        self.register_tokens = self.future_frames*self.registers_per_frame
        self.register_dim = int(register_dim)
        selected = (None if future_frame_indices is None else
                    check_frame_indices(dict(frame_indices=future_frame_indices)))
        if selected is not None and len(selected) != self.future_frames:
            raise ValueError('future_frames must match the selected future time grid')
        if selected == FULL_FUTURE_INDICES:
            selected = None
        self.register_buffer('future_frame_selection',
                             None if selected is None else torch.tensor(selected), persistent=False)
        if token_order not in ('action_first', 'register_first'):
            raise ValueError('token_order must be action_first or register_first')
        if attention_mode not in ('register_reads_action', 'bidirectional', 'block_diagonal'):
            raise ValueError('attention_mode must be register_reads_action, bidirectional or block_diagonal')
        if rope_mode not in ('continuous', 'separate', 'none'):
            raise ValueError('rope_mode must be continuous, separate or none')
        if action_pe not in ('none', 'learned'):
            raise ValueError('action_pe must be none or learned')
        self.token_order = token_order
        self.attention_mode = attention_mode
        self.rope_mode = rope_mode
        self.use_rope = rope_mode != 'none'
        self.action_pe = action_pe
        self.rope_split = ((self.action_tokens if token_order == 'action_first' else self.register_tokens)
                           if rope_mode == 'separate' else None)
        self.action_slice = (slice(0, self.action_tokens) if token_order == 'action_first'
                             else slice(self.register_tokens, self.register_tokens + self.action_tokens))
        self.register_slice = (slice(self.action_tokens, None) if token_order == 'action_first'
                               else slice(0, self.register_tokens))
        self.register_encoder = nn.Linear(register_dim,self.hidden_dim)
        self.register_head = nn.Linear(self.hidden_dim,register_dim)
        # Retain the baseline's eight physical-time slots and initial draws.
        # A 1 Hz frame at +1s selects row 1, rather than reusing +0.5s row 0.
        time_slots = self.future_frames if selected is None else SOURCE_FUTURE_FRAMES
        self.future_time_embedding = nn.Parameter(torch.randn(time_slots,self.hidden_dim)*.02)
        self.register_slot_embedding = nn.Parameter(torch.randn(self.registers_per_frame,self.hidden_dim)*.02)
        rope_positions = None
        if selected is not None:
            action_positions = torch.arange(self.action_tokens)
            register_positions = (torch.tensor(selected)[:, None]*self.registers_per_frame
                                  + torch.arange(self.registers_per_frame)[None]).flatten()
            if rope_mode == 'continuous':
                if token_order == 'action_first':
                    register_positions = register_positions + self.action_tokens
                else:
                    action_positions = action_positions + SOURCE_FUTURE_FRAMES*self.registers_per_frame
            parts = ((action_positions,register_positions) if token_order == 'action_first'
                     else (register_positions,action_positions))
            rope_positions = torch.cat(parts)
        self.register_buffer('rope_positions', rope_positions, persistent=False)
        if action_pe == 'learned':
            self.action_position_embedding = nn.Parameter(torch.randn(self.action_tokens,self.hidden_dim)*.02)
        else:
            # No extra state-dict key or random draw in existing experiments.
            self.register_parameter('action_position_embedding', None)
        mask = torch.ones(self.action_tokens+self.register_tokens,self.action_tokens+self.register_tokens,dtype=torch.bool)
        if attention_mode in ('register_reads_action', 'block_diagonal'):
            mask[self.action_slice,self.register_slice] = False
        if attention_mode == 'block_diagonal':
            # Both branches retain dense attention within their own tokens.
            mask[self.register_slice,self.action_slice] = False
        self.register_buffer('attention_mask',mask,persistent=False)
        self.action_mode = self.register_mode = 'flow'
        self.register_parameter('action_queries', None)
        self.register_parameter('register_queries', None)
        self.register_buffer('alignment_modes', None)

    def configure_alignment(self, action_mode, register_mode, proposal_num):
        """Replace selected noisy inputs with candidate-specific learned queries.

        Called after the complete A28 model (including scorer) is initialized.
        A local generator preserves the baseline's global initialization RNG;
        all three controls start with exactly the same shared weights/queries.
        """
        if action_mode not in ('flow', 'query') or register_mode not in ('flow', 'query'):
            raise ValueError('Alignment branch modes must be flow or query')
        if self.action_queries is not None or self.register_queries is not None:
            raise ValueError('Alignment queries must only be initialized once')
        if int(proposal_num) < 1:
            raise ValueError('Alignment requires a positive proposal count')
        self.action_mode, self.register_mode = action_mode, register_mode
        if action_mode == register_mode == 'flow':
            return
        generator = torch.Generator(device='cpu').manual_seed(torch.initial_seed())
        reference = self.future_time_embedding
        def queries(tokens, active):
            values = torch.randn(int(proposal_num), tokens, self.hidden_dim, generator=generator)*.02
            return nn.Parameter(values.to(reference), requires_grad=active)
        self.action_queries = queries(self.action_tokens, action_mode == 'query')
        self.register_queries = queries(self.register_tokens, register_mode == 'query')
        self.alignment_modes = torch.tensor([action_mode == 'query', register_mode == 'query'],
                                           dtype=torch.bool, device=reference.device)
        # Bypassed input adapters must not enter DDP's trainable parameter set.
        if action_mode == 'query':
            self.action_encoder.requires_grad_(False)
        if register_mode == 'query':
            self.register_encoder.requires_grad_(False)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        if self.alignment_modes is not None:
            saved = state_dict.get(prefix+'alignment_modes')
            if saved is None or not torch.equal(saved.cpu(), self.alignment_modes.cpu()):
                error_msgs.append(prefix+'alignment_modes: checkpoint generation/alignment modes '
                                  'do not match this training/evaluation configuration')
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def modulation(self, timesteps, ego):
        b,m = timesteps.shape
        time = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim,timesteps.float().reshape(-1)))
        condition = time.reshape(b,m,self.hidden_dim)+ego[:,None]
        return self.time_projection(condition).reshape(b,m,6,self.hidden_dim)

    prepare_inference_context = prepare_inference_context

    def forward(self, noisy_action, noisy_registers, timesteps, scene, ego, *, clean_action=False,
                inference_context=None):
        b,m = timesteps.shape
        if clean_action and self.action_mode == 'query':
            raise ValueError('Stage1 clean GT actions cannot be combined with query alignment')
        if inference_context is None:
            scene, ego = self.scene_projection(scene), self.ego_projection(ego)
            scene_kv = (None,) * len(self.blocks)
        else:
            if torch.is_grad_enabled():
                raise ValueError('The visual K/V cache is for no-grad inference only')
            scene, ego, scene_kv = inference_context
            if len(scene_kv) != len(self.blocks):
                raise ValueError('Visual K/V cache depth does not match this DiT')
        if self.action_mode == 'query':
            if noisy_action is not None or m != len(self.action_queries):
                raise ValueError('Query Action requires no noisy/GT input and the configured proposal count')
            action = self.action_queries.to(scene.dtype)[None].expand(b,-1,-1,-1)
        else:
            action = self.action_encoder(noisy_action)
        if self.action_position_embedding is not None:
            action = action+self.action_position_embedding.to(action.dtype)[None,None]
        if self.register_mode == 'query':
            if noisy_registers is not None or m != len(self.register_queries):
                raise ValueError('Query Register requires no noisy/teacher input and the configured proposal count')
            registers = self.register_queries.to(scene.dtype)[None].expand(b,-1,-1,-1)
        else:
            registers = self.register_encoder(noisy_registers)
        future_time = self.future_time_embedding
        if self.future_frame_selection is not None:
            future_time = future_time.index_select(0, self.future_frame_selection)
        position = (future_time[:,None]+self.register_slot_embedding[None]).reshape(1,1,self.register_tokens,-1)
        registers = registers+position.to(registers.dtype)
        parts = (action, registers) if self.token_order == 'action_first' else (registers, action)
        tokens = torch.cat(parts,dim=2)
        if self.action_mode == self.register_mode == 'flow':
            reg_mod = self.modulation(timesteps,ego)
            action_mod = self.modulation(torch.zeros_like(timesteps),ego) if clean_action else reg_mod
        else:
            # A direct predictor has no diffusion timestep at train OR test.
            zero_mod = self.modulation(torch.zeros_like(timesteps),ego)
            flow_mod = (zero_mod if self.action_mode == self.register_mode == 'query'
                        else self.modulation(timesteps,ego))
            reg_mod = zero_mod if self.register_mode == 'query' else flow_mod
            action_mod = zero_mod if self.action_mode == 'query' else flow_mod
        mods = (action_mod[:,:,None].expand(-1,-1,self.action_tokens,-1,-1),
                reg_mod[:,:,None].expand(-1,-1,self.register_tokens,-1,-1))
        modulation = torch.cat(mods if self.token_order == 'action_first' else mods[::-1],dim=2)
        for block, kv in zip(self.blocks, scene_kv):
            if self.use_gradient_checkpointing and self.training and torch.is_grad_enabled():
                tokens = checkpoint(joint_block,block,tokens,scene,modulation,self.attention_mask,
                                    self.rope_split,self.use_rope,None,self.rope_positions,use_reentrant=False)
            else:
                tokens = joint_block(block,tokens,scene,modulation,self.attention_mask,self.rope_split,self.use_rope,kv,
                                     self.rope_positions)
        action_prediction = noisy_action if clean_action else self.head(tokens[:,:,self.action_slice])
        register_prediction = self.register_head(tokens[:,:,self.register_slice])
        return action_prediction,register_prediction
