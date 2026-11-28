"""Full native LTX-2B / CogVideoX-2B backbones with directed A28 tokens.

Only trajectory I/O and current-condition adapters are new. All native blocks,
time conditioning, normalization, VAE-latent I/O, and positional formulas are
retained. Segment attention is evaluated in separate calls so SDPA can use its
fused kernels without materializing a large dense mask.
"""

from functools import partial
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .native_video_vae import add_ltx_source
from .native_video_schedule import LtxFlowSchedule, CogVideoSchedule


def split_heads(x, heads):
    return x.reshape(*x.shape[:-1], heads, x.shape[-1] // heads).transpose(-3, -2)


def merge_heads(x):
    return x.transpose(-3, -2).flatten(-2)


def action_future_attention(q, k, v, action_tokens):
    """Action reads Action; Future reads Action+Future. Candidates stay separate."""
    a = int(action_tokens)
    action = F.scaled_dot_product_attention(q[..., :a, :], k[..., :a, :], v[..., :a, :])
    future = F.scaled_dot_product_attention(q[..., a:, :], k, v)
    return torch.cat((action, future), dim=-2)


def prefix_attention(q, k, v, cq, ck, cv, action_tokens, candidate_chunk):
    """Exact [Current | Action | Future] mask, storing Current only once per scene.

    q/k/v: [B,M,H,A+R,D]; cq/ck/cv: [B,H,C,D]. No candidate
    can attend another candidate. Current never reads Action or Future.
    """
    b, candidates, heads, length, dim = q.shape
    current = F.scaled_dot_product_attention(cq, ck, cv)
    outputs = []
    a = int(action_tokens)
    for start in range(0, candidates, candidate_chunk):
        end = min(start + candidate_chunk, candidates)
        n = end - start
        # Expansion is limited to this chunk; the 64-way current prefix is not
        # stored in the checkpointed residual stream or recomputed 64 times.
        shared_k = ck[:, None].expand(-1, n, -1, -1, -1)
        shared_v = cv[:, None].expand(-1, n, -1, -1, -1)
        keys = torch.cat((shared_k, k[:, start:end]), dim=-2).reshape(b*n, heads, -1, dim)
        values = torch.cat((shared_v, v[:, start:end]), dim=-2).reshape(b*n, heads, -1, dim)
        queries = q[:, start:end].reshape(b*n, heads, length, dim)
        allowed_a = ck.shape[-2] + a
        out_a = F.scaled_dot_product_attention(queries[:, :, :a], keys[:, :, :allowed_a], values[:, :, :allowed_a])
        out_r = F.scaled_dot_product_attention(queries[:, :, a:], keys, values)
        outputs.append(torch.cat((out_a, out_r), dim=-2).reshape(b, n, heads, length, dim))
    return torch.cat(outputs, dim=1), current


def ltx_attention(attn, x, action_tokens, freqs=None, context=None, batch=None):
    q = attn.q_norm(attn.to_q(x))
    source = x if context is None else context
    k, v = attn.k_norm(attn.to_k(source)), attn.to_v(source)
    if context is None:
        q, k = attn.apply_rotary_emb(q, freqs), attn.apply_rotary_emb(k, freqs)
        out = merge_heads(action_future_attention(split_heads(q, attn.heads),
            split_heads(k, attn.heads), split_heads(v, attn.heads), action_tokens))
    else:
        candidates, length = x.shape[0] // batch, x.shape[1]
        # Every candidate reads the same condition. Flattening only queries is
        # equivalent to repeating the context, including its gradient sum.
        q = split_heads(q.reshape(batch, candidates*length, -1), attn.heads)
        out = merge_heads(F.scaled_dot_product_attention(q, split_heads(k, attn.heads),
                                                        split_heads(v, attn.heads)))
        out = out.reshape(batch*candidates, length, -1)
    return attn.to_out[1](attn.to_out[0](out))


def ltx_block(block, x, context, t_mod, cos, sin, action_tokens, batch):
    mod = block.scale_shift_table[None, None] + t_mod.reshape(len(x), 1, 6, -1)
    shift, scale, gate, ff_shift, ff_scale, ff_gate = mod.unbind(2)
    normalized = block.norm1(x) * (1 + scale) + shift
    x = x + gate * ltx_attention(block.attn1, normalized, action_tokens, (cos, sin))
    x = x + ltx_attention(block.attn2, x, action_tokens, context=context, batch=batch)
    return x + ff_gate * block.ff(block.norm2(x) * (1 + ff_scale) + ff_shift)


def cog_block(block, x, current, temb, action_tokens, candidate_chunk):
    b, candidates, length, width = x.shape
    normalized, c_normalized, gate, c_gate = block.norm1(x.flatten(1, 2), current, temb)
    attn = block.attn1
    def qkv(value):
        q = attn.norm_q(split_heads(attn.to_q(value), attn.heads))
        k = attn.norm_k(split_heads(attn.to_k(value), attn.heads))
        v = split_heads(attn.to_v(value), attn.heads)
        return q, k, v
    q, k, v = qkv(normalized.reshape(b, candidates, length, width))
    cq, ck, cv = qkv(c_normalized)
    attended, c_attended = prefix_attention(q, k, v, cq, ck, cv, action_tokens, candidate_chunk)
    project = lambda value: attn.to_out[1](attn.to_out[0](merge_heads(value)))
    x = x + gate[:, None] * project(attended)
    current = current + c_gate * project(c_attended)
    normalized, c_normalized, gate, c_gate = block.norm2(x.flatten(1, 2), current, temb)
    # Native FFN is tokenwise, so separate calls preserve the joint-block math.
    x = x + gate[:, None] * block.ff(normalized).reshape_as(x)
    current = current + c_gate * block.ff(c_normalized)
    return x, current


class NativeVideoActionRegisterDiT(nn.Module):
    action_mode = "flow"
    register_mode = "flow"
    token_order = "action_first"
    attention_mode = "register_reads_action"

    def __init__(self, options, context_dim, action_tokens, current_grid, future_image_size,
                 num_cameras=1, backbone=None, scheduler_config=None):
        super().__init__()
        self.family = str(options.backend)
        self.action_tokens, self.future_frames, self.registers_per_frame = int(action_tokens), 8, 4
        self.register_count = 32
        self.register_dim = 128 if self.family == "ltx" else 16
        self.hidden_dim = int(options.hidden_dim)
        self.current_grid = tuple(current_grid)
        self.num_cameras = int(num_cameras)
        self.use_gradient_checkpointing = bool(options.gradient_checkpointing)
        self.candidate_chunk = int(options.get("candidate_chunk", 4))
        if self.candidate_chunk < 1 or self.action_tokens != 8:
            raise ValueError("Native A28 requires eight action/future frames and a positive candidate chunk")
        path = Path(options.native_model_path)
        load = bool(options.pretrained_path)
        if load and Path(options.pretrained_path).resolve() != path.resolve():
            raise ValueError("Native architecture and pretrained weights must name the same checkpoint")
        if backbone is None:
            if self.family == "ltx":
                add_ltx_source(options.native_source_root)
                from safetensors import safe_open
                from fastwam.models.ltx._vendor.ltx_video.models.transformers.transformer3d import Transformer3DModel
                with safe_open(path, framework="pt", device="cpu") as handle:
                    metadata = json.loads(handle.metadata()["config"])
                    scheduler_config = metadata["scheduler"]
                    with torch.device("meta" if load else "cpu"):
                        backbone = Transformer3DModel.from_config(metadata["transformer"])
                    if load:
                        state = {k.removeprefix("model.diffusion_model."): handle.get_tensor(k)
                                 for k in handle.keys() if k.startswith("model.diffusion_model.")}
                        # Call nn.Module directly so the vendor filtering wrapper
                        # cannot discard mismatches or hide the strict report.
                        nn.Module.load_state_dict(backbone, state, strict=True, assign=True)
            elif self.family == "cogvideox":
                from diffusers import CogVideoXTransformer3DModel
                scheduler_config = json.loads((path/"scheduler/scheduler_config.json").read_text())
                if load:
                    backbone, report = CogVideoXTransformer3DModel.from_pretrained(path, subfolder="transformer",
                        local_files_only=True, torch_dtype=torch.float32, output_loading_info=True)
                    if any(report.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
                        raise ValueError(f"CogVideoX DiT did not load exactly: {report}")
                else:
                    backbone = CogVideoXTransformer3DModel.from_config(
                        json.loads((path/"transformer/config.json").read_text()))
            else:
                raise ValueError(f"Unknown native video backbone: {self.family}")
        self.backbone = backbone.float()
        cfg = backbone.config
        if (len(backbone.transformer_blocks) != options.num_layers
                or cfg.num_attention_heads * cfg.attention_head_dim != self.hidden_dim
                or cfg.num_attention_heads != options.num_heads
                or cfg.attention_head_dim != options.attn_head_dim
                or backbone.transformer_blocks[0].ff.net[0].proj.weight.shape[0] != options.ffn_dim):
            raise ValueError("Native block depth/head geometry must match the original checkpoint exactly")
        self.load_report = dict(format=self.family+"_native", pretrained=load, strict=True,
            loaded_tensors=len(backbone.state_dict()) if load else 0,
            interpolated_tensors=0, path=str(path), layers=len(backbone.transformer_blocks), hidden_dim=self.hidden_dim)
        self.schedule = (LtxFlowSchedule(self.action_tokens+self.register_count, scheduler_config)
                         if self.family == "ltx" else CogVideoSchedule(scheduler_config))
        self.action_encoder = nn.Linear(3, self.hidden_dim)
        self.head = nn.Linear(self.hidden_dim, 3)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.ego_projection = nn.Linear(context_dim, self.hidden_dim)
        self.current_projection = nn.Linear(context_dim, int(cfg.caption_channels if self.family == "ltx"
                                                            else cfg.text_embed_dim))
        self.type_embedding = nn.Parameter(torch.randn(2, self.hidden_dim)*.02)
        if self.family == "ltx":
            if cfg.in_channels != 128 or cfg.out_channels != 128:
                raise ValueError("Expected LTX-2B's 128-channel VAE latent I/O")
            # LTX RoPE uses physical pixel coordinates and time in seconds.
            time = torch.arange(1, 9).float() * .5
            action_grid = torch.stack((time, torch.zeros_like(time), torch.zeros_like(time)))
            height, width = tuple(future_image_size)
            y, x = torch.meshgrid(torch.tensor([.25, .75])*height, torch.tensor([.25, .75])*width, indexing="ij")
            future_grid = torch.stack((time.repeat_interleave(4), y.flatten().repeat(8), x.flatten().repeat(8)))
            self.register_buffer("indices_grid", torch.cat((action_grid, future_grid), dim=1)[None], persistent=False)
        else:
            if (cfg.in_channels != 16 or cfg.out_channels != 16 or cfg.patch_size != 2
                    or cfg.use_rotary_positional_embeddings or cfg.use_learned_positional_embeddings):
                raise ValueError("Expected CogVideoX-2B's patch2 / fixed 3D sin-cos position contract")
            from diffusers.models.embeddings import get_3d_sincos_pos_embed
            def positions(grid, frames):
                return get_3d_sincos_pos_embed(self.hidden_dim, (grid[1], grid[0]), frames,
                    spatial_interpolation_scale=cfg.spatial_interpolation_scale,
                    temporal_interpolation_scale=cfg.temporal_interpolation_scale, output_type="pt").float()
            self.register_buffer("current_position", positions(self.current_grid, 1).flatten(0, 1)
                                 .repeat(self.num_cameras, 1), persistent=False)
            self.register_buffer("action_position", positions((1, 1), 9)[1:, 0], persistent=False)
            self.register_buffer("future_position", positions((2, 2), 9)[1:].flatten(0, 1), persistent=False)

    @property
    def blocks(self):
        return self.backbone.transformer_blocks

    def forward(self, actions, registers, timesteps, scene, ego, clean_action=False):
        if clean_action:
            raise ValueError("Native video experiments implement joint A28 training")
        b, candidates = timesteps.shape
        if not torch.equal(timesteps, timesteps[:, :1].expand_as(timesteps)):
            raise ValueError("Shared current-prefix computation requires A28's one timestep per scene")
        if (actions.shape != (b, candidates, 8, 3)
                or registers.shape != (b, candidates, 32, self.register_dim)):
            raise ValueError("Expected eight action and 8x4 future tokens per candidate")
        if self.family == "ltx":
            return self._ltx(actions, registers, timesteps, scene, ego)
        return self._cog(actions, registers, timesteps, scene, ego)

    def _ltx(self, actions, registers, times, scene, ego):
        b, m = times.shape
        a = self.action_encoder(actions) + self.type_embedding[0]
        r = self.backbone.patchify_proj(registers) + self.type_embedding[1]
        x = (torch.cat((a, r), dim=2) + self.ego_projection(ego)[:, None, None]).flatten(0, 1)
        context = self.backbone.caption_projection(self.current_projection(scene))
        scaled = times.flatten() * self.backbone.timestep_scale_multiplier
        t_mod, embedded = self.backbone.adaln_single(scaled, {"resolution": None, "aspect_ratio": None},
                                                    batch_size=b*m, hidden_dtype=x.dtype)
        cos, sin = self.backbone.precompute_freqs_cis(self.indices_grid.expand(b*m, -1, -1))
        for block in self.blocks:
            fn = partial(ltx_block, block, action_tokens=self.action_tokens, batch=b)
            args = (x, context, t_mod[:, None], cos, sin)
            x = checkpoint(fn, *args, use_reentrant=False) if self.use_gradient_checkpointing and torch.is_grad_enabled() else fn(*args)
        shift, scale = (self.backbone.scale_shift_table[None] + embedded[:, None]).unbind(1)
        x = self.backbone.norm_out(x) * (1 + scale[:, None]) + shift[:, None]
        av = self.head(x[:, :8]).reshape_as(actions)
        rv = self.backbone.proj_out(x[:, 8:]).reshape_as(registers)
        return (self.schedule.prediction_to_clean(av, actions, times),
                self.schedule.prediction_to_clean(rv, registers, times))

    def _cog(self, actions, registers, times, scene, ego):
        b, m = times.shape
        a = self.action_encoder(actions) + self.type_embedding[0] + self.action_position
        # A pooled future cell represents a constant native 2x2 latent patch.
        # Summing the native Conv2d kernel is exactly patchifying that tile;
        # averaging its native 2x2 output returns the same pooled target units.
        patch = self.backbone.patch_embed.proj
        r = F.linear(registers, patch.weight.sum((-1, -2)), patch.bias)
        r = r + self.type_embedding[1] + self.future_position
        x = torch.cat((a, r), dim=2) + self.ego_projection(ego)[:, None, None]
        current = self.backbone.patch_embed.text_proj(self.current_projection(scene))
        if current.shape[1] != len(self.current_position):
            raise ValueError("Current CogVideoX prefix must retain every native image patch")
        current = current + self.current_position
        temb = self.backbone.time_embedding(self.backbone.time_proj(times[:, 0]).to(x.dtype))
        x, current = self.backbone.embedding_dropout(x), self.backbone.embedding_dropout(current)
        for block in self.blocks:
            fn = partial(cog_block, block, action_tokens=self.action_tokens, candidate_chunk=self.candidate_chunk)
            args = (x, current, temb)
            x, current = checkpoint(fn, *args, use_reentrant=False) if self.use_gradient_checkpointing and torch.is_grad_enabled() else fn(*args)
        x = self.backbone.norm_final(x).flatten(0, 1)
        x = self.backbone.norm_out(x, temb=temb[:, None].expand(-1, m, -1).flatten(0, 1))
        av = self.head(x[:, :8]).reshape_as(actions)
        rv = self.backbone.proj_out(x[:, 8:]).reshape(b, m, 32, self.register_dim, 2, 2).mean((-1, -2))
        return (self.schedule.prediction_to_clean(av, actions, times),
                self.schedule.prediction_to_clean(rv, registers, times))
