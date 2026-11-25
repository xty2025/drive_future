"""Where do A28's register tokens look in the current frame? Attention heat maps over the current camera image.

A28 (navtrain repeat, navtest 94.0420) feeds Action-DiT the current front camera's DINOv3 patch tokens (1152x672 ->
42x72 = 3024 patches) and denoises 32 future register tokens (8 future frames x the 4 native DINOv3 registers) jointly
with the 8 action tokens. The register targets are the EMA teacher's normalised storage (register) tokens of the real
future frames (each squashed to 384x384 -> 24x24 patches).

Per scene, two figures:
  1. current-frame registers -> current-frame patches, DINOv3 self-attention (the 4 storage-token rows, heads averaged):
     the current-frame encoder (A28's DINOv3-L with merged Q/V LoRA; its registers are computed but A28 only passes
     the patches on), the EMA teacher on the same frame (the encoder that defines the register targets), and the
     teacher by layer;
  2. Action-DiT: the 32 predicted future registers' cross-attention to the 3024 current-frame patch tokens (keys after
     scene_projection, norm_k; heads averaged), for the proposal the scorer picks, in the last of the 10 Euler steps:
     per future frame, per register slot, against the 8 action tokens, and by layer; plus the teacher's register
     attention on the real logged future frames, i.e. what the target registers summarise.

The agent is built from the evaluation's saved Hydra config and samples with its fixed per-scene seed
(navsim_scene_seed_v1, base 2, FP32, one scene per forward), so the picked proposal is the evaluated one; its official
PDMS is recomputed and checked against the evaluation CSV. Attention is recomputed from the modules' own Q/K inside
the forward pass (same projections, norms and RoPE as the model), without changing any output.

Heat maps: viridis, one block per patch token (no smoothing), colour linear in the attention weight from 0 to the
99.5th percentile of each map, over the photo with a light wash that grows with the value. Each scene's maps are
saved (test/<n>_<token>.npz), so --reuse <run> redraws the figures without the model.
"""

import argparse
import json
import lzma
import os
import pickle
import random
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.gridspec import GridSpec
from PIL import Image

import visualize_proposals_bev as vpb
from navsim.agents.drivoR.proposal_analysis import SPLITS, load_agent_from_config, log_of, make_scene_loader, restrict_cameras
from navsim.common.dataloader import MetricCacheLoader
from navsim.common.oss_image import load_camera_image
from navsim.planning.training.inference_seed import scene_randomness

A28_EVAL = (vpb.DRIVOR_ROOT / "exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_repeat/"
            "gapfill_a28_repeat_seed2_20261106_123415")
# Scenes from the earlier proposal galleries: a left turn at an intersection, a curve, a queue behind a pickup, a
# parked car ahead. --num-random adds random navtest scenes.
DEFAULT_TOKENS = ["fe9e76e6cac35fba", "0a672fa6dbb95d68", "a2b2c80a9db75f5f", "435eadb0f1fe5b49"]
FRAME_TIMES = [f"+{0.5 * (i + 1):.1f} s" for i in range(8)]
# Viridis, as in most attention figures: dark purple = little attention, yellow = most. One block per patch token.
HEAT = matplotlib.colormaps["viridis"]
# Opacity of the colour over the photo at the lowest and the highest value (growing with value**2): a light wash keeps
# the scene readable where attention is low, while the peaks are almost opaque.
WASH_ALPHA = (0.18, 0.9)
FIGURE_DPI = 140
INK, MUTED = vpb.INK, vpb.MUTED
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-dir", type=Path, default=A28_EVAL,
                        help="evaluation run with code/hydra/config.yaml, seed_protocol.json and the CSV")
    parser.add_argument("--tokens", nargs="*", default=DEFAULT_TOKENS, help="navtest scene tokens")
    parser.add_argument("--num-random", type=int, default=4, help="extra random navtest scenes")
    parser.add_argument("--seed", type=int, default=0, help="random scene choice")
    parser.add_argument("--metric-cache", type=Path, default=vpb.DRIVOR_ROOT.parent / "data/metric_cache_navtest")
    parser.add_argument("--output-dir", type=Path,
                        default=vpb.DRIVOR_ROOT / f"exp/viz/a28_register_attention_{datetime.now():%Y%m%d_%H%M%S}")
    parser.add_argument("--clip-percentile", type=float, default=99.5,
                        help="colour scale of each map: 0 -> this percentile of the map")
    parser.add_argument("--reuse", type=Path,
                        help="redraw this earlier run's figures in place from its saved arrays (no model)")
    return vpb.resolve_caller_paths(parser.parse_args())


# ----------------------------------------------------------------------------- attention capture

class VitRegisterAttention:
    """Record, per DINOv3 block, the attention rows of the prefix tokens (CLS + storage registers) over all tokens.

    Wraps each SelfAttention.compute_attention: q/k are split and RoPE-rotated exactly as in the official code
    (dinov3/layers/attention.py), softmax(q k^T * scale) is formed for the prefix rows only, then the original
    computation runs unchanged."""

    def __init__(self, vit):
        self.prefix = 1 + int(vit.n_storage_tokens)
        self.maps = {}
        self.max_error = 0.0  # |weights @ V - the module's own attention output| on the prefix rows
        self._patched = []
        for index, block in enumerate(vit.blocks):
            attention = block.attn
            original = attention.compute_attention

            def wrapped(qkv, attn_bias=None, rope=None, _attention=attention, _original=original, _index=index):
                batch, tokens, _ = qkv.shape
                width, heads = _attention.qkv.in_features, _attention.num_heads
                q, k, v = torch.unbind(qkv.reshape(batch, tokens, 3, heads, width // heads), 2)
                q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
                if rope is not None:
                    q, k = _attention.apply_rope(q, k, rope)
                logits = q[:, :, :self.prefix].float() @ k.float().transpose(-1, -2) * _attention.scale
                weights = logits.softmax(-1)
                self.maps[_index] = weights.mean(1).cpu()  # [B, prefix, tokens], heads averaged
                result = _original(qkv, attn_bias=attn_bias, rope=rope)
                rebuilt = (weights @ v.float()).transpose(1, 2).reshape(batch, self.prefix, width)
                self.max_error = max(self.max_error, float((rebuilt - result[:, :self.prefix].float()).abs().max()))
                return result

            attention.compute_attention = wrapped
            self._patched.append(attention)

    def stacked(self):
        """[layers, B, prefix, tokens]"""
        return torch.stack([self.maps[i] for i in sorted(self.maps)])

    def remove(self):
        for attention in self._patched:
            del attention.compute_attention  # back to the class method


class DitCrossAttention:
    """Record Action-DiT cross-attention weights (all action + register tokens over the scene patches) in one
    denoising step. The DiT runs once per Euler step, each block calling cross_attn once, so a call counter gives
    (step, block). K comes from the cached projected K/V that the block itself uses."""

    def __init__(self, blocks, keep_step):
        self.layers, self.keep_step, self.calls, self.maps = len(blocks), keep_step, 0, {}
        self.max_error, self.output_scale = 0.0, 0.0  # o(weights @ V) vs the block's own cross-attention output
        self.handles = [block.cross_attn.register_forward_hook(self._hook) for block in blocks]

    def _hook(self, module, args, output):
        step, layer = divmod(self.calls, self.layers)
        self.calls += 1
        if step != self.keep_step:
            return
        x, scene = args[0], args[1]
        projected = args[2] if len(args) > 2 else None
        b, m, t, _ = x.shape
        heads, dim = module.num_heads, module.attn_head_dim
        q = module.norm_q(module.q(x)).reshape(b, m * t, heads, dim).transpose(1, 2)
        k, v = module.project_kv(scene) if projected is None else projected
        weights = (q.float() @ k.float().transpose(-1, -2) / dim ** 0.5).softmax(-1)  # [b, heads, m*t, patches]
        self.maps[layer] = weights.mean(1).reshape(b, m, t, -1).half()
        rebuilt = module.o((weights @ v.float()).transpose(1, 2).reshape(b, m, t, -1).to(output.dtype))
        self.max_error = max(self.max_error, float((rebuilt - output).abs().max()))
        self.output_scale = max(self.output_scale, float(output.abs().max()))

    def stacked(self):
        """[layers, B, M, T, patches]"""
        return torch.stack([self.maps[i] for i in range(self.layers)])

    def remove(self):
        for handle in self.handles:
            handle.remove()


# ----------------------------------------------------------------------------- data and model

def scene_inputs(loader, agent, token, sensor_blobs):
    """Model features, the raw current front image and the 8 logged future front images (+0.5 ... +4.0 s)."""
    scene = loader.get_scene_from_token(token)
    agent_input = scene.get_agent_input()
    restricted = restrict_cameras(agent_input, agent.get_sensor_config())
    features = {}
    for builder in agent.get_feature_builders():
        features.update(builder.compute_features(restricted))
    current = scene.scene_metadata.num_history_frames - 1
    raw = scene.frames[current].cameras.cam_f0.image
    future = []
    for step in range(1, 9):
        camera = scene.frames[current + step].cameras.cam_f0
        future.append(camera.image if camera.image is not None else load_camera_image(sensor_blobs, camera.image_path))
    return features, raw, future, scene.scene_metadata.log_name


def teacher_input(images, size):
    """As the training target builder: bicubic resize of the full frame to size (W,H), ImageNet normalisation."""
    arrays = [np.asarray(Image.fromarray(image).resize(size, Image.Resampling.BICUBIC), dtype=np.float32) / 255.
              for image in images]
    return torch.from_numpy((np.stack(arrays) - IMAGENET_MEAN) / IMAGENET_STD).permute(0, 3, 1, 2).contiguous()


def score_trajectories(token, trajectories, cache_paths, simulator, scorer):
    from navsim.evaluate.pairwise_pdm_score import PDM_FIELDS, pairwise_pdm_scores

    with lzma.open(cache_paths[token], "rb") as stream:
        metric_cache = pickle.load(stream)
    rows = pairwise_pdm_scores(metric_cache, trajectories, simulator, scorer)
    return rows[:, list(PDM_FIELDS).index("score")]


def analyse_scene(agent, features, raw, future, token, base_seed, device):
    model = agent._drivor_model
    backbone = model.image_backbone
    teacher = model.ema_teacher
    student_capture = VitRegisterAttention(backbone.native_vit)
    dit_capture = DitCrossAttention(model.action_dit.blocks, keep_step=model.num_inference_steps - 1)
    batch = {key: value[None].to(device) if torch.is_tensor(value) else value for key, value in features.items()}
    try:
        with torch.no_grad(), scene_randomness(base_seed, token, device):
            output = agent.forward(batch)
    finally:
        student_capture.remove()
        dit_capture.remove()
    teacher_capture = VitRegisterAttention(teacher.encoder)
    teacher_size = tuple(int(v) for v in model._config.future_register.image_size)
    try:
        with torch.no_grad():
            teacher.encoder.forward_features(teacher_input([raw] + future, teacher_size).to(device))
    finally:
        teacher_capture.remove()

    pdm_score = output["pdm_score"][0].float().cpu().numpy()
    selected = int(np.argmax(pdm_score))
    cross = dit_capture.stacked()[:, 0].float().cpu()  # [layers, M, T, patches]
    actions = model.poses_num
    patch = backbone.patch_size
    width, height = backbone.image_size
    student_grid = (height // patch[0], width // patch[1])
    teacher_grid = (teacher_size[1] // patch[0], teacher_size[0] // patch[1])
    if cross.shape[-1] != student_grid[0] * student_grid[1]:
        raise ValueError(f"Expected {student_grid} current patch tokens, got {cross.shape[-1]}")
    # The model input image (1152x672), at uint8 precision so a redraw from the saved arrays is identical; the logged
    # future frames at half that size, as drawn.
    image = features["image"][0].permute(1, 2, 0).numpy() * IMAGENET_STD + IMAGENET_MEAN
    image = (np.round(np.clip(image, 0, 1) * 255) / 255).astype(np.float32)
    half = (image.shape[1] // 2, image.shape[0] // 2)
    future = [np.asarray(Image.fromarray(frame).resize(half, Image.Resampling.BICUBIC)) for frame in future]
    blocks = block_statistics(cross, actions, model.register_frames, model.registers_per_frame, selected)
    checks = dict(student_vit_max_error=student_capture.max_error, teacher_vit_max_error=teacher_capture.max_error,
                  dit_cross_max_error=dit_capture.max_error, dit_cross_output_max=dit_capture.output_scale)
    return dict(blocks=blocks, checks=checks,
        token=token, image=image, future=future,
        proposals=output["proposals"][0].float().cpu().numpy(), pdm_score=pdm_score, selected=selected,
        student=student_capture.stacked()[:, 0], teacher=teacher_capture.stacked(),  # [L,5,N] / [L,9,5,N]
        cross_selected=cross[:, selected],  # [layers, T, patches]
        actions=actions, frames=model.register_frames, slots=model.registers_per_frame,
        student_grid=student_grid, teacher_grid=teacher_grid, steps=model.num_inference_steps)


def pairwise(maps):
    """Median Pearson r and median total-variation distance (half L1, the share of attention that moves) over all
    pairs of rows of maps [n, patches]."""
    maps = maps.double()
    centred = maps - maps.mean(-1, keepdim=True)
    normed = centred / centred.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    upper = torch.triu(torch.ones(len(maps), len(maps), dtype=torch.bool), 1)
    r = (normed @ normed.T)[upper]
    tv = (torch.cdist(maps, maps, p=1) / 2)[upper]
    return float(r.median()), float(tv.median())


def block_statistics(cross, actions, frames, slots, selected):
    """Per DiT block, and for the 30-block mean ('mean'): does the register map depend on the proposal, the future
    frame or the register slot? cross: [layers, M, T, patches]."""
    rows = []
    for layer in list(range(cross.shape[0])) + ["mean"]:
        block = cross.mean(0) if layer == "mean" else cross[layer]  # [M, T, patches]
        registers = block[:, actions:]
        picked = registers[selected].reshape(frames, slots, -1)
        register_map, action_map = registers[selected].mean(0), block[selected, :actions].mean(0)
        entropy, top = map_stats(register_map)
        r_proposals, tv_proposals = pairwise(registers.mean(1))
        r_frames, tv_frames = pairwise(picked.mean(1))
        r_slots, tv_slots = pairwise(picked.mean(0))
        rows.append(dict(
            block=layer if layer == "mean" else layer + 1, entropy=entropy, top1pct=top,
            r_proposals=r_proposals, tv_proposals=tv_proposals, r_frames=r_frames, tv_frames=tv_frames,
            tv_first_last_frame=float((picked[0].mean(0) - picked[-1].mean(0)).abs().sum() / 2),
            r_slots=r_slots, tv_slots=tv_slots,
            r_register_action=float(correlation(register_map[None].double(), action_map[None].double())[0]),
            tv_register_action=float((register_map - action_map).abs().sum() / 2)))
    return rows


# ----------------------------------------------------------------------------- plotting

def map_stats(weights):
    """weights over patches (any shape): normalised entropy and the share of the top 1% patches."""
    p = weights.flatten().double()
    p = p / p.sum()
    entropy = float(-(p * (p + 1e-30).log()).sum() / np.log(len(p)))
    top = float(p.topk(max(1, len(p) // 100)).values.sum())
    return entropy, top


def patch_overlay(image, values, grid, clip):
    """The photo (H,W,3 in 0..1) under one viridis block per patch token (nearest, no smoothing). Colour is linear in
    the attention weight, 0 -> the clip percentile of this map; the opacity of the wash grows with it."""
    values = np.asarray(values, dtype=np.float32).reshape(grid)
    level = np.clip(values / max(float(np.percentile(values, clip)), 1e-12), 0, 1)
    h, w = image.shape[:2]
    level = level[np.arange(h) * grid[0] // h][:, np.arange(w) * grid[1] // w]
    alpha = (WASH_ALPHA[0] + (WASH_ALPHA[1] - WASH_ALPHA[0]) * level ** 2)[..., None]
    return image * (1 - alpha) + HEAT(level)[..., :3] * alpha


def draw_heat(ax, image, values, grid, clip, title, note=None):
    ax.imshow(patch_overlay(image, values, grid, clip))
    ax.set_xticks([]), ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(vpb.AXIS)
    ax.set_title(title, fontsize=10, color=INK, loc="left", pad=4)
    if note:
        ax.text(0.01, 0.02, note, transform=ax.transAxes, fontsize=8, color=INK, va="bottom",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))


def heat_note(weights, prefix_share=None):
    entropy, top = map_stats(weights)
    parts = [f"top1% {100 * top:.0f}%", f"H {entropy:.2f}"]
    if prefix_share is not None:
        parts.insert(0, f"on patches {100 * prefix_share:.0f}%")
    return " · ".join(parts)


def add_colorbar(fig, rect, clip):
    ax = fig.add_axes(rect)
    ax.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap=HEAT)
    ax.set_yticks([])
    ax.set_xticks([0, 255], ["0", f"p{clip:g} of each map"], fontsize=8, color=MUTED)
    ax.set_title("attention weight, one block per patch token", fontsize=8, color=MUTED, loc="left")


def vit_panels(fig, cells, image, rows, grid, clip, prefix):
    """rows: [prefix, tokens] (CLS, registers ...); maps over the patch columns only."""
    names = ["CLS"] + [f"register {i}" for i in range(1, prefix)]
    for ax, name, row in zip(cells, names, rows):
        patches = row[prefix:]
        draw_heat(ax, image, patches, grid, clip, name, heat_note(patches, float(patches.sum())))


def figure_current(record, clip, path, header):
    prefix = record["student"].shape[1]
    fig = plt.figure(figsize=(26, 12.6), facecolor=vpb.SURFACE)
    grid = GridSpec(3, prefix + 1, figure=fig, left=0.015, right=0.995, top=0.865, bottom=0.03, hspace=0.32,
                    wspace=0.04)
    fig.text(0.015, 0.975, f"{header} · current-frame registers -> current-frame patches (DINOv3 self-attention)",
             fontsize=15, fontweight="bold", color=INK, va="top")
    fig.text(0.015, 0.945, "Rows of the CLS and the 4 storage (register) tokens over the patch tokens, 16 heads "
             "averaged. 'on patches' = share of the row's attention on patches (the rest goes to CLS/registers); "
             "top1% = share of that patch attention held by the top 1% patches; H = entropy / log(#patches) "
             "(1 = uniform).", fontsize=9.5, color=MUTED, va="top")
    image = record["image"]
    layers = record["student"].shape[0]
    rows = [("Current-frame encoder (A28 DINOv3-L + merged Q/V LoRA), 1152x672 -> "
             f"{record['student_grid'][0]}x{record['student_grid'][1]} patches, last layer "
             "(A28 passes only its patches to Action-DiT)", record["student"][-1], record["student_grid"]),
            ("EMA teacher (produces the register targets) on the same frame, squashed to 384x384 -> "
             f"{record['teacher_grid'][0]}x{record['teacher_grid'][1]} patches, last layer",
             record["teacher"][-1, 0], record["teacher_grid"])]
    for r, (label, maps, patch_grid) in enumerate(rows):
        ax = fig.add_subplot(grid[r, 0])
        ax.imshow(image)
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title("current front camera" if r == 0 else "(heat maps stretched back to the full frame)",
                     fontsize=10, color=INK, loc="left", pad=4)
        cells = [fig.add_subplot(grid[r, c]) for c in range(1, prefix + 1)]
        vit_panels(fig, cells, image, maps, patch_grid, clip, prefix)
        cells[0].text(0, 1.2, label, transform=cells[0].transAxes, fontsize=10.5, fontweight="bold", color=INK)
    picks = np.linspace(layers // 6, layers, prefix + 1).round().astype(int)
    fig.text(0.015, grid[2, 0].get_position(fig).y1 + 0.02,
             "EMA teacher on the current frame: mean of the 4 registers, by layer (1-based)", fontsize=10.5,
             fontweight="bold", color=INK)
    teacher = record["teacher"][:, 0]  # [L, prefix, tokens]
    for c, layer in enumerate(picks):
        ax = fig.add_subplot(grid[2, c])
        patches = teacher[layer - 1, 1:, prefix:].mean(0)
        share = float(teacher[layer - 1, 1:, prefix:].sum(-1).mean())
        draw_heat(ax, image, patches, record["teacher_grid"], clip, f"layer {layer}", heat_note(patches, share))
    add_colorbar(fig, [0.83, 0.905, 0.15, 0.012], clip)
    fig.savefig(path, dpi=FIGURE_DPI, facecolor=fig.get_facecolor())
    plt.close(fig)


def figure_dit(record, clip, path, header):
    actions, frames, slots = record["actions"], record["frames"], record["slots"]
    cross = record["cross_selected"]  # [layers, T, patches]
    layers = cross.shape[0]
    registers = cross[:, actions:].reshape(layers, frames, slots, -1)
    image, sgrid = record["image"], record["student_grid"]
    fig = plt.figure(figsize=(28, 15.6), facecolor=vpb.SURFACE)
    grid = GridSpec(4, frames, figure=fig, left=0.012, right=0.995, top=0.875, bottom=0.025, hspace=0.42, wspace=0.04)
    fig.text(0.012, 0.98, f"{header} · Action-DiT: predicted future registers -> current-frame patches "
             "(cross-attention)", fontsize=15, fontweight="bold", color=INK, va="top")
    fig.text(0.012, 0.952, f"Proposal #{record['selected']} (the scorer's pick), last of {record['steps']} Euler "
             f"steps; queries = register tokens after norm3, keys = the {np.prod(sgrid)} current patch tokens "
             "(scene_projection + norm_k), 24 heads averaged, rows 2-4 also averaged over the 30 blocks unless split "
             "by layer. Same statistics as figure 1 (cross-attention keys are patches only).",
             fontsize=9.5, color=MUTED, va="top")
    # Row 1: the targets - teacher registers on the real logged future frames.
    prefix = record["teacher"].shape[2]
    teacher_last = record["teacher"][-1]  # [9, prefix, tokens]
    for f in range(frames):
        ax = fig.add_subplot(grid[0, f])
        patches = teacher_last[f + 1, 1:, prefix:].mean(0)
        frame = record["future"][f].astype(np.float32) / 255.
        draw_heat(ax, frame, patches, record["teacher_grid"], clip, f"logged future {FRAME_TIMES[f]}",
                  heat_note(patches))
    fig.text(0.012, grid[0, 0].get_position(fig).y1 + 0.03, "Targets: the EMA teacher's 4 registers (mean, last "
             "layer) on the real logged future front frames - what each future register summarises",
             fontsize=10.5, fontweight="bold", color=INK)
    # Row 2: per future frame.
    for f in range(frames):
        ax = fig.add_subplot(grid[1, f])
        patches = registers[:, f].mean((0, 1))
        draw_heat(ax, image, patches, sgrid, clip, f"registers of {FRAME_TIMES[f]}", heat_note(patches))
    fig.text(0.012, grid[1, 0].get_position(fig).y1 + 0.03, "Predicted registers of each future frame (mean of its "
             "4 slots, 30 blocks) attending to the CURRENT frame", fontsize=10.5, fontweight="bold", color=INK)
    # Row 3: per slot, all registers, action tokens.
    panels = [(f"register slot {s + 1} (8 frames)", registers[:, :, s].mean((0, 1))) for s in range(slots)]
    panels += [("all 32 registers", registers.mean((0, 1, 2))), ("8 action tokens (for contrast)",
                                                               cross[:, :actions].mean((0, 1)))]
    for c, (title, patches) in enumerate(panels):
        draw_heat(fig.add_subplot(grid[2, c]), image, patches, sgrid, clip, title, heat_note(patches))
    text = fig.add_subplot(grid[2, len(panels):])
    text.axis("off")
    text.text(0, 0.95, scene_summary(record), fontsize=9.5, color=INK, va="top", family="monospace")
    fig.text(0.012, grid[2, 0].get_position(fig).y1 + 0.03, "By register slot (the 4 native DINOv3 registers), "
             "all registers, and the action tokens", fontsize=10.5, fontweight="bold", color=INK)
    # Row 4: by layer.
    picks = np.linspace(1, layers, frames).round().astype(int)
    for c, layer in enumerate(picks):
        patches = registers[layer - 1].mean((0, 1))
        stats = record["blocks"][layer - 1]
        draw_heat(fig.add_subplot(grid[3, c]), image, patches, sgrid, clip, f"block {layer} / {layers}",
                  f"{heat_note(patches)} · TV prop {stats['tv_proposals']:.3f} · TV frame {stats['tv_frames']:.3f}")
    fig.text(0.012, grid[3, 0].get_position(fig).y1 + 0.03, "All 32 registers by block (1-based); TV prop / TV "
             "frame = median share of attention that moves between two proposals' / two future frames' maps",
             fontsize=10.5, fontweight="bold", color=INK)
    add_colorbar(fig, [0.83, 0.915, 0.15, 0.01], clip)
    fig.savefig(path, dpi=FIGURE_DPI, facecolor=fig.get_facecolor())
    plt.close(fig)


ARRAY_META = ("token", "selected", "actions", "frames", "slots", "student_grid", "teacher_grid", "steps")


def save_arrays(path, record):
    """What the figures need, so --reuse can redraw them without the model: images as uint8, maps as float16."""
    np.savez_compressed(
        path, image=np.round(record["image"] * 255).astype(np.uint8), future=np.stack(record["future"]),
        student=record["student"].half().numpy(), teacher=record["teacher"].half().numpy(),
        cross_selected=record["cross_selected"].half().numpy(), proposals=record["proposals"],
        pdm_score=record["pdm_score"], meta=np.array(json.dumps({key: record[key] for key in ARRAY_META})))


def load_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        record = json.loads(str(data["meta"]))
        record.update(image=data["image"].astype(np.float32) / 255, future=list(data["future"]),
                      proposals=data["proposals"], pdm_score=data["pdm_score"],
                      **{key: torch.from_numpy(data[key].astype(np.float32))
                         for key in ("student", "teacher", "cross_selected")})
    record["student_grid"], record["teacher_grid"] = tuple(record["student_grid"]), tuple(record["teacher_grid"])
    return record


def draw_figures(record, output_dir, figures, clip):
    s = record["stats"]
    header = (f"A28 (navtest 94.04) · {s['token']} · output PDMS {s['selected_pdms']:.3f} "
              f"(eval CSV {s['eval_csv_pdms']:.3f})")
    figure_current(record, clip, output_dir / figures[0], header)
    figure_dit(record, clip, output_dir / figures[1], header)


def correlation(a, b):
    a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-12)


def scene_summary(record):
    s = record["stats"]
    return "\n".join([
        f"output PDMS {s['selected_pdms']:.3f} (eval CSV {s['eval_csv_pdms']:.3f})",
        f"best of 64  {s['best_of_64']:.3f}",
        "",
        "30-block register maps, median over pairs:",
        "                    Pearson r   TV",
        f"  64 proposals       {s['r_proposals']:.4f}   {s['tv_proposals']:.4f}",
        f"  8 future frames    {s['r_frames']:.4f}   {s['tv_frames']:.4f}",
        f"  4 register slots   {s['r_slots']:.4f}   {s['tv_slots']:.4f}",
        f"  registers/actions  {s['r_register_action']:.4f}   {s['tv_register_action']:.4f}",
        "TV = share of attention that moves",
        "(0 = identical maps, 1 = disjoint)",
    ])


# ----------------------------------------------------------------------------- main

def redraw(run, clip):
    """Re-render a run's figures in place from its saved arrays and summary.json: no model, no data loading."""
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    for row in summary["scenes"]:
        record = load_arrays(run / row["arrays"])
        record.update(stats=row, blocks=row["blocks"])
        draw_figures(record, run, row["figures"], clip)
        print(f"redrew {row['token']}", flush=True)
    summary["clip_percentile"] = clip
    (run / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown(run, summary["scenes"])
    write_index(run, summary["scenes"])


def main():
    args = parse_args()
    if args.reuse:
        redraw(args.reuse, args.clip_percentile)
        return
    from hydra.utils import instantiate

    from navsim.agents.drivoR.proposal_analysis import compose_eval_config

    config_path = args.eval_dir / "code/hydra/config.yaml"
    protocol = json.loads((args.eval_dir / "seed_protocol.json").read_text())
    eval_scores = vpb.read_eval_scores(args.eval_dir)
    cache_paths = MetricCacheLoader(args.metric_cache).metric_cache_paths
    tokens = [t for t in args.tokens if t in cache_paths]
    if args.num_random:
        rng = random.Random(args.seed)
        tokens += rng.sample(sorted(set(cache_paths) - set(tokens)), args.num_random)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = load_agent_from_config(config_path, device)
    cfg = compose_eval_config()
    simulator, scorer = instantiate(cfg.simulator), instantiate(cfg.scorer)
    os.environ["NAVSIM_OSS_SENSOR_BLOBS_PATH"] = SPLITS["test"]["oss"]
    loader = make_scene_loader("test", [log_of(cache_paths, t) for t in tokens], tokens, agent.get_sensor_config())
    sensor_blobs = Path(os.environ["OPENSCENE_DATA_ROOT"]) / "sensor_blobs" / SPLITS["test"]["data_split"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, token in enumerate(tokens):
        features, raw, future, log_name = scene_inputs(loader, agent, token, sensor_blobs)
        record = analyse_scene(agent, features, raw, future, token, int(protocol["base_seed"]), device)
        scores = score_trajectories(token, record["proposals"], cache_paths, simulator, scorer)
        mean_block = {key: value for key, value in record["blocks"][-1].items() if key != "block"}
        record["stats"] = dict(token=token, log=log_name, selected=record["selected"],
                               selected_pdms=float(scores[record["selected"]]), best_of_64=float(np.nanmax(scores)),
                               eval_csv_pdms=float(eval_scores.get(token, np.nan)), **mean_block)
        # <split>/<n>_<group>_<token>.png with an index.html, the layout build_viz_gallery.py reads.
        figures = [str(Path("test") / f"{index:02d}_{group}_{token}.png")
                   for group in ("current_registers", "dit_registers")]
        arrays = Path("test") / f"{index:02d}_{token}.npz"
        (args.output_dir / "test").mkdir(exist_ok=True)
        draw_figures(record, args.output_dir, figures, args.clip_percentile)
        save_arrays(args.output_dir / arrays, record)
        stats = record["stats"]
        stats["figures"], stats["arrays"] = figures, str(arrays)
        stats.update(cross_attention_stats(record))
        stats["attention_checks"] = record["checks"]
        stats["blocks"] = record["blocks"]
        rows.append(stats)
        print(f"[{index + 1}/{len(tokens)}] {token}: output {stats['selected_pdms']:.3f} / CSV "
              f"{stats['eval_csv_pdms']:.3f}; 30-block register maps, median TV across proposals "
              f"{stats['tv_proposals']:.4f}, across frames {stats['tv_frames']:.4f}", flush=True)
    (args.output_dir / "summary.json").write_text(json.dumps(
        {"eval_dir": str(args.eval_dir), "checkpoint": protocol["checkpoint"], "config": str(config_path),
         "seed_protocol": protocol, "clip_percentile": args.clip_percentile, "scenes": rows}, indent=2),
        encoding="utf-8")
    write_markdown(args.output_dir, rows)
    write_index(args.output_dir, rows)


def write_index(output_dir, rows):
    """index.html in the <section><p>caption</p><a href=png> layout that build_viz_gallery.py reads."""
    import html

    sections = []
    for r in rows:
        head = f"{r['token']} · 输出 PDMS {r['selected_pdms']:.3f}（评测 CSV {r['eval_csv_pdms']:.3f}）"
        captions = (f"{head} · 当前帧 register → 当前帧 patch（DINOv3 自注意力：A28 当前帧编码器、EMA 教师、教师逐层）",
                    f"{head} · Action-DiT 未来 register → 当前帧 patch（cross-attention，选中候选，最后一步）· "
                    f"30 层平均图：候选间 TV {r['tv_proposals']:.4f}、未来帧间 TV {r['tv_frames']:.4f}、"
                    f"与 action token 间 TV {r['tv_register_action']:.3f}")
        for caption, figure in zip(captions, r["figures"]):
            sections.append(f'<section><p>{html.escape(caption)}</p><a href="{html.escape(figure)}">'
                            f'<img src="{html.escape(figure)}" style="max-width:100%"></a></section>')
    (output_dir / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>A28 register attention</title>"
        "<h1>A28 register 注意力热力图</h1><p><a href='summary.md'>summary.md</a></p>\n" + "\n".join(sections) + "\n",
        encoding="utf-8")


def cross_attention_stats(record):
    """Scene-level numbers for the summary: entropy / top-1% share of the selected proposal's maps."""
    actions = record["actions"]
    cross = record["cross_selected"]
    registers = cross[:, actions:].mean((0, 1))
    action = cross[:, :actions].mean((0, 1))
    student = record["student"][-1]
    prefix = student.shape[0]
    out = {}
    for name, weights in (("dit_register", registers), ("dit_action", action)):
        out[f"{name}_entropy"], out[f"{name}_top1pct"] = map_stats(weights)
    out["dit_register_vs_action_r"] = float(correlation(registers[None].double(), action[None].double())[0])
    out["student_register_patch_share"] = float(student[1:, prefix:].sum(-1).mean())
    out["teacher_register_patch_share"] = float(record["teacher"][-1, 0, 1:, prefix:].sum(-1).mean())
    out["student_register_entropy"] = float(np.mean([map_stats(r[prefix:])[0] for r in student[1:]]))
    out["teacher_register_entropy"] = float(np.mean([map_stats(r[prefix:])[0] for r in record["teacher"][-1, 0, 1:]]))
    return out


def write_markdown(output_dir, rows):
    lines = ["# A28 register 注意力热力图", "",
             "A28 = navtrain 再次复现（navtest 94.0420）。每个场景两张图：`test/*_current_registers_*.png` 是当前帧 DINOv3 里 "
             "CLS 和 4 个 register 对当前帧 patch 的自注意力；`test/*_dit_registers_*.png` 是 Action-DiT 里 32 个未来 "
             "register（8 帧 × 4）对当前帧 3024 个 patch 的 cross-attention（打分器选中的候选，10 步 Euler 的最后一步）。"
             "按评测的固定逐场景 seed（base 2，FP32）重跑，输出 PDMS 应与评测 CSV 一致。", "",
             "H = 归一化熵（1 = 完全均匀），top1% = 注意力最高的 1% patch 占的权重。"
             "TV = 两张注意力图之间要挪动的注意力占比（0 = 完全相同，1 = 完全不重叠），r = Pearson 相关。", "",
             "## 每个场景（DiT 一列为 30 个 block 平均后的图）", "",
             "| 场景 | 输出 PDMS | CSV | 64 条最优 | 当前帧 register 注意力在 patch 上的占比（编码器 / 教师） "
             "| 当前帧 register H（编码器 / 教师） | DiT register H | DiT action H | 不同候选间 TV | 不同未来帧间 TV "
             "| +0.5 s 与 +4.0 s 间 TV | 不同 slot 间 TV | register 与 action 间 TV（r） |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(
            f"| {r['token']} | {r['selected_pdms']:.3f} | {r['eval_csv_pdms']:.3f} | {r['best_of_64']:.3f} | "
            f"{100 * r['student_register_patch_share']:.0f}% / {100 * r['teacher_register_patch_share']:.0f}% | "
            f"{r['student_register_entropy']:.2f} / {r['teacher_register_entropy']:.2f} | "
            f"{r['dit_register_entropy']:.2f} | {r['dit_action_entropy']:.2f} | {r['tv_proposals']:.4f} | "
            f"{r['tv_frames']:.4f} | {r['tv_first_last_frame']:.4f} | {r['tv_slots']:.4f} | "
            f"{r['tv_register_action']:.3f} ({r['r_register_action']:+.2f}) |")
    lines += ["", f"## 逐个 DiT block（{len(rows)} 个场景的平均；选中候选的 32 个 register）", "",
              "| block | H | top1% | 不同候选间 TV | 不同候选间 r | 不同未来帧间 TV | +0.5 s 与 +4.0 s 间 TV "
              "| 不同 slot 间 TV | register 与 action 间 TV | register 与 action 间 r |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for i, block in enumerate(rows[0]["blocks"]):
        mean = {key: float(np.mean([r["blocks"][i][key] for r in rows])) for key in block if key != "block"}
        lines.append(
            f"| {block['block']} | {mean['entropy']:.3f} | {100 * mean['top1pct']:.1f}% | {mean['tv_proposals']:.4f} | "
            f"{mean['r_proposals']:.4f} | {mean['tv_frames']:.4f} | {mean['tv_first_last_frame']:.4f} | "
            f"{mean['tv_slots']:.4f} | {mean['tv_register_action']:.3f} | {mean['r_register_action']:+.3f} |")
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
