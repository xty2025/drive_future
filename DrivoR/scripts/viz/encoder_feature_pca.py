#!/usr/bin/env python3
"""REPA-E-style PCA maps of the current-frame visual encoders, with the official and the trained weights.

Frames: by default every current-frame CAM_F0 JPEG of the trajectory-BEV run (208 navtest scenes, 26 mined categories,
8 per category), resized like DrivoR's feature builder to 1152x672 and ImageNet-normalised. For each encoder take its
final spatial feature grid -- the tokens A28's neck reads --, fit ONE PCA per column over all frames (so a colour means
the same feature direction on every page), and show the top-3 components as RGB at the encoder's own grid resolution.

Columns, all at A28's 1152x672 current-frame input:
  DINOv3-L/16  final normed patch tokens  42x72x1024  official | + LoRA trained in A28 | in the frozen-SAM3-target run |
                                                      in the frozen-VAE-target run (A28 recipe, only the target differs)
  SAM3 trunk   final trunk grid           48x82x1024  official | + LoRA trained in gapfill_a28_sam3_both_ema_patch4
  Wan2.2 VAE   posterior-mean latent      42x72x48    frozen: the VAE inside vae_patch4's checkpoint is checked to be
                                                      bit-identical to the official weights
Figures (an overview of 8 hand-picked frames, and one page per category):
  encoders_feature_pca      official vs trained: DINOv3 | SAM3 | VAE
  dinov3_by_future_target   the same DINOv3 student after training with the three future targets
  token_change              per-token 1 - cos(official, trained), viridis over the photo

Each column's PCA is fitted on its inlier tokens. SAM3's trunk has ~1-2% high-norm artefact tokens (norm > 2x the column
median, cf. "Vision Transformers Need Registers"); fitted with them, its first component (40% of the variance) only
says "outlier or not". They are drawn black, left out of the fit and of the headline similarity numbers (which are also
reported over all tokens). A trained column's 3 components are matched in order and sign to its official column
(Hungarian on |correlation| over the same tokens), so equal colours mean the same direction where the structure is
shared. All statistics are exact float64 accumulations over every token, computed on the GPU in chunks of frames.

usage: bash scripts/viz/run_encoder_feature_pca.sh [--output-dir DIR] [--per-category N] [--images JPG ...]
"""
import argparse
import csv
import gc
import html
import json
import multiprocessing as mp
import os
import re
import textwrap
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from PIL import Image
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
KE = ROOT / "exp/action_dit_method17_gapfill/ke"
BEV_RUN = ROOT / "exp/viz/a28_trajectory_bev_20261115_121540"
FRONT = BEV_RUN / "d_front_camera_current/panels"
IMAGE_SIZE = (1152, 672)  # W,H: A28's current-frame input
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
SURFACE, INK, INK2, MUTED, LINE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#c3c2b7"
CHECKPOINT_PREFIX = "agent._drivor_model.image_backbone."
VAE_TEACHER_PREFIX = "agent._drivor_model.ema_teacher.encoder."  # the frozen VAE target inside vae_patch4's checkpoint
OUTLIER_FACTOR = 2.0  # high-norm token: norm > 2x the column's median token norm
OUTLIER_RGB = (0., 0., 0.)  # PCA maps: black, and excluded from the fit
OUTLIER_GREY = np.array([0x89, 0x87, 0x81]) / 255  # change maps: grey block, not compared
WASH_ALPHA = (.18, .9)  # heat-map wash opacity at 0 and at the top of the scale (the user's heat-map style)
BATCH, CHUNK = 4, 8  # frames per encoder forward / per GPU chunk of the float64 statistics
TILE_PX = (576, 336)  # montage tile = 8 px per DINOv3/VAE grid cell (42x72), 2.88 in at 200 dpi

RUNS = {
    "a28": dict(name="gapfill_a28_repeat", run="gapfill_a28_repeat_seed2_20261106_123415",
                target="DINOv3 registers (EMA teacher)"),
    "sam3_both_ema": dict(name="gapfill_a28_sam3_both_ema_patch4",
                          run="gapfill_a28_sam3_both_ema_patch4_seed2_20261107_203537",
                          target="SAM3 patches (EMA teacher)"),
    "sam3_patch4": dict(name="gapfill_a28_sam3_patch4", run="gapfill_a28_sam3_patch4_seed2_20261106_123415",
                        target="frozen SAM3 patches"),
    "vae_patch4": dict(name="gapfill_a28_vae_patch4", run="gapfill_a28_vae_patch4_seed2_20261105_083126",
                       target="frozen Wan2.2 VAE latents"),
}
OFFICIAL_OF = {"a28": "dinov3_official", "sam3_patch4": "dinov3_official", "vae_patch4": "dinov3_official",
               "sam3_both_ema": "sam3_official"}
DINO_COLUMNS = ["dinov3_official", "a28", "sam3_patch4", "vae_patch4"]
PCA_STEMS = dict(dinov3_official="dinov3_official", a28="dinov3_trained_a28",
                 sam3_patch4="dinov3_trained_sam3_target_run", vae_patch4="dinov3_trained_vae_target_run",
                 sam3_official="sam3_official", sam3_both_ema="sam3_trained_sam3_both_ema",
                 vae_official="wan22_vae_frozen")
CHANGE_STEMS = dict(a28="change_dinov3_a28", sam3_patch4="change_dinov3_sam3_target_run",
                    vae_patch4="change_dinov3_vae_target_run", sam3_both_ema="change_sam3_both_ema")
# The trajectory-BEV run's mining categories, in its order (rules in its README).
CATEGORIES = {
    "left_turn": "Left turn", "right_turn": "Right turn", "u_turn_sharp": "U-turn / sharp turn",
    "straight_low_speed": "Straight, low speed", "straight_high_speed": "Straight, high speed",
    "lane_change_left": "Lane change left", "lane_change_right": "Lane change right",
    "intersection_traffic_light": "Intersection with traffic light",
    "intersection_no_traffic_light": "Intersection without traffic light",
    "start_from_standstill": "Start from standstill", "stopping": "Stopping", "waiting_creeping": "Waiting / creeping",
    "stop_and_go": "Stop-and-go", "following_lead_vehicle": "Following a lead vehicle",
    "vru_near_path": "Pedestrians / cyclists near the path", "dense_traffic": "Dense traffic",
    "construction_static": "Construction / static obstacles", "parking_lot": "Parking lot",
    "cut_in_merge": "Cut-in / merge", "complex_turn_with_vru": "Turn with pedestrians / cyclists",
    "complex_unprotected_left": "Unprotected left turn", "complex_dense_intersection": "Dense intersection",
    "fail_collision": "A28 failure: at-fault collision", "fail_drivable_area": "A28 failure: leaves drivable area",
    "fail_ttc": "A28 failure: time-to-collision", "fail_low_progress": "A28 failure: low ego progress",
}
OVERVIEW = [  # (category/stem, row label): 8 diverse frames for the headline figures
    ("complex_unprotected_left/02_79e011726ebe5aa0", "unprotected left, pedestrian"),
    ("intersection_traffic_light/01_dc8554c53a2a5afc", "signalised crossing"),
    ("following_lead_vehicle/01_6c84b52f0d155cac", "following a lead car"),
    ("dense_traffic/02_f04d33e677745e8e", "dense traffic"),
    ("construction_static/02_21b36975c4f75e9a", "trucks / static obstacles"),
    ("complex_turn_with_vru/01_fa7793ced9cc559e", "turn with pedestrians"),
    ("straight_high_speed/01_46ee8e2727455a9f", "straight, high speed"),
    ("fail_drivable_area/02_e1209ca7050c5033", "rain on the lens"),
]
G = {}  # what the forked render workers read: frames, PCA maps, change maps, figure layouts


def caller_path(path):
    caller = Path(os.environ.get("DRIVOR_CALLER_CWD", os.getcwd()))
    return path if path.is_absolute() else (caller / path).resolve()


def run_info(key):
    spec = RUNS[key]
    eval_dir = KE / f"eval_navtest_drivoR_{spec['name']}" / spec["run"]
    pdms = re.search(r"PDMS=([0-9.]+)", (eval_dir / "pdms_summary.txt").read_text())
    return dict(spec, eval_dir=eval_dir, config=eval_dir / "code/hydra/config.yaml",
                checkpoint=json.loads((eval_dir / "seed_protocol.json").read_text())["checkpoint"],
                pdms=float(pdms.group(1)) if pdms else None)


def backbone_config(info):
    agent = OmegaConf.load(info["config"]).agent.config
    if tuple(agent.image_size) != IMAGE_SIZE:
        raise ValueError(f"{info['name']}: image_size {list(agent.image_size)} != {list(IMAGE_SIZE)}")
    return agent.image_backbone


def build_encoder(backbone):
    if backbone.family == "dinov3":
        from navsim.agents.drivoR_action_dit.dinov3_image_encoder import DinoV3ImageEncoder as Encoder
    elif backbone.family == "sam3":
        from navsim.agents.drivoR_action_dit.sam_image_encoder import SamImageEncoder as Encoder
    else:
        raise ValueError(f"unsupported family {backbone.family}")
    # One camera, no scene queries: the native patch grid, exactly as A28 builds it (neck unused here).
    return Encoder(backbone, IMAGE_SIZE, 256, 1, 0, "native_patches").eval()


def lora_b(encoder):
    return [p for n, p in encoder.named_parameters() if n.endswith(("q_b.weight", "v_b.weight"))]


def load_state(checkpoint):
    return torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)["state_dict"]


def load_trained(encoder, checkpoint):
    state = {k[len(CHECKPOINT_PREFIX):]: v for k, v in load_state(checkpoint).items()
             if k.startswith(CHECKPOINT_PREFIX)}
    encoder.load_state_dict(state, strict=True)
    return len(state)


@torch.no_grad()
def dinov3_grid(encoder, x):
    """A28's DinoV3ImageEncoder.forward up to the neck, without GridMask: final normed patch tokens."""
    model = encoder.model
    tokens, (grid_h, grid_w) = model.prepare_tokens_with_masks(x)
    rope = model.rope_embed(H=grid_h, W=grid_w)
    for block in model.blocks:
        tokens = block(tokens, rope)
    tokens = model.norm(tokens)[:, encoder.num_prefix_tokens:]
    return tokens.reshape(x.shape[0], grid_h, grid_w, -1)


@torch.no_grad()
def sam3_grid(encoder, x):
    """SamImageEncoder.forward up to the neck, without GridMask: SAM3's (RGB-0.5)/0.5 input, final trunk grid."""
    from navsim.agents.drivoR_action_dit.sam_image_encoder import sam_native_patches
    flat_input = (x * encoder.input_std + encoder.input_mean - .5) / .5
    return sam_native_patches(encoder.model, flat_input, "sam3").permute(0, 2, 3, 1)


@torch.no_grad()
def vae_grid(vae, x):
    """WanVaeImageEncoder.forward up to the neck: Wan's [-1,1] pixels, deterministic scaled posterior mean."""
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    video = ((x * std + mean) * 2 - 1).unsqueeze(2)
    latent = vae.single_encode(video, x.device)
    return latent[:, :, 0].permute(0, 2, 3, 1).float()


def to_input(shown):
    """DrivoR's feature builder after the PIL resize: /255, ImageNet normalisation, CHW."""
    return torch.from_numpy((shown.astype(np.float32) / 255 - MEAN) / STD).permute(2, 0, 1)


def features(fn, module, shown, device, batch=BATCH):
    out = []
    for i in range(0, len(shown), batch):
        x = torch.stack([to_input(s) for s in shown[i:i + batch]]).to(device)
        out.extend(fn(module, x).float().cpu().clone())
    return out


# ---------------------------------------------------------------- statistics (exact, float64, chunks of frames)
def gpu_chunks(grids, *masks):
    """Consecutive chunks of CHUNK frames as flat float64 GPU tensors [n, C], with the matching slices of `masks`."""
    start = 0
    for i in range(0, len(grids), CHUNK):
        x = torch.cat([g.reshape(-1, g.shape[-1]) for g in grids[i:i + CHUNK]]).to("cuda", torch.float64)
        yield (x, *[torch.from_numpy(m[start:start + len(x)]).to("cuda") for m in masks])
        start += len(x)


def split(values, grids):
    out, start = [], 0
    for g in grids:
        h, w = g.shape[:2]
        out.append(values[start:start + h * w].reshape(h, w, *values.shape[1:]))
        start += h * w
    return out


def norm_stats(grids):
    """High-norm tokens (norm > OUTLIER_FACTOR x the column median) and the norm/median distribution behind the cut."""
    norms = torch.cat([x.norm(dim=1) for (x,) in gpu_chunks(grids)])
    ratio = (norms / norms.median()).cpu().numpy()
    outlier = ratio > OUTLIER_FACTOR
    q = [.5, .9, .97, .98, .99, .999]
    return outlier, dict(high_norm_fraction=float(outlier.mean()), high_norm_tokens=int(outlier.sum()),
                         median_norm=float(norms.median()),
                         norm_over_median_quantiles=dict(zip(map(str, q), np.quantile(ratio, q).round(3).tolist())),
                         fraction_between_1_5x_and_2_5x=float(((ratio > 1.5) & (ratio < 2.5)).mean()))


def kept_mean(grids, keep):
    n, total = 0, 0
    for x, k in gpu_chunks(grids, keep):
        total = total + x[k].sum(0)
        n += int(k.sum())
    return total / n


def pca(grids, outlier, reference=None):
    """Top-3 PCA fitted on the inlier tokens of one column -> per-frame [h,w,3] in [0,1] (outliers black), the raw
    scores of every token, and the explained variance of the inlier covariance. With `reference` = (scores, outlier)
    of the official column on the same tokens, the components are matched in order and sign to it on the tokens that
    are inliers in both; otherwise each component's sign makes its largest-|loading| channel positive."""
    mean = kept_mean(grids, ~outlier)
    n, second = 0, 0
    for x, k in gpu_chunks(grids, ~outlier):
        xc = x[k] - mean
        second = second + xc.T @ xc
        n += len(xc)
    values, vectors = torch.linalg.eigh(second / n)
    order = torch.argsort(values, descending=True)
    values, vectors = values[order], vectors[:, order]
    top = vectors[:, :3]
    explained = (values[:3] / values.sum()).tolist()
    scores = np.concatenate([((x - mean) @ top).cpu().numpy() for (x,) in gpu_chunks(grids)])
    if reference is None:
        top = top.cpu().numpy()
        scores = scores * np.sign(top[np.abs(top).argmax(0), np.arange(3)])
    else:
        ref_scores, ref_outlier = reference
        both = ~outlier & ~ref_outlier
        corr = np.corrcoef(scores[both].T, ref_scores[both].T)[:3, 3:]
        rows, cols = linear_sum_assignment(-np.abs(corr))
        matched = np.zeros_like(scores)
        for r, c in zip(rows, cols):
            matched[:, c] = scores[:, r] * np.sign(corr[r, c])
        explained = [explained[r] for r, _ in sorted(zip(rows, cols), key=lambda rc: rc[1])]
        scores = matched
    lo, hi = np.percentile(scores[~outlier], [1, 99], axis=0)
    rgb = np.clip((scores - lo) / np.maximum(hi - lo, 1e-12), 0, 1)
    rgb[outlier] = OUTLIER_RGB
    return split(rgb.astype(np.float32), grids), scores, explained


def pair_stats(a, b, keep, with_change=False):
    """Linear CKA and mean centred token cosine between two columns on the same tokens, over the tokens kept (inliers
    in both columns; the headline) and over all tokens, each centred over the tokens used. With `with_change` also
    the per-token change 1 - cos (kept-centred, NaN where not kept)."""
    variants = {"kept": keep} if keep.all() else {"kept": keep, "all": np.ones_like(keep)}
    out, means = {}, {}
    for name, mask in variants.items():
        mx, my = kept_mean(a, mask), kept_mean(b, mask)
        xx = yy = yx = 0
        for (x, k), (y,) in zip(gpu_chunks(a, mask), gpu_chunks(b)):
            xc, yc = x[k] - mx, y[k] - my
            xx, yy, yx = xx + xc.T @ xc, yy + yc.T @ yc, yx + yc.T @ xc
        out[name] = (torch.linalg.norm(yx) ** 2 / (torch.linalg.norm(xx) * torch.linalg.norm(yy))).item()
        means[name] = mx, my
    cosine, change = {name: [0., 0] for name in variants}, []
    for (x, k), (y,) in zip(gpu_chunks(a, keep), gpu_chunks(b)):
        for name in variants:
            mx, my = means[name]
            c = F.cosine_similarity(x - mx, y - my, dim=1)
            if name == "kept":
                if with_change:
                    change.append(torch.where(k, 1 - c, torch.nan).cpu().numpy())
                c = c[k]
            cosine[name][0] += float(c.sum())
            cosine[name][1] += len(c)
    result = dict(linear_cka=out["kept"], mean_centred_token_cosine=cosine["kept"][0] / cosine["kept"][1],
                  tokens_compared=int(keep.sum()),
                  linear_cka_all_tokens=out.get("all", out["kept"]),
                  mean_centred_token_cosine_all_tokens=(cosine["all"][0] / cosine["all"][1]) if "all" in cosine
                  else cosine["kept"][0] / cosine["kept"][1])
    return result, (split(np.concatenate(change), a) if with_change else None)


def position_share(grids, outlier):
    """One-way ANOVA R^2 with the patch position as the factor: the share of a column's (inlier) variance that is the
    per-position mean over all frames. By chance alone it would be about (positions-1)/(tokens-1)."""
    h, w, c = grids[0].shape
    mean = kept_mean(grids, ~outlier)
    sums = torch.zeros(h * w, c, dtype=torch.float64, device="cuda")
    counts = torch.zeros(h * w, dtype=torch.float64, device="cuda")
    total = 0.
    for x, k in gpu_chunks(grids, ~outlier):
        xc = ((x - mean) * k[:, None]).reshape(-1, h * w, c)
        sums += xc.sum(0)
        counts += k.reshape(-1, h * w).sum(0)
        total += float((xc ** 2).sum())
    between = float((sums.norm(dim=1) ** 2 / counts.clamp(min=1)).sum())
    return dict(position_share=between / total,
                position_share_by_chance=(int((counts > 0).sum()) - 1) / (int(counts.sum()) - 1))


def seams(grids, outlier):
    """Mean feature jump between neighbouring columns (and rows) over all frames, as a ratio to the median jump: a
    window-attention boundary shows up as a column/row whose jump stands out. Top 3 of each."""
    h, w, c = grids[0].shape
    keep = split(~outlier, grids)
    col, col_n = torch.zeros(w - 1, dtype=torch.float64), torch.zeros(w - 1, dtype=torch.float64)
    row, row_n = torch.zeros(h - 1, dtype=torch.float64), torch.zeros(h - 1, dtype=torch.float64)
    for g, k in zip(grids, keep):
        x, k = g.to("cuda", torch.float64), torch.from_numpy(k).to("cuda")
        both = (k[:, 1:] & k[:, :-1]).double()
        col += ((x[:, 1:] - x[:, :-1]).norm(dim=-1) * both).sum(0).cpu()
        col_n += both.sum(0).cpu()
        both = (k[1:] & k[:-1]).double()
        row += ((x[1:] - x[:-1]).norm(dim=-1) * both).sum(1).cpu()
        row_n += both.sum(1).cpu()

    def top(jump):
        ratio = (jump / jump.median()).numpy()
        best = np.argsort(-ratio)[:3]
        return [[int(i) + 1, round(float(ratio[i]), 3)] for i in best]  # boundary before column/row index i+1

    return dict(column_jump_top3=top(col / col_n.clamp(min=1)), row_jump_top3=top(row / row_n.clamp(min=1)))


# ---------------------------------------------------------------- rendering
def change_overlay(image, values, vmax):
    """The photo (H,W,3 in 0..1) under one viridis block per token (nearest, no smoothing), colour linear 0 -> vmax;
    the wash opacity grows from 0.18 to 0.9 with value^2. NaN tokens (high-norm, not compared) are grey blocks."""
    import matplotlib
    h, w = image.shape[:2]
    gh, gw = values.shape
    v = values[np.arange(h) * gh // h][:, np.arange(w) * gw // w]
    missing = np.isnan(v)
    level = np.clip(np.nan_to_num(v) / vmax, 0, 1)
    alpha = (WASH_ALPHA[0] + (WASH_ALPHA[1] - WASH_ALPHA[0]) * level ** 2)[..., None]
    out = image * (1 - alpha) + matplotlib.colormaps["viridis"](level)[..., :3] * alpha
    out[missing] = image[missing] * .15 + OUTLIER_GREY * .85
    return out


def to_image(array, size=None, resample=Image.NEAREST):
    image = Image.fromarray((np.asarray(array) * 255).round().astype(np.uint8))
    return image if size is None else image.resize(size, resample)


def montage(path, scenes, groups, title, subtitle, colorbars=(), dpi=200):
    """Rows = scenes, columns = groups of tiles; dashed separators between groups, labels under the columns, and
    optional horizontal viridis colour bars, each dict(group=index, vmax=..., label=...) under its group."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    tile_w, tile_h = TILE_PX[0] / dpi, TILE_PX[1] / dpi
    inner, between, right = .07, .42, .15
    left = max(1.75, .068 * max(len(line) for s in scenes for line in (s["label"], s["token"])) + .3)
    label_lines = max(c["label"].count("\n") + 1 for g in groups for c in g["columns"])
    bottom = .38 + .2 * label_lines + (.62 if colorbars else 0)
    n_tiles = sum(len(g["columns"]) for g in groups)
    width = left + right + n_tiles * tile_w + sum(len(g["columns"]) - 1 for g in groups) * inner \
        + (len(groups) - 1) * between
    wrap = int((width - left - right) / .062)  # ~characters per line at 8.5 pt
    lines = [line for p in subtitle.split("\n") for line in (textwrap.wrap(p, wrap) or [""])]
    top = .62 + .2 * len(lines)
    height = top + bottom + len(scenes) * tile_h + (len(scenes) - 1) * inner
    fig = plt.figure(figsize=(width, height), dpi=dpi, facecolor=SURFACE)
    fig.text(left / width, 1 - .28 / height, title, fontsize=15, fontweight="bold", color=INK, va="top")
    fig.text(left / width, 1 - .62 / height, "\n".join(lines), fontsize=8.5, color=INK2, va="top",
             linespacing=1.45)
    x, starts = left, []
    for gi, group in enumerate(groups):
        starts.append(x)
        for ci, column in enumerate(group["columns"]):
            for ri, scene in enumerate(scenes):
                y = height - top - (ri + 1) * tile_h - ri * inner
                ax = fig.add_axes([x / width, y / height, tile_w / width, tile_h / height])
                ax.imshow(column["tiles"][ri], interpolation="nearest")
                ax.set_axis_off()
                if gi == 0 and ci == 0:
                    fig.text((left - .12) / width, (y + tile_h / 2) / height,
                             f"{scene['label']}\n{scene['token']}", ha="right", va="center", fontsize=8.5,
                             color=INK2, linespacing=1.4)
            fig.text((x + tile_w / 2) / width, (bottom - .12) / height, column["label"], ha="center", va="top",
                     fontsize=10, color=INK, linespacing=1.35)
            x += tile_w + (inner if ci < len(group["columns"]) - 1 else 0)
        if gi < len(groups) - 1:
            sep = (x + between / 2) / width
            fig.add_artist(plt.Line2D([sep, sep], [(bottom - .05) / height, (height - top + .05) / height],
                                      transform=fig.transFigure, color=MUTED, lw=1.4, ls=(0, (5, 4))))
            x += between
    for spec in colorbars:
        n_cols = len(groups[spec["group"]]["columns"])
        bar_w = min(3.4, n_cols * tile_w + (n_cols - 1) * inner)
        x0 = starts[spec["group"]]
        cax = fig.add_axes([x0 / width, .36 / height, bar_w / width, .12 / height])
        bar = fig.colorbar(ScalarMappable(Normalize(0, spec["vmax"]), "viridis"), cax=cax, orientation="horizontal")
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=8, colors=INK2, length=2)
        fig.text(x0 / width, .54 / height, spec["label"], fontsize=9, color=INK2, va="bottom")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor=SURFACE, **({"pil_kwargs": {"quality": 92}} if path.suffix == ".jpg" else {}))
    plt.close(fig)


def small_photo(i):
    return np.asarray(Image.fromarray(G["shown"][i]).resize(TILE_PX, Image.BICUBIC), np.float32) / 255


def tiles_for(source, key, idx):
    if source == "rgb":
        return [small_photo(i) for i in idx]
    if source == "pca":
        return [np.asarray(to_image(G["maps"][key][i], TILE_PX)) for i in idx]
    return [change_overlay(small_photo(i), G["change"][key][i], G["vmax"][OFFICIAL_OF[key]]) for i in idx]


def render_page(task):
    path, kind, idx, title, subtitle, rows = task
    figure = G["figures"][kind]
    groups = [dict(columns=[dict(label=label, tiles=tiles_for(source, key, idx)) for source, key, label in group])
              for group in figure["groups"]]
    montage(Path(path), rows, groups, title, subtitle, colorbars=figure.get("colorbars", ()))
    return path


def render_panels(i):
    """Single HD panels: every map at the model's 1152x672 input size (feature grid upsampled, nearest)."""
    folder = Path(G["scenes"][i]["panel_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(G["shown"][i]).save(folder / "rgb.png")
    for key, stem in PCA_STEMS.items():
        to_image(G["maps"][key][i], IMAGE_SIZE).save(folder / f"{stem}.png")
    photo = G["shown"][i].astype(np.float32) / 255
    for key, stem in CHANGE_STEMS.items():
        to_image(change_overlay(photo, G["change"][key][i], G["vmax"][OFFICIAL_OF[key]])).save(folder / f"{stem}.png")
    return i


# ---------------------------------------------------------------- main
def collect_scenes(images, per_category):
    if images:
        paths = [caller_path(p) for p in images]
    else:
        folders = sorted(FRONT.iterdir(), key=lambda f: (list(CATEGORIES).index(f.name) if f.name in CATEGORIES
                                                         else len(CATEGORIES), f.name))
        paths = [p for f in folders for p in sorted(f.glob("*.jpg"))[:per_category or None]]
    scenes = []
    for i, path in enumerate(paths):
        category, stem = path.parent.name, path.stem
        nn, token = stem.split("_", 1) if "_" in stem else ("", stem)
        score = BEV_RUN / "data/scores" / f"{token}.json"
        pdms = json.loads(score.read_text())["official"]["score"] if score.exists() else None
        scenes.append(dict(index=i, category=category, category_label=CATEGORIES.get(category,
                                                                                       category.replace("_", " ")),
                           stem=stem, nn=nn, token=token, path=str(path), a28_pdms=pdms))
    return scenes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(f"exp/viz/encoder_feature_pca_{time.strftime('%Y%m%d_%H%M%S')}"))
    parser.add_argument("--images", nargs="*", type=Path, help="CAM_F0 JPEGs (default: every frame of the BEV run)")
    parser.add_argument("--per-category", type=int, default=0, help="first N frames per category (0 = all)")
    parser.add_argument("--workers", type=int, default=16, help="processes for rendering")
    args = parser.parse_args()
    t_start = time.time()
    out = caller_path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    scenes = collect_scenes(args.images, args.per_category)
    keys = {f"{s['category']}/{s['stem']}": s["index"] for s in scenes}
    overview = [(keys[k], label) for k, label in OVERVIEW if k in keys]
    if len(overview) < len(OVERVIEW):
        overview = [(s["index"], s["category_label"]) for s in scenes[:8]]
    shown = [np.asarray(Image.open(s["path"]).convert("RGB").resize(IMAGE_SIZE)) for s in scenes]
    print(f"{len(scenes)} frames in {len({s['category'] for s in scenes})} categories, overview {len(overview)}",
          flush=True)
    device = torch.device("cuda")
    infos = {k: run_info(k) for k in RUNS}
    grids = {}
    report = dict(image_size_wh=list(IMAGE_SIZE), frames=len(scenes), scenes=scenes, runs={}, columns={},
                  high_norm_rule=f"token norm > {OUTLIER_FACTOR:g} x the column's median token norm",
                  overview=[scenes[i]["token"] for i, _ in overview])
    for key, info in infos.items():
        report["runs"][key] = dict(target=info["target"], pdms=info["pdms"], checkpoint=info["checkpoint"],
                                   config=str(info["config"]))

    def run_encoder(official_key, family_fn, trained_runs):
        encoder = build_encoder(backbone_config(infos[trained_runs[0]])).to(device)
        zero = lora_b(encoder)
        assert zero and all(float(p.abs().max()) == 0 for p in zero), "fresh LoRA must be zero (= official)"
        t0 = time.time()
        grids[official_key] = features(family_fn, encoder, shown, device)
        print(f"{official_key}: grid {tuple(grids[official_key][0].shape)}, {time.time() - t0:.0f}s", flush=True)
        for run in trained_runs:
            n = load_trained(encoder, infos[run]["checkpoint"])
            delta = sum(float(p.norm()) ** 2 for p in lora_b(encoder)) ** .5
            t0 = time.time()
            grids[run] = features(family_fn, encoder, shown, device)
            report["columns"][run] = dict(loaded_tensors=n, lora_b_norm=delta)
            print(f"{run}: loaded {n} trained image_backbone tensors, |LoRA B| {delta:.2f}, "
                  f"{time.time() - t0:.0f}s", flush=True)
        del encoder
        torch.cuda.empty_cache()

    run_encoder("dinov3_official", dinov3_grid, ["a28", "sam3_patch4", "vae_patch4"])
    run_encoder("sam3_official", sam3_grid, ["sam3_both_ema"])
    from navsim.agents.drivoR_action_dit_register.vae_teacher import load_wan_vae
    vae_options = OmegaConf.load(infos["vae_patch4"]["config"]).agent.config.future_register.vae
    vae = load_wan_vae(vae_options).to(device)
    state = load_state(infos["vae_patch4"]["checkpoint"])
    reference = vae.state_dict()
    same = sum(VAE_TEACHER_PREFIX + k in state and torch.equal(state[VAE_TEACHER_PREFIX + k].to(v.device, v.dtype), v)
               for k, v in reference.items())
    if same != len(reference):
        raise RuntimeError(f"vae_patch4's VAE differs from the official weights ({same}/{len(reference)} identical)")
    del state
    t0 = time.time()
    grids["vae_official"] = features(vae_grid, vae, shown, device, batch=1)
    print(f"vae_official: grid {tuple(grids['vae_official'][0].shape)}, {time.time() - t0:.0f}s; "
          f"checkpoint VAE bit-identical {same}/{len(reference)}", flush=True)
    report["vae"] = dict(source_file=str(vae_options.source_file), checkpoint=str(vae_options.checkpoint_path),
                         checked_against=f"{infos['vae_patch4']['checkpoint']} :: {VAE_TEACHER_PREFIX}*",
                         tensors=len(reference), bit_identical=same,
                         note="frozen in every run that uses it (vae_patch4 target, vae_both_frozen current encoder)")
    del vae
    torch.cuda.empty_cache()

    t0 = time.time()
    outlier = {}
    for key in grids:
        outlier[key], stats = norm_stats(grids[key])
        stats["high_norm_rule_applied"] = key != "vae_official"
        if key == "vae_official":  # a VAE latent's norm follows image content; the artefact rule is for ViT tokens
            outlier[key] = np.zeros_like(outlier[key])
        stats.update(position_share(grids[key], outlier[key]), **seams(grids[key], outlier[key]))
        report["columns"].setdefault(key, {}).update(grid_hw=list(grids[key][0].shape[:2]),
                                                     channels=int(grids[key][0].shape[-1]), **stats)
        print(f"{key}: high-norm {stats['high_norm_tokens']} ({100 * stats['high_norm_fraction']:.2f}%), position "
              f"share {stats['position_share']:.3f} (chance {stats['position_share_by_chance']:.4f}), column seams "
              f"{stats['column_jump_top3']}, row seams {stats['row_jump_top3']}", flush=True)
    maps, scores, change = {}, {}, {}
    for official in ("dinov3_official", "sam3_official", "vae_official"):
        maps[official], scores[official], explained = pca(grids[official], outlier[official])
        report["columns"][official]["explained_variance_top3"] = explained
    for run, official in OFFICIAL_OF.items():
        keep = ~outlier[run] & ~outlier[official]
        maps[run], _, explained = pca(grids[run], outlier[run], (scores[official], outlier[official]))
        similar, change[run] = pair_stats(grids[official], grids[run], keep, with_change=True)
        values = np.concatenate([c.reshape(-1) for c in change[run]])
        bands = {}
        for name, (lo, hi) in dict(top=(0, 1 / 3), middle=(1 / 3, 2 / 3), bottom=(2 / 3, 1)).items():
            bands[name] = float(np.nanmean(np.concatenate(
                [c[int(lo * c.shape[0]):int(hi * c.shape[0])].reshape(-1) for c in change[run]])))
        report["columns"][run].update(explained_variance_top3=explained, vs_official=similar,
                                      token_change=dict(mean=float(np.nanmean(values)),
                                                        median=float(np.nanmedian(values)),
                                                        mean_by_image_third=bands),
                                      high_norm_positions=dict(official=int(outlier[official].sum()),
                                                               trained=int(outlier[run].sum()),
                                                               same_patch=int((outlier[official]
                                                                               & outlier[run]).sum())))
        print(f"{run}: CKA {similar['linear_cka']:.3f} (all tokens {similar['linear_cka_all_tokens']:.3f}), centred "
              f"cosine {similar['mean_centred_token_cosine']:.3f}, change {np.nanmean(values):.3f} "
              f"(thirds {[round(v, 3) for v in bands.values()]})", flush=True)
    matrix = np.eye(len(DINO_COLUMNS))
    for i, a in enumerate(DINO_COLUMNS):
        for j, b in enumerate(DINO_COLUMNS[i + 1:], i + 1):
            if a == "dinov3_official":
                matrix[i, j] = report["columns"][b]["vs_official"]["linear_cka"]
            else:
                matrix[i, j] = pair_stats(grids[a], grids[b], ~outlier[a] & ~outlier[b])[0]["linear_cka"]
            matrix[j, i] = matrix[i, j]
    report["dinov3_linear_cka_matrix"] = dict(order=DINO_COLUMNS, values=matrix.round(5).tolist())
    trained_pairs = [matrix[i, j] for i in (1, 2, 3) for j in (1, 2, 3) if i < j]
    print(f"DINOv3 linear CKA matrix {DINO_COLUMNS}: {matrix.round(3).tolist()}; statistics {time.time() - t0:.0f}s",
          flush=True)
    del grids, scores
    gc.collect()
    torch.cuda.empty_cache()

    # One colour scale per encoder (the three DINOv3 maps share theirs, so the targets compare directly): 0 -> the
    # 99.5th percentile of that encoder's values, rounded up to 0.05. SAM3 changes far more; on one shared scale the
    # DINOv3 maps showed no structure at all.
    vmax = {}
    for official in sorted(set(OFFICIAL_OF.values())):
        pooled = np.concatenate([c.reshape(-1) for run, v in change.items() if OFFICIAL_OF[run] == official
                                 for c in v])
        vmax[official] = float(np.ceil(np.nanpercentile(pooled, 99.5) * 20) / 20)
    report["token_change_colour_scale"] = dict(vmin=0.0, vmax=vmax, rule="per encoder: 99.5th percentile of its "
                                                                         "values over all frames, rounded up to 0.05")

    # Per-frame and per-category numbers.
    for s in scenes:
        i = s["index"]
        s["panel_dir"] = str(out / "panels" / s["category"] / s["stem"])
        s["token_change_mean"] = {k: float(np.nanmean(change[k][i])) for k in change}
        s["sam3_high_norm"] = {k: int(np.asarray(split(outlier[k], [m for m in maps[k]])[i]).sum())
                               for k in ("sam3_official", "sam3_both_ema")}
    categories = list(dict.fromkeys(s["category"] for s in scenes))
    report["per_category"] = {}
    for cat in categories:
        idx = [s["index"] for s in scenes if s["category"] == cat]
        report["per_category"][cat] = dict(
            label=CATEGORIES.get(cat, cat), frames=len(idx),
            token_change_mean={k: float(np.nanmean(np.stack([change[k][i] for i in idx]))) for k in change},
            a28_pdms_mean=float(np.mean([scenes[i]["a28_pdms"] for i in idx if scenes[i]["a28_pdms"] is not None]
                                        or [np.nan])))
    (out / "data").mkdir(exist_ok=True)
    with open(out / "data" / "per_frame.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "category", "stem", "token", "a28_pdms"] + [f"token_change_{k}" for k in change]
                        + ["sam3_high_norm_official", "sam3_high_norm_trained", "panel_dir"])
        for s in scenes:
            writer.writerow([s["index"], s["category"], s["stem"], s["token"], s["a28_pdms"]]
                            + [round(s["token_change_mean"][k], 5) for k in change]
                            + [s["sam3_high_norm"]["sam3_official"], s["sam3_high_norm"]["sam3_both_ema"],
                               os.path.relpath(s["panel_dir"], out)])
    for key in maps:
        np.savez_compressed(out / "data" / f"pca_rgb_{key}.npz",
                            rgb=np.stack([(m * 255).round().astype(np.uint8) for m in maps[key]]),
                            high_norm=np.stack(split(outlier[key], maps[key])))
    np.savez_compressed(out / "data" / "token_change.npz", **{k: np.stack(v).astype(np.float32)
                                                              for k, v in change.items()})

    # Figures.
    c = report["columns"]
    cka = lambda k: c[k]["vs_official"]["linear_cka"]
    pd = lambda k: infos[k]["pdms"]
    pct = lambda k: 100 * c[k]["high_norm_fraction"]
    moved = c["sam3_both_ema"]["high_norm_positions"]
    n_frames, n_cats = len(scenes), len(categories)
    vae_label = f"Wan2.2 VAE (frozen)\nyour checkpoint = official\n(bit-identical, {same} tensors)"
    G.update(shown=shown, maps=maps, change=change, vmax=vmax, scenes=scenes, figures=dict(
        encoders=dict(groups=[
            [("rgb", None, "RGB\n(model input 1152×672)")],
            [("pca", "dinov3_official", "DINOv3-L/16\nofficial"),
             ("pca", "a28", f"+ LoRA, trained in A28\n(navtest PDMS {pd('a28'):.2f})")],
            [("pca", "sam3_official", "SAM3 trunk\nofficial"),
             ("pca", "sam3_both_ema", f"+ LoRA, trained (SAM3 both-EMA)\n(navtest PDMS {pd('sam3_both_ema'):.2f})")],
            [("pca", "vae_official", vae_label)]]),
        targets=dict(groups=[
            [("rgb", None, "RGB\n(model input 1152×672)")],
            [("pca", "dinov3_official", "DINOv3-L/16\nofficial")],
            [("pca", "a28", f"target: DINOv3 registers\nA28, PDMS {pd('a28'):.2f}"),
             ("pca", "sam3_patch4", f"target: frozen SAM3 patches\nPDMS {pd('sam3_patch4'):.2f}"),
             ("pca", "vae_patch4", f"target: frozen Wan2.2 VAE\nPDMS {pd('vae_patch4'):.2f}")]]),
        change=dict(groups=[
            [("rgb", None, "RGB\n(model input 1152×672)")],
            [("change", "a28", f"DINOv3 + LoRA, A28\ntarget: DINOv3 registers\nmean {c['a28']['token_change']['mean']:.2f}"),
             ("change", "sam3_patch4", f"DINOv3 + LoRA\ntarget: frozen SAM3 patches\n"
                                       f"mean {c['sam3_patch4']['token_change']['mean']:.2f}"),
             ("change", "vae_patch4", f"DINOv3 + LoRA\ntarget: frozen Wan2.2 VAE\n"
                                      f"mean {c['vae_patch4']['token_change']['mean']:.2f}")],
            [("change", "sam3_both_ema", f"SAM3 + LoRA\n(SAM3 both-EMA)\n"
                                         f"mean {c['sam3_both_ema']['token_change']['mean']:.2f}")]],
            colorbars=[dict(group=1, vmax=vmax["dinov3_official"], label="DINOv3: 1 − cos(official, trained)"),
                       dict(group=2, vmax=vmax["sam3_official"], label="SAM3: 1 − cos(official, trained)")])))
    pca_note = (f"One PCA per column, fitted on all {n_frames} frames ({n_cats} scenario categories), so a colour "
                "means the same feature direction on every page; top 3 components as RGB (1st–99th percentile). "
                "Feature grids: DINOv3 final normed patch tokens 42×72×1024; SAM3 final trunk grid 48×82×1024 "
                "(patch 14); Wan2.2 VAE posterior mean 42×72×48. Trained columns: components matched in order and "
                "sign to the official column. Black: high-norm ViT tokens (norm > 2× the column median; SAM3 "
                f"{pct('sam3_official'):.1f}% official / {pct('sam3_both_ema'):.1f}% trained, none in DINOv3), left "
                "out of the PCA fit: with them SAM3's first component only separates them from the rest.")
    subtitles = dict(
        encoders=f"navtest front camera, current frame. {pca_note}\nChange from training (linear CKA to the official "
                 f"features over all {n_frames} frames, high-norm tokens excluded, 1 = unchanged): DINOv3 in A28 "
                 f"{cka('a28'):.3f}; SAM3 {cka('sam3_both_ema'):.3f} "
                 f"({c['sam3_both_ema']['vs_official']['linear_cka_all_tokens']:.3f} over all tokens, dominated by "
                 f"the high-norm tokens: only {moved['same_patch']} of the {moved['official']} official / "
                 f"{moved['trained']} trained ones sit on the same patch). The Wan2.2 VAE is frozen in every run.",
        targets=f"All three: A28 recipe, DINOv3-L/16 + Q/V LoRA rank 32 at 1152×672; only the future target differs. "
                f"{pca_note}\nLinear CKA to the official features over all {n_frames} frames: DINOv3 registers "
                f"{cka('a28'):.3f}; frozen SAM3 patches {cka('sam3_patch4'):.3f}; frozen Wan2.2 VAE "
                f"{cka('vae_patch4'):.3f}. Between the three trained encoders: {min(trained_pairs):.3f}–"
                f"{max(trained_pairs):.3f}.",
        change="Per token: 1 − cos between the official and the trained feature vector of the same patch (each column "
               f"centred over all {n_frames} frames): 0 = same direction, 1 = orthogonal. One colour scale per encoder "
               f"(0 → its 99.5th percentile over all frames: DINOv3 {vmax['dinov3_official']:.2f}, shared by the three "
               f"DINOv3 maps; SAM3 {vmax['sam3_official']:.2f}); compare DINOv3 with SAM3 by the 'mean' under each "
               f"column (all {n_frames} frames), not by colour. The wash over the photo gets stronger with the change. "
               "Grey: SAM3 high-norm tokens (in either model), not compared.")
    titles = dict(encoders="Current-frame encoder features: official vs. your trained weights (PCA → RGB)",
                  targets="The same DINOv3-L current-frame encoder after training with different future targets "
                          "(PCA → RGB)",
                  change="Where training changed the current-frame features (per token: 1 − cos to the official "
                         "encoder)")
    names = dict(encoders="encoders_feature_pca", targets="dinov3_by_future_target", change="token_change")
    tasks, pages = [], {}
    for kind in ("encoders", "targets", "change"):
        suffix = ".jpg" if kind == "change" else ".png"
        for n in (len(overview), 4):
            rows = [dict(label=label, token=scenes[i]["token"]) for i, label in overview[:n]]
            path = out / "montage" / "overview" / f"{names[kind]}_{n}scenes{suffix}"
            tasks.append((str(path), kind, [i for i, _ in overview[:n]], titles[kind], subtitles[kind], rows))
            pages.setdefault("overview", {}).setdefault(kind, []).append(path)
        for cat in categories:
            idx = [s["index"] for s in scenes if s["category"] == cat]
            rows = [dict(label=f"#{scenes[i]['nn']} · A28 PDMS {scenes[i]['a28_pdms']:.2f}"
                         if scenes[i]["a28_pdms"] is not None else f"#{scenes[i]['nn']}", token=scenes[i]["token"])
                    for i in idx]
            path = out / "montage" / names[kind] / f"{cat}{suffix}"
            tasks.append((str(path), kind, idx, f"{CATEGORIES.get(cat, cat)} — {titles[kind]}", subtitles[kind],
                          rows))
            pages.setdefault(cat, {})[kind] = [path]
    t0 = time.time()
    with mp.get_context("fork").Pool(args.workers) as pool:
        for _ in pool.imap_unordered(render_panels, range(len(scenes))):
            pass
        print(f"panels: {len(scenes)} frames x {1 + len(PCA_STEMS) + len(CHANGE_STEMS)} PNGs, "
              f"{time.time() - t0:.0f}s", flush=True)
        t0 = time.time()
        for _ in pool.imap_unordered(render_page, tasks):
            pass
    print(f"montages: {len(tasks)}, {time.time() - t0:.0f}s", flush=True)
    write_index(out, scenes, categories, pages, report)
    link_single_pca(out, scenes)
    write_single_pca_page(out, scenes, categories)
    report["elapsed_s"] = round(time.time() - t_start)
    (out / "data" / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"done: {out} ({report['elapsed_s']}s)", flush=True)


PCA_HEADERS = dict(rgb="RGB（模型输入 1152×672）", dinov3_official="DINOv3 官方", dinov3_trained_a28="DINOv3 + LoRA · A28",
                   dinov3_trained_sam3_target_run="DINOv3 + LoRA · 冻结 SAM3 目标",
                   dinov3_trained_vae_target_run="DINOv3 + LoRA · 冻结 VAE 目标", sam3_official="SAM3 官方",
                   sam3_trained_sam3_both_ema="SAM3 + LoRA · both-EMA", wan22_vae_frozen="Wan2.2 VAE（冻结 = 官方）")


def link_single_pca(out, scenes):
    """single_pca/<column>/<category>__<NN_token>.png: every single PCA map (and the RGB input) grouped by column, as
    hard links to the files in panels/ (no extra space; copies if the filesystem refuses links)."""
    import shutil
    for stem in PCA_HEADERS:
        folder = out / "single_pca" / stem
        folder.mkdir(parents=True, exist_ok=True)
        for s in scenes:
            source, target = Path(s["panel_dir"]) / f"{stem}.png", folder / f"{s['category']}__{s['stem']}.png"
            if target.exists():
                target.unlink()
            try:
                os.link(source, target)
            except OSError:
                shutil.copy2(source, target)


def write_single_pca_page(out, scenes, categories):
    """single_pca.html: every single PCA map as its own image (no montage), one row per frame, one column per encoder;
    each image opens the full 1152x672 PNG."""
    rel = lambda p: html.escape(os.path.relpath(p, out))
    head = "".join(f"<th>{html.escape(h)}</th>" for h in PCA_HEADERS.values())
    parts = ["<!doctype html><html lang='zh'><head><meta charset='utf-8'><meta name='viewport' "
             "content='width=device-width,initial-scale=1'><title>Single PCA maps</title><style>"
             "body{margin:0 auto;max-width:1900px;padding:16px;background:#fcfcfb;color:#0b0b0b;"
             "font:14px/1.5 system-ui,sans-serif}h1{font-size:22px}h2{font-size:18px;margin-top:30px}"
             "nav a{margin-right:10px;white-space:nowrap}a{color:#2c5fae}.wrap{overflow-x:auto}"
             "table{border-collapse:separate;border-spacing:4px;min-width:1300px;width:100%}"
             "th{font-weight:600;font-size:12px;text-align:center;color:#52514e}"
             "td{padding:0;vertical-align:middle}td.l{font-size:12px;color:#52514e;white-space:nowrap;padding-right:6px}"
             "img{display:block;width:100%;height:auto;image-rendering:pixelated}"
             "@media (prefers-color-scheme:dark){body{background:#151514;color:#e8e7e2}a{color:#8fb4f0}"
             "th,td.l{color:#b5b3ab}}</style></head><body>",
             f"<h1>单张 PCA 特征图（{len(scenes)} 帧，{len(categories)} 类）</h1>",
             "<p>每个小图都是一张独立的 PNG（1152×672，特征网格最近邻放大、无任何文字），点击打开原图。文件在 "
             "<code>panels/&lt;类别&gt;/&lt;NN_token&gt;/</code>，同样的文件按编码器归在 "
             "<code>single_pca/&lt;列&gt;/&lt;类别&gt;__&lt;NN_token&gt;.png</code>。PCA 每列只拟合一次（全部帧），"
             "所以同一颜色在所有图里是同一特征方向；SAM3 图里的黑点是高范数 token。说明见 "
             "<a href='README.md'>README.md</a>，拼图见 <a href='index.html'>index.html</a>。</p><nav>"]
    parts += [f"<a href='#{html.escape(c)}'>{html.escape(CATEGORIES.get(c, c))}</a>" for c in categories]
    parts.append("</nav>")
    for cat in categories:
        parts.append(f"<h2 id='{html.escape(cat)}'>{html.escape(CATEGORIES.get(cat, cat))} <small>"
                     f"({html.escape(cat)})</small></h2><div class='wrap'><table><tr><th></th>{head}</tr>")
        for s in (s for s in scenes if s["category"] == cat):
            pdms = "" if s["a28_pdms"] is None else f"<br>A28 PDMS {s['a28_pdms']:.2f}"
            cells = "".join(f"<td><a href='{rel(Path(s['panel_dir']) / (stem + '.png'))}'><img loading='lazy' "
                            f"src='{rel(Path(s['panel_dir']) / (stem + '.png'))}' alt='{stem}'></a></td>"
                            for stem in PCA_HEADERS)
            parts.append(f"<tr><td class='l'>#{html.escape(s['nn'])}<br><code>{html.escape(s['token'])}</code>{pdms}"
                         f"</td>{cells}</tr>")
        parts.append("</table></div>")
    parts.append("</body></html>")
    (out / "single_pca.html").write_text("\n".join(parts), encoding="utf-8")


def write_index(out, scenes, categories, pages, report):
    """A browsing page: the overview figures, then per category its three pages and links to every HD panel."""
    rel = lambda p: html.escape(os.path.relpath(p, out))
    kinds = dict(encoders="特征 PCA：官方 vs 训练后（DINOv3 / SAM3 / VAE）",
                 targets="同一个 DINOv3 在三种未来目标下训练后的 PCA",
                 change="逐 token 变化热力图：1 − cos(官方, 训练后)")
    parts = ["<!doctype html><html lang='zh'><head><meta charset='utf-8'><meta name='viewport' "
             "content='width=device-width,initial-scale=1'><title>Encoder feature PCA</title><style>"
             "body{margin:0 auto;max-width:1400px;padding:16px;background:#fcfcfb;color:#0b0b0b;"
             "font:15px/1.55 system-ui,sans-serif}h1{font-size:24px}h2{font-size:19px;margin-top:36px;"
             "border-top:1px solid #e1e0d9;padding-top:16px}h3{font-size:15px;color:#52514e;margin:18px 0 6px}"
             "img{max-width:100%;height:auto;border:1px solid #e1e0d9}a{color:#2c5fae}"
             "nav a{margin-right:10px;white-space:nowrap}table{border-collapse:collapse;font-size:13px}"
             "td,th{padding:3px 8px;border-bottom:1px solid #e1e0d9;text-align:left}"
             "@media (prefers-color-scheme:dark){body{background:#151514;color:#e8e7e2}img{border-color:#3a3936}"
             "a{color:#8fb4f0}h3{color:#b5b3ab}}</style></head><body>",
             f"<h1>当前帧视觉编码器特征可视化（{report['frames']} 帧，{len(categories)} 类）</h1>",
             "<p>说明见同目录 <a href='README.md'>README.md</a>。点击任意图片打开原图。<b>单张 PCA 图（不拼图）"
             "见 <a href='single_pca.html'>single_pca.html</a></b>；文件在 <code>panels/&lt;类别&gt;/&lt;NN_token&gt;/"
             "</code>，按编码器归类的同一批文件在 <code>single_pca/&lt;列&gt;/</code>。</p><nav>"]
    parts += [f"<a href='#{html.escape(cat)}'>{html.escape(CATEGORIES.get(cat, cat))}</a>" for cat in categories]
    parts.append("</nav><h2 id='overview'>总览（8 个手选场景）</h2>")
    for kind, title in kinds.items():
        parts.append(f"<h3>{title}</h3>")
        parts += [f"<p><a href='{rel(p)}'><img loading='lazy' src='{rel(p)}' alt='{html.escape(p.name)}'></a></p>"
                  for p in pages["overview"][kind][:1]]
        parts += [f"<p>4 场景版：<a href='{rel(p)}'>{html.escape(p.name)}</a></p>" for p in pages["overview"][kind][1:]]
    for cat in categories:
        info = report["per_category"][cat]
        means = " · ".join(f"{k} {v:.3f}" for k, v in info["token_change_mean"].items())
        parts.append(f"<h2 id='{html.escape(cat)}'>{html.escape(info['label'])} <small>({html.escape(cat)}, "
                     f"{info['frames']} 帧, A28 PDMS 均值 {info['a28_pdms_mean']:.3f})</small></h2>"
                     f"<p>平均逐 token 变化 1 − cos：{html.escape(means)}</p>")
        for kind, title in kinds.items():
            p = pages[cat][kind][0]
            parts.append(f"<h3>{title}</h3><p><a href='{rel(p)}'><img loading='lazy' src='{rel(p)}' "
                         f"alt='{html.escape(p.name)}'></a></p>")
        parts.append("<table><tr><th>#</th><th>token</th><th>A28 PDMS</th><th>单张高清图</th></tr>")
        for s in (s for s in scenes if s["category"] == cat):
            links = " ".join(f"<a href='{rel(Path(s['panel_dir']) / (stem + '.png'))}'>{stem}</a>"
                             for stem in ["rgb", *PCA_STEMS.values(), *CHANGE_STEMS.values()])
            pdms = "" if s["a28_pdms"] is None else f"{s['a28_pdms']:.3f}"
            parts.append(f"<tr><td>{html.escape(s['nn'])}</td><td><code>{html.escape(s['token'])}</code></td>"
                         f"<td>{pdms}</td><td>{links}</td></tr>")
        parts.append("</table>")
    parts.append("</body></html>")
    (out / "index.html").write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    main()
