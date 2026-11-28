"""GPU stage of the A28 register-evidence visualisations (figures: register_evidence_figures.py).

Two questions, both on navtest scenes with A28 (navtrain repeat, navtest 94.0420) under its evaluation config and fixed
per-scene seed (navsim_scene_seed_v1, base 2, FP32):
  1. Do the 4 native DINOv3 registers of a future frame (the training targets) cover what future prediction needs?
     -> the EMA teacher's register attention on the 8 logged future front frames, split by what is there (NAVSIM 3D
        boxes projected into the camera: vehicles, pedestrians/bicycles, static objects; background below / above the
        horizon), and how much the register tokens change when those things are occluded.
  2. When Action-DiT predicts a future frame's registers, does it read the matching content of the current frame?
     -> its cross-attention to the current-frame patch tokens per block and head, measured on the same physical
        objects (linked across frames by NAVSIM track tokens), and how much its predicted registers / trajectory change
        when the current-frame patch tokens of an object are removed from the cross-attention.

Per scene this writes data/stats/<token>.json and data/stats/<token>.npz; example scenes add data/examples/<token>.npz
(full-resolution images, sliding-window occlusion maps of the teacher and of the DiT, patch tokens for PCA, per-block
and per-head attention maps). Every number is recomputed from the modules' own weights; nothing in the model changes.

Heat-map mode (--heatmap-scenes scenes.json, from register_heatmaps_figures.py select): only the listed scenes, each as
an example scene plus the per-layer ViT register maps, camera and ego poses (for drawing the ego path), written to
data/heatmaps/<token>.npz/.json of the output directory; statistics and the head prior are not touched.

Geometry: NAVSIM boxes are [x, y, z, l, w, h, heading] in the ego (rear-axle) frame (lidar2ego is the identity in the
logs); CAM_F0's sensor2lidar maps camera to ego, so p_cam = R^T (p_ego - t). Boxes are clipped at a near plane,
projected, convex-hulled and intersected with the image; nearer boxes overwrite farther ones. A28's current encoder and
the teacher both see the full frame resized (no crop), so a pixel mask maps onto both patch grids.
"""

import argparse
import json
import os
import random
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

import visualize_proposals_bev as vpb
import visualize_register_attention as vra
from navsim.agents.drivoR.proposal_analysis import SPLITS, load_agent_from_config, log_of, make_scene_loader, restrict_cameras
import navsim.agents.drivoR_action_dit_register.dit as register_dit
from navsim.agents.drivoR_action_dit.action_dit import SharedSceneCrossAttention, apply_rope
from navsim.agents.drivoR_action_dit.flow import denormalize_trajectory
from navsim.common.dataloader import MetricCacheLoader
from navsim.common.oss_image import load_camera_image
from navsim.planning.training.inference_seed import scene_randomness

# The 8 scenes of the earlier A28 attention gallery (4 chosen + 4 random with seed 0), kept for continuity.
EXAMPLE_TOKENS = vra.DEFAULT_TOKENS + ["835d02f9df8d5117", "8f5cefce0c0259d9", "0d857e82084e56be", "589c06909f1c5c27"]
CLASS_GROUP = {"vehicle": "vehicle", "pedestrian": "vru", "bicycle": "vru", "traffic_cone": "static",
               "barrier": "static", "czone_sign": "static", "generic_object": "static"}
GROUPS = ("vehicle", "vru", "static")
CATEGORIES = ("vehicle", "vru", "static", "ground", "above_horizon")
CURRENT, FUTURE = 3, 8          # index of the current frame in the scene's frame list; logged future frames used
NEAR_PLANE_M, MAX_RANGE_M = 0.3, 100.0
MIN_VISIBLE_PIXELS = 300        # of 1920x1080
OCCLUDE_MAX_OBJECTS = 6         # per future frame, besides the all-agents mask
TEACHER_WINDOW, TEACHER_STRIDE = 48, 16      # sliding occluder on the 384x384 teacher input
DIT_WINDOW, DIT_STRIDE = 4, 2                # removed current-frame patch window (patches) for the DiT sensitivity map
DIT_WINDOW_BATCH = 50
REMOVE_COVERAGE = 0.3           # a current-frame patch belongs to an object if the box covers >= 30% of it
_SIGNS = np.array([[sx, sy, sz] for sx in (-.5, .5) for sy in (-.5, .5) for sz in (-.5, .5)])
EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-dir", type=Path, default=vra.A28_EVAL)
    parser.add_argument("--metric-cache", type=Path, default=vpb.DRIVOR_ROOT.parent / "data/metric_cache_navtest")
    parser.add_argument("--output-dir", type=Path,
                        default=vpb.DRIVOR_ROOT / f"exp/viz/a28_register_evidence_{datetime.now():%Y%m%d_%H%M%S}")
    parser.add_argument("--example-tokens", nargs="*", default=EXAMPLE_TOKENS)
    parser.add_argument("--num-stats", type=int, default=200, help="random navtest scenes for the statistics")
    parser.add_argument("--seed", type=int, default=1, help="choice of the statistics scenes")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--window-frames", type=int, nargs="*", default=[2, 4, 6, 8],
                        help="future frames (1..8) that get a sliding-window teacher occlusion map in example scenes")
    parser.add_argument("--limit", type=int, default=0, help="debug: only the first N scenes of this shard")
    parser.add_argument("--heatmap-scenes", type=Path, default=None,
                        help="heat-map mode: JSON {'scenes': [{'token', 'category'}, ...]}; writes data/heatmaps/")
    parser.add_argument("--no-dit-windows", action="store_true", help="skip the DiT patch-window removal maps")
    parser.add_argument("--selfattn", action="store_true",
                        help="with --heatmap-scenes: only the DiT's joint self-attention (8 action + 32 register tokens) "
                             "of the selected proposal, every block, head and Euler step -> data/heatmaps/<token>_selfattn.npz")
    return vpb.resolve_caller_paths(parser.parse_args())


# ----------------------------------------------------------------------------- geometry

class FrontCamera:
    def __init__(self, cam, width, height):
        self.R = np.asarray(cam["sensor2lidar_rotation"], np.float64)
        self.t = np.asarray(cam["sensor2lidar_translation"], np.float64)
        self.K = np.asarray(cam["cam_intrinsic"], np.float64)
        self.width, self.height = width, height
        self.rect = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
        # Vanishing line of the ground plane (directions only, so independent of the camera height).
        (u0, v0), (u1, v1) = self.project(np.array([[1., -.6, 0.], [1., .6, 0.]]) @ self.R)
        cols = np.arange(width) + .5
        self.below_horizon = (np.arange(height)[:, None] + .5) > (v0 + (v1 - v0) / (u1 - u0) * (cols - u0))[None]
        self.horizon = (float(u0), float(v0), float(u1), float(v1))

    def to_camera(self, points):
        return (np.asarray(points, np.float64) - self.t) @ self.R

    def project(self, cam_points):
        uvw = np.asarray(cam_points, np.float64) @ self.K.T
        return uvw[..., :2] / uvw[..., 2:3]

    def polygon(self, corners):
        """Visible image polygon of one box (near-plane clipped, convex hull, intersected with the image) or None."""
        pc = self.to_camera(corners)
        front = pc[:, 2] > NEAR_PLANE_M
        if not front.any():
            return None
        points = [pc[i] for i in range(8) if front[i]]
        for i, j in EDGES:
            if front[i] != front[j]:
                a = (NEAR_PLANE_M - pc[i, 2]) / (pc[j, 2] - pc[i, 2])
                points.append(pc[i] + a * (pc[j] - pc[i]))
        hull = cv2.convexHull(self.project(np.array(points)).astype(np.float32))
        area, inter = cv2.intersectConvexConvex(hull, self.rect.reshape(-1, 1, 2))
        if inter is None or area < 1.0:
            return None
        return inter.reshape(-1, 2).astype(np.float64)


def box_corners(boxes):
    boxes = np.asarray(boxes, np.float64).reshape(-1, 7)
    local = boxes[:, None, 3:6] * _SIGNS[None]
    c, s = np.cos(boxes[:, 6])[:, None], np.sin(boxes[:, 6])[:, None]
    return np.stack([boxes[:, None, 0] + c * local[..., 0] - s * local[..., 1],
                     boxes[:, None, 1] + s * local[..., 0] + c * local[..., 1],
                     boxes[:, None, 2] + local[..., 2]], -1)


def patch_index_map(height, width, rows, cols):
    r = ((np.arange(height) + .5) * rows / height).astype(np.int64)
    c = ((np.arange(width) + .5) * cols / width).astype(np.int64)
    return r[:, None] * cols + c[None]


class Grid:
    """Patch grid over the full frame; coverage = fraction of each patch's pixels inside a mask."""

    def __init__(self, height, width, rows, cols):
        self.rows, self.cols = rows, cols
        self.index = patch_index_map(height, width, rows, cols)
        self.pixels = np.bincount(self.index.ravel(), minlength=rows * cols).astype(np.float64)

    def coverage(self, mask, box=None):
        if box is None:
            return np.bincount(self.index[mask], minlength=self.rows * self.cols) / self.pixels
        x0, y0, x1, y1 = box
        return np.bincount(self.index[y0:y1, x0:x1][mask], minlength=self.rows * self.cols) / self.pixels


def frame_objects(camera, annotations, transform, teacher_size):
    """Visible objects of one frame: depth-ordered id maps (0 = none, k + 1 = box k) at full resolution and at the
    teacher's input resolution, per-object records, and every annotated agent's position in the current ego frame."""
    boxes = np.asarray(annotations["gt_boxes"], np.float64).reshape(-1, 7)
    names, tracks = list(annotations["gt_names"]), list(annotations["track_tokens"])
    idmap = np.zeros((camera.height, camera.width), np.int32)
    idmap_teacher = np.zeros(teacher_size[::-1], np.int32)
    if not len(boxes):
        return idmap, idmap_teacher, {}, {}
    xy_current = (transform @ np.c_[boxes[:, :3], np.ones(len(boxes))].T).T[:, :2]
    positions = {str(tracks[k]): xy_current[k].tolist() for k in range(len(boxes)) if names[k] in CLASS_GROUP}
    centers = camera.to_camera(boxes[:, :3])
    depth = np.linalg.norm(centers, axis=1)
    corners = box_corners(boxes)
    scale = np.array([teacher_size[0] / camera.width, teacher_size[1] / camera.height])
    polygons = {}
    for k in np.argsort(-depth):  # far first: nearer boxes overwrite
        if names[k] not in CLASS_GROUP or depth[k] > MAX_RANGE_M:
            continue
        polygon = camera.polygon(corners[k])
        if polygon is None:
            continue
        cv2.fillPoly(idmap, [np.round(polygon * 16).astype(np.int32)], int(k) + 1, cv2.LINE_8, 4)
        cv2.fillPoly(idmap_teacher, [np.round(polygon * scale * 16).astype(np.int32)], int(k) + 1, cv2.LINE_8, 4)
        polygons[int(k)] = polygon
    objects = {}
    for k, polygon in polygons.items():
        x0, y0 = np.floor(polygon.min(0)).astype(int)
        x1, y1 = np.ceil(polygon.max(0)).astype(int) + 1
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, camera.width), min(y1, camera.height)
        crop = idmap[y0:y1, x0:x1] == k + 1
        pixels = int(crop.sum())
        if pixels < MIN_VISIBLE_PIXELS:
            continue
        objects[k] = dict(key=k, track=str(tracks[k]), name=names[k], group=CLASS_GROUP[names[k]],
                          distance=float(np.hypot(*boxes[k, :2])), depth=float(depth[k]), pixels=pixels,
                          box=(int(x0), int(y0), int(x1), int(y1)), crop=crop, polygon=polygon,
                          xy_current=xy_current[k].tolist(), size=boxes[k, 3:6].tolist())
    return idmap, idmap_teacher, objects, positions


def point_to_polyline(point, line):
    a, b = line[:-1], line[1:]
    ab = b - a
    u = np.clip(((point - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
    return float(np.min(np.linalg.norm(a + u[:, None] * ab - point, axis=1)))


def relevance(tracks_xy, ego_xy):
    """Per track: time-aligned closest approach to the logged ego (current..+4 s) and distance to the ego's path."""
    out = {}
    for track, positions in tracks_xy.items():
        frames = sorted(positions)
        aligned = [np.linalg.norm(np.array(positions[f]) - ego_xy[f]) for f in frames]
        path = min(point_to_polyline(np.array(positions[f]), ego_xy) for f in frames)
        first = np.array(positions[frames[0]])
        out[track] = dict(closest_approach=float(min(aligned)), path_distance=float(path), ahead=bool(first[0] > 0))
    return out


# ----------------------------------------------------------------------------- model helpers

_ORIGINAL_CROSS_FORWARD = SharedSceneCrossAttention.forward


def _cross_forward_with_key_mask(self, x, scene, projected_kv=None):
    """SharedSceneCrossAttention.forward plus an optional boolean key mask (True = may read) per query row. With no
    mask set this is the original method; masked keys get zero weight, i.e. the patch tokens are removed."""
    mask = getattr(self, "_key_mask", None)
    if mask is None:
        return _ORIGINAL_CROSS_FORWARD(self, x, scene, projected_kv)
    b, m, t, _ = x.shape
    q = self.norm_q(self.q(x)).reshape(b, m * t, self.num_heads, self.attn_head_dim).transpose(1, 2)
    k, v = self.project_kv(scene) if projected_kv is None else projected_kv
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return self.o(out.transpose(1, 2).reshape(b, m, t, -1))


SharedSceneCrossAttention.forward = _cross_forward_with_key_mask


@contextmanager
def key_mask(blocks, mask):
    for block in blocks:
        block.cross_attn._key_mask = mask
    try:
        yield
    finally:
        for block in blocks:
            block.cross_attn._key_mask = None


def sample_with_context(model, context, action_noise, register_noise):
    """model.sample_joint with a prepared visual K/V context (same Euler loop, same float casts)."""
    b, m = action_noise.shape[:2]
    action, registers = action_noise.float(), register_noise.float()
    times, deltas = model.schedule.inference_schedule(model.num_inference_steps, action.device)
    for index, (time_, delta) in enumerate(zip(times, deltas)):
        timestep = time_.expand(b, m)
        action_x, register_x = model.action_dit(action, registers, timestep, None, None, inference_context=context)
        action_x, register_x = action_x.float(), register_x.float()
        if index == model.num_inference_steps - 1:
            return action_x, register_x
        sigma = model.schedule.sigma(timestep)[..., None, None]
        action = action + (action - action_x) / sigma * delta
        registers = registers + (registers - register_x) / sigma * delta
    return action, registers


class DitHeadCapture:
    """Per-head cross-attention of the first scene / proposal in the last Euler step: maps[block] = [heads, T, N]."""

    def __init__(self, blocks, keep_step):
        self.layers, self.keep_step, self.calls, self.maps = len(blocks), keep_step, 0, {}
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
        k, _ = module.project_kv(scene) if projected is None else projected
        weights = (q.float() @ k.float().transpose(-1, -2) / dim ** .5).softmax(-1)
        self.maps[layer] = weights[0].reshape(heads, m, t, -1)[:, 0].half()

    def stacked(self):
        return torch.stack([self.maps[i] for i in range(self.layers)])  # [L, heads, T, N]

    def remove(self):
        for handle in self.handles:
            handle.remove()


class SelfAttentionCapture:
    """Joint self-attention weights over the action + register tokens in every call of
    dit.directed_self_attention (one per block and Euler step, in that order), recomputed from the module's own Q/K
    with the same RoPE and boolean mask (True = may attend). max_error: |o(weights @ V) - the module's output|."""

    def __init__(self):
        self.weights, self.max_error, self.output_scale = [], 0.0, 0.0
        self.original = register_dit.directed_self_attention
        register_dit.directed_self_attention = self._wrapped

    def _wrapped(self, attention, x, mask, rope_split=None, use_rope=True, rope_positions=None):
        out = self.original(attention, x, mask, rope_split, use_rope, rope_positions)
        b, m, t, d = x.shape
        flat = x.reshape(b * m, t, d)
        q, k = attention.norm_q(attention.q(flat)), attention.norm_k(attention.k(flat))
        heads = attention.num_heads
        if not use_rope:
            pass
        elif rope_positions is not None:
            q, k = apply_rope(q, heads, positions=rope_positions), apply_rope(k, heads, positions=rope_positions)
        elif rope_split is None:
            q, k = apply_rope(q, heads), apply_rope(k, heads)
        else:
            q = torch.cat((apply_rope(q[:, :rope_split], heads), apply_rope(q[:, rope_split:], heads)), dim=1)
            k = torch.cat((apply_rope(k[:, :rope_split], heads), apply_rope(k[:, rope_split:], heads)), dim=1)
        split = lambda value: value.reshape(b * m, t, heads, attention.attn_head_dim).transpose(1, 2).float()
        logits = split(q) @ split(k).transpose(-1, -2) / attention.attn_head_dim ** .5
        if mask is not None:
            logits = logits.masked_fill(~mask, float("-inf"))
        weights = logits.softmax(-1)  # [b*m, heads, t, t]
        rebuilt = attention.o((weights @ split(attention.v(flat))).transpose(1, 2).reshape(b, m, t, -1).to(out.dtype))
        self.max_error = max(self.max_error, float((rebuilt - out).abs().max()))
        self.output_scale = max(self.output_scale, float(out.abs().max()))
        self.weights.append(weights[0].cpu())  # first candidate (the only one in the selected-alone run)
        return out

    def remove(self):
        register_dit.directed_self_attention = self.original


def group_maps(maps, actions, frames, slots):
    """[..., T, N] -> [..., 1 + frames, N]: the 8 action tokens' mean, then each future frame's registers' mean."""
    action = maps[..., :actions, :].float().mean(-2, keepdim=True)
    registers = maps[..., actions:, :].float().unflatten(-2, (frames, slots)).mean(-2)
    return torch.cat([action, registers], -2)


def cosine_change(tokens, reference):
    """1 - cos per token: [..., D] vs [..., D]."""
    return 1 - F.cosine_similarity(tokens.double(), reference.double(), dim=-1)


@contextmanager
def tf32(enabled):
    saved = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = enabled
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved


def teacher_storage(teacher, images, chunk=32):
    out = []
    for start in range(0, len(images), chunk):
        out.append(teacher.encoder.forward_features(images[start:start + chunk])["x_storage_tokens"].float())
    return torch.cat(out)


def shifted_controls(mask, forbidden, rng, count, max_overlap=.05):
    """Same-shape masks moved horizontally (rows kept) to places that are mostly not an object."""
    area = mask.sum()
    if not area:
        return []
    width = mask.shape[1]
    out = []
    for dx in rng.permutation(np.arange(-width + 8, width - 8, 4)):
        if abs(dx) < width // 12:
            continue
        shifted = np.roll(mask, int(dx), axis=1)
        if (shifted & forbidden).sum() <= max_overlap * area:
            out.append(shifted)
            if len(out) == count:
                break
    return out


def placed_union_control(masks, forbidden, rng):
    """Control for a union of object masks: each mask shifted on its own to a free place (greedy)."""
    taken = forbidden.copy()
    union = np.zeros_like(forbidden)
    for mask in sorted(masks, key=lambda m: -m.sum()):
        candidates = shifted_controls(mask, taken, rng, 1)
        if not candidates:
            continue
        union |= candidates[0]
        taken |= candidates[0]
    return union


# ----------------------------------------------------------------------------- per scene

def scene_frames(loader, agent, token, sensor_blobs):
    scene = loader.get_scene_from_token(token)
    agent_input = scene.get_agent_input()
    restricted = restrict_cameras(agent_input, agent.get_sensor_config())
    features = {}
    for builder in agent.get_feature_builders():
        features.update(builder.compute_features(restricted))
    current = scene.scene_metadata.num_history_frames - 1
    assert current == CURRENT, current
    images = [scene.frames[current].cameras.cam_f0.image]
    for step in range(1, FUTURE + 1):
        camera = scene.frames[current + step].cameras.cam_f0
        images.append(camera.image if camera.image is not None else load_camera_image(sensor_blobs, camera.image_path))
    return features, [np.asarray(i) for i in images], loader.scene_frames_dicts[token], scene.scene_metadata.log_name


def analyse(token, agent, features, images, frame_dicts, base_seed, device, example, window_frames, rng,
            heatmap=False, dit_windows=True):
    model = agent._drivor_model
    backbone, teacher, dit = model.image_backbone, model.ema_teacher, model.action_dit
    blocks = dit.blocks
    height, width = images[0].shape[:2]
    camera = FrontCamera(frame_dicts[CURRENT]["cams"]["CAM_F0"], width, height)
    patch = backbone.patch_size
    student_rows, student_cols = backbone.image_size[1] // patch[0], backbone.image_size[0] // patch[1]
    teacher_size = tuple(int(v) for v in model._config.future_register.image_size)
    teacher_rows, teacher_cols = teacher_size[1] // patch[0], teacher_size[0] // patch[1]
    student_grid = Grid(height, width, student_rows, student_cols)
    teacher_grid = Grid(height, width, teacher_rows, teacher_cols)
    actions, frames, slots = model.poses_num, model.register_frames, model.registers_per_frame
    assert frames == FUTURE and slots == 4

    # ---- objects in the current frame (0) and the 8 future frames, linked by track token
    transforms = [np.asarray(d["ego2global"], np.float64) for d in frame_dicts[CURRENT:CURRENT + FUTURE + 1]]
    inverse = np.linalg.inv(transforms[0])
    ego_xy = np.array([(inverse @ T)[:2, 3] for T in transforms])
    per_frame, tracks_xy = [], {}
    for f in range(FUTURE + 1):
        idmap, idmap_teacher, objects, positions = frame_objects(
            camera, frame_dicts[CURRENT + f]["anns"], inverse @ transforms[f], teacher_size)
        for track, xy in positions.items():
            tracks_xy.setdefault(track, {})[f] = xy
        group_of = np.zeros(idmap.max() + 1, np.int8)
        for k, obj in objects.items():
            group_of[k + 1] = 1 + GROUPS.index(obj["group"])
            obj["teacher_cov"] = teacher_grid.coverage(obj["crop"], obj["box"])
            obj["teacher_mask"] = idmap_teacher == k + 1
            if f == 0:
                obj["student_cov"] = student_grid.coverage(obj["crop"], obj["box"])
        groups = group_of[idmap]  # boxes below MIN_VISIBLE_PIXELS count as background
        masks = [groups == 1 + i for i in range(len(GROUPS))]
        background = groups == 0
        masks += [background & camera.below_horizon, background & ~camera.below_horizon]
        per_frame.append(dict(objects=objects, category_teacher=np.stack([teacher_grid.coverage(m) for m in masks]),
                              category_student=(np.stack([student_grid.coverage(m) for m in masks]) if f == 0 else None)))
    relevant = relevance(tracks_xy, ego_xy)

    # ---- teacher (EMA DINOv3) on the current + 8 future frames: register attention and register tokens
    clean = vra.teacher_input(images, teacher_size).to(device)  # [9, 3, H, W], ImageNet-normalised
    capture = vra.VitRegisterAttention(teacher.encoder)
    try:
        with torch.no_grad():
            clean_tokens = teacher.encoder.forward_features(clean)["x_storage_tokens"].float()
    finally:
        capture.remove()
    teacher_maps = capture.stacked()[:, :, :, :].float()  # [L, 9, 5, 5 + P]
    prefix = 1 + slots
    teacher_last = teacher_maps[-1, :, :, prefix:]
    teacher_last = (teacher_last / teacher_last.sum(-1, keepdim=True)).numpy()  # [9, 5(CLS, r1..r4), P]

    # ---- teacher occlusion: all agents / their equal-area control / single objects and their controls
    occlusion_items = []
    with torch.no_grad(), tf32(True):
        reference = teacher_storage(teacher, clean)  # same precision as the occluded passes
        tf32_vs_fp32 = float(cosine_change(reference, clean_tokens).max())
        jobs, images_masked, occlusion_masks = [], [], {}
        for f in range(1, FUTURE + 1):
            objects = per_frame[f]["objects"]
            masks384 = {k: obj["teacher_mask"] for k, obj in objects.items() if obj["teacher_mask"].sum() >= 16}
            if not masks384:
                continue
            agents = np.zeros(teacher_size[::-1], bool)
            for m in masks384.values():
                agents |= m
            control = placed_union_control(list(masks384.values()), agents, rng)
            for kind, mask, key in (("all", agents, None), ("all_control", control, None)):
                if mask.sum():
                    jobs.append(dict(frame=f, kind=kind, key=key, area=float(mask.mean())))
                    images_masked.append((f, mask))
                    if example:
                        occlusion_masks[f"occ_mask_{kind}_{f}"] = mask
            focus = max(masks384, key=lambda k: float((teacher_last[f, 1:].mean(0) * objects[k]["teacher_cov"]).sum()))
            chosen = sorted(masks384, key=lambda k: -objects[k]["pixels"])[:OCCLUDE_MAX_OBJECTS]
            if focus not in chosen:
                chosen[-1] = focus
            for k in chosen:
                jobs.append(dict(frame=f, kind="object", key=k, area=float(masks384[k].mean())))
                images_masked.append((f, masks384[k]))
                for c in shifted_controls(masks384[k], agents, rng, 1):
                    jobs.append(dict(frame=f, kind="object_control", key=k, area=float(c.mean())))
                    images_masked.append((f, c))
        for start in range(0, len(jobs), 32):
            batch = []
            for f, mask in images_masked[start:start + 32]:
                image = clean[f].clone()
                image[:, torch.from_numpy(mask).to(device)] = 0
                batch.append(image)
            tokens = teacher_storage(teacher, torch.stack(batch))
            frames_idx = [f for f, _ in images_masked[start:start + 32]]
            delta = cosine_change(tokens, reference[frames_idx]).cpu().numpy()  # [n, 4]
            for job, d in zip(jobs[start:start + 32], delta):
                job["delta"] = d.tolist()
        occlusion_items = jobs

        window_maps = {}
        if example:
            positions = range(0, teacher_size[0] - TEACHER_WINDOW + 1, TEACHER_STRIDE)
            for f in window_frames:
                masks = []
                for y in positions:
                    for x in positions:
                        m = torch.zeros(teacher_size[::-1], dtype=torch.bool, device=device)
                        m[y:y + TEACHER_WINDOW, x:x + TEACHER_WINDOW] = True
                        masks.append(m)
                deltas = []
                for start in range(0, len(masks), 32):
                    batch = clean[f].expand(len(masks[start:start + 32]), -1, -1, -1).clone()
                    for i, m in enumerate(masks[start:start + 32]):
                        batch[i][:, m] = 0
                    deltas.append(cosine_change(teacher_storage(teacher, batch), reference[f][None]).cpu())
                n = len(positions)
                window_maps[f] = torch.cat(deltas).reshape(n, n, slots).numpy()

    # ---- agent forward (evaluation protocol), recording the sampler noise and the head-averaged DiT attention
    batch = {key: value[None].to(device) if torch.is_tensor(value) else value for key, value in features.items()}
    recorded = {}
    original_sample = model.sample_joint

    def recording_sample(scene, ego, action_noise=None, register_noise=None):
        b = len(scene)
        if action_noise is None:  # the same draws, in the same order, as DrivoRActionRegisterModel.sample_joint
            action_noise = torch.randn(b, model.proposal_num, model.poses_num, 3, device=scene.device)
        if register_noise is None:
            register_noise = torch.randn(b, model.proposal_num, model.register_count, model.register_dim,
                                         device=scene.device)
        recorded.update(scene=scene, ego=ego, action_noise=action_noise, register_noise=register_noise)
        return original_sample(scene, ego, action_noise, register_noise)

    model.sample_joint = recording_sample
    student_capture = vra.VitRegisterAttention(backbone.native_vit)
    dit_capture = vra.DitCrossAttention(blocks, keep_step=model.num_inference_steps - 1)
    try:
        with torch.no_grad(), scene_randomness(base_seed, token, device):
            output = agent.forward(batch)
    finally:
        del model.sample_joint
        student_capture.remove()
        dit_capture.remove()
    scores = output["pdm_score"][0].float().cpu().numpy()
    selected = int(np.argmax(scores))
    proposals = output["proposals"][0].float().cpu().numpy()
    predicted = output["predicted_registers"][0].float()  # [M, 8, 4, D]
    cross = dit_capture.stacked()[:, 0, selected].float()  # [L, T, N] head-averaged, selected proposal
    student_last = student_capture.stacked()[-1, 0].float()  # [5, 5 + N]
    student_last = (student_last[:, prefix:] / student_last[:, prefix:].sum(-1, keepdim=True)).numpy()

    # ---- the selected proposal alone (M = 1, same noise): per-head maps and removal of current-frame patch tokens
    scene, ego = recorded["scene"], recorded["ego"]
    a_noise = recorded["action_noise"][:, selected:selected + 1]
    r_noise = recorded["register_noise"][:, selected:selected + 1]
    tokens_n = scene.shape[1]
    assert tokens_n == student_rows * student_cols, (tokens_n, student_rows, student_cols)
    with torch.no_grad():
        context = dit.prepare_inference_context(scene, ego)
        head_capture = DitHeadCapture(blocks, keep_step=model.num_inference_steps - 1)
        try:
            alone_action, alone_registers = sample_with_context(model, context, a_noise, r_noise)
        finally:
            head_capture.remove()
        heads = head_capture.stacked()  # [L, H, T, N] fp16 on device
        alone_error = dict(
            trajectory=float((denormalize_trajectory(alone_action)[0, 0].cpu() - output["proposals"][0, selected].float().cpu()).abs().max()),
            registers=float((alone_registers[0, 0].reshape(predicted.shape[1:]) - predicted[selected]).abs().max()),
            head_mean_vs_capture=float((heads.float().mean(1) - cross.to(heads.device)).abs().max()))

        def removal_run(drop_sets):
            """One DiT run with len(drop_sets) copies of the selected proposal; copy i cannot read drop_sets[i]."""
            m = len(drop_sets)
            mask = torch.ones(m, actions + frames * slots, tokens_n, dtype=torch.bool, device=device)
            for i, drop in enumerate(drop_sets):
                if len(drop):
                    mask[i, :, torch.as_tensor(drop, device=device)] = False
            with key_mask(blocks, mask.reshape(1, 1, m * (actions + frames * slots), tokens_n)):
                act, reg = sample_with_context(model, context, a_noise.expand(-1, m, -1, -1).contiguous(),
                                               r_noise.expand(-1, m, -1, -1).contiguous())
            return denormalize_trajectory(act)[0], reg[0].reshape(m, frames, slots, -1)

        # Objects of the current frame that are also in at least one future frame; their removable patch sets.
        current_objects = per_frame[0]["objects"]
        target_share = {}
        for f in range(1, FUTURE + 1):
            mean_map = teacher_last[f, 1:].mean(0)
            for obj in per_frame[f]["objects"].values():
                target_share.setdefault(obj["track"], []).append(float((mean_map * obj["teacher_cov"]).sum()))
        removable = {k: np.flatnonzero(obj["student_cov"] >= REMOVE_COVERAGE) for k, obj in current_objects.items()}
        occupied = np.zeros(tokens_n, bool)
        for obj in current_objects.values():
            occupied |= obj["student_cov"] > 0
        occupied_grid = occupied.reshape(student_rows, student_cols)

        def patch_controls(patches, count):
            grid = np.zeros((student_rows, student_cols), bool)
            grid.flat[patches] = True
            return [np.flatnonzero(c) for c in shifted_controls(grid, occupied_grid, rng, count, max_overlap=.1)]

        linked = [k for k, obj in current_objects.items() if obj["track"] in target_share and len(removable[k]) >= 2]
        removal_jobs = [dict(kind="reference", key=None, drop=np.zeros(0, np.int64))]
        if linked:
            focus = max(linked, key=lambda k: float(np.mean(target_share[current_objects[k]["track"]])))
            others = [k for k in linked if k != focus]
            picks = [("focus", focus)] + ([("other", others[rng.integers(len(others))])] if others else [])
            for kind, k in picks:
                removal_jobs.append(dict(kind=kind, key=k, drop=removable[k]))
                for c in patch_controls(removable[k], 2):
                    removal_jobs.append(dict(kind=kind + "_control", key=k, drop=c))
            all_agents = np.unique(np.concatenate([removable[k] for k in current_objects if len(removable[k])]))
            removal_jobs.append(dict(kind="all", key=None, drop=all_agents))
            union = np.zeros((student_rows, student_cols), bool)
            for k in current_objects:
                if len(removable[k]):
                    grid = np.zeros_like(union)
                    grid.flat[removable[k]] = True
                    shifted = shifted_controls(grid, occupied_grid | union, rng, 1, max_overlap=.1)
                    if shifted:
                        union |= shifted[0]
            if union.any():
                removal_jobs.append(dict(kind="all_control", key=None, drop=np.flatnonzero(union)))
        trajectories, registers = removal_run([job["drop"] for job in removal_jobs])
        ref_traj, ref_reg = trajectories[0], registers[0]
        for job, traj, reg in zip(removal_jobs, trajectories, registers):
            job["patches"] = int(len(job["drop"]))
            job["delta_registers"] = cosine_change(reg, ref_reg).cpu().numpy().tolist()  # [frames][slots]
            job["delta_trajectory_m"] = float((traj[:, :2] - ref_traj[:, :2]).norm(dim=-1).mean())
            job["delta_heading_rad"] = float((traj[:, 2] - ref_traj[:, 2]).abs().mean())
            job.pop("drop")
        reference_error = dict(trajectory=float((ref_traj.cpu() - denormalize_trajectory(alone_action)[0, 0].cpu()).abs().max()),
                               registers=float((ref_reg - alone_registers[0, 0].reshape(ref_reg.shape)).abs().max()))

        window = None
        if example and dit_windows:
            rows = range(0, student_rows - DIT_WINDOW + 1, DIT_STRIDE)
            cols = range(0, student_cols - DIT_WINDOW + 1, DIT_STRIDE)
            drops = []
            for r in rows:
                for c in cols:
                    g = np.zeros((student_rows, student_cols), bool)
                    g[r:r + DIT_WINDOW, c:c + DIT_WINDOW] = True
                    drops.append(np.flatnonzero(g))
            d_reg, d_traj = [], []
            for start in range(0, len(drops), DIT_WINDOW_BATCH):
                traj, reg = removal_run([np.zeros(0, np.int64)] + drops[start:start + DIT_WINDOW_BATCH])
                d_reg.append(cosine_change(reg[1:], reg[:1]).cpu())
                d_traj.append((traj[1:, :, :2] - traj[:1, :, :2]).norm(dim=-1).mean(-1).cpu())
            window = dict(registers=torch.cat(d_reg).reshape(len(rows), len(cols), frames, slots).numpy(),
                          trajectory=torch.cat(d_traj).reshape(len(rows), len(cols)).numpy())

    # ---- reduce the DiT attention onto objects and categories
    head_groups = group_maps(heads, actions, frames, slots)  # [L, H, 9, N] on device
    block_groups = group_maps(cross, actions, frames, slots)  # [L, 9, N]
    object_keys = sorted(current_objects)
    cov_objects = torch.tensor(np.stack([current_objects[k]["student_cov"] for k in object_keys])
                               if object_keys else np.zeros((0, tokens_n)), dtype=torch.float32, device=device)
    cov_categories = torch.tensor(per_frame[0]["category_student"], dtype=torch.float32, device=device)
    head_object_mass = (head_groups @ cov_objects.T).half().cpu().numpy()       # [L, H, 9, n_obj]
    head_category_mass = (head_groups @ cov_categories.T).half().cpu().numpy()  # [L, H, 9, 5]
    head_group_sum = head_groups.float().cpu()                                   # for the scene-agnostic prior

    # ---- serialise
    def object_record(obj, f):
        rec = {key: obj[key] for key in ("key", "track", "name", "group", "distance", "depth", "pixels", "xy_current", "size")}
        rec.update(relevant.get(obj["track"], {}))
        cov = obj["teacher_cov"]
        rec["teacher_area"] = float(cov.sum() / cov.size)
        rec["teacher_attention"] = [float((teacher_last[f, i] * cov).sum()) for i in range(prefix)]  # CLS, r1..r4
        rec["teacher_attention_mean"] = float((teacher_last[f, 1:].mean(0) * cov).sum())
        if f == 0:
            scov = obj["student_cov"]
            rec["student_area"] = float(scov.sum() / scov.size)
            rec["student_patches"] = int((scov >= REMOVE_COVERAGE).sum())
            rec["student_attention"] = [float((student_last[i] * scov).sum()) for i in range(prefix)]
            rec["dit_object_index"] = object_keys.index(obj["key"])
        return rec

    frames_out = []
    for f in range(FUTURE + 1):
        cat = per_frame[f]["category_teacher"]
        entry = dict(frame=f, category_area=(cat.sum(1) / cat.shape[1]).tolist(),
                     teacher_category_attention=[(teacher_last[f, i] * cat).sum(1).tolist() for i in range(prefix)],
                     objects=[object_record(obj, f) for obj in per_frame[f]["objects"].values()])
        if f == 0:
            scat = per_frame[0]["category_student"]
            entry["student_category_area"] = (scat.sum(1) / scat.shape[1]).tolist()
            entry["student_category_attention"] = [(student_last[i] * scat).sum(1).tolist() for i in range(prefix)]
        frames_out.append(entry)
    stats = dict(token=token, selected=selected, scorer_selected_score=float(scores[selected]),
                 n_objects_current=len(current_objects), ego_xy=ego_xy.tolist(), horizon=camera.horizon,
                 frames=frames_out, occlusion=occlusion_items, removal=removal_jobs,
                 checks=dict(teacher_vit_max_error=capture.max_error, student_vit_max_error=student_capture.max_error,
                             teacher_tf32_vs_fp32_max_delta=tf32_vs_fp32,
                             dit_cross_max_error=dit_capture.max_error, selected_alone_vs_batch=alone_error,
                             masked_path_reference_vs_alone=reference_error),
                 grids=dict(student=[student_rows, student_cols], teacher=[teacher_rows, teacher_cols]))
    arrays = dict(head_object_mass=head_object_mass, head_category_mass=head_category_mass,
                  block_group_maps=block_groups.half().cpu().numpy(),
                  object_keys=np.array(object_keys, np.int64),
                  object_cov=cov_objects.half().cpu().numpy())  # [n_obj, N] patch coverage on the student grid
    heavy = None
    if example:
        polygons = {f"{f}_{k}": obj["polygon"].astype(np.float32) for f in range(FUTURE + 1)
                    for k, obj in per_frame[f]["objects"].items()}
        heavy = dict(images=np.stack(images).astype(np.uint8), teacher_last=teacher_last.astype(np.float32),
                     teacher_layers=teacher_maps[:, :, 1:prefix, prefix:].mean(2).half().numpy(),  # [L, 9, P]
                     student_last=student_last.astype(np.float32), cross=cross.half().cpu().numpy(),
                     head_group_maps=head_groups.half().cpu().numpy(),
                     scene_tokens=scene[0].half().cpu().numpy(),  # [N, D] exactly what the DiT cross-attends to
                     proposals=proposals, scores=scores, selected=np.int64(selected),
                     category_student=per_frame[0]["category_student"].astype(np.float32),
                     polygon_keys=np.array(list(polygons)), **{f"poly_{key}": p for key, p in polygons.items()},
                     **{f"teacher_window_{f}": m for f, m in window_maps.items()}, **occlusion_masks)
        if window is not None:
            heavy.update(dit_window_registers=window["registers"], dit_window_trajectory=window["trajectory"])
    if heatmap:
        anns = frame_dicts[CURRENT]["anns"]
        ground = [b[2] - b[5] / 2 for b, n in zip(np.asarray(anns["gt_boxes"], np.float64).reshape(-1, 7), anns["gt_names"])
                  if n == "vehicle" and np.hypot(b[0], b[1]) < 30]
        heavy.update(
            teacher_layer_maps=teacher_maps[:, :, :prefix, prefix:].half().numpy(),  # [L, 9, CLS+4, P] mass on patches
            student_layer_maps=student_capture.stacked()[:, 0, :, prefix:].half().numpy(),  # [L, CLS+4, N]
            camera_R=camera.R, camera_t=camera.t, camera_K=camera.K,
            # [F, 4, 4] ego pose of every logged frame from now on (now, +0.5 s, ...) in the frame-0 ego coordinates
            ego_relative=np.stack([inverse @ np.asarray(d["ego2global"], np.float64) for d in frame_dicts[CURRENT:]]),
            ground_z_candidates=np.array(ground, np.float64))  # bottoms of vehicle boxes < 30 m, frame-0 ego coordinates
    return stats, arrays, heavy, head_group_sum


def selfattn_scene(token, agent, features, base_seed, device):
    """Evaluation forward (fixed per-scene seed), then the selected proposal alone with the same noise while every
    joint self-attention call is recorded."""
    model = agent._drivor_model
    dit = model.action_dit
    batch = {key: value[None].to(device) if torch.is_tensor(value) else value for key, value in features.items()}
    recorded = {}
    original_sample = model.sample_joint

    def recording_sample(scene, ego, action_noise=None, register_noise=None):
        b = len(scene)
        if action_noise is None:
            action_noise = torch.randn(b, model.proposal_num, model.poses_num, 3, device=scene.device)
        if register_noise is None:
            register_noise = torch.randn(b, model.proposal_num, model.register_count, model.register_dim,
                                         device=scene.device)
        recorded.update(scene=scene, ego=ego, action_noise=action_noise, register_noise=register_noise)
        return original_sample(scene, ego, action_noise, register_noise)

    model.sample_joint = recording_sample
    try:
        with torch.no_grad(), scene_randomness(base_seed, token, device):
            output = agent.forward(batch)
    finally:
        del model.sample_joint
    selected = int(np.argmax(output["pdm_score"][0].float().cpu().numpy()))
    a_noise = recorded["action_noise"][:, selected:selected + 1]
    r_noise = recorded["register_noise"][:, selected:selected + 1]
    with torch.no_grad():
        context = dit.prepare_inference_context(recorded["scene"], recorded["ego"])
        capture = SelfAttentionCapture()
        try:
            alone_action, _ = sample_with_context(model, context, a_noise, r_noise)
        finally:
            capture.remove()
    steps, blocks = model.num_inference_steps, len(dit.blocks)
    weights = torch.stack(capture.weights)  # [steps * blocks, heads, T, T]
    assert len(weights) == steps * blocks, (len(weights), steps, blocks)
    weights = weights.reshape(steps, blocks, *weights.shape[1:])
    error = float((denormalize_trajectory(alone_action)[0, 0].cpu() - output["proposals"][0, selected].float().cpu()).abs().max())
    return dict(head_mean=weights.mean(2).numpy().astype(np.float32),     # [steps, blocks, T, T] heads averaged
                last_step_heads=weights[-1].half().numpy(),                # [blocks, heads, T, T] last Euler step
                mask=dit.attention_mask.cpu().numpy(), selected=np.int64(selected),
                actions=np.int64(model.poses_num), token_order=np.array(dit.token_order),
                attention_mode=np.array(dit.attention_mode),
                max_error=np.float64(capture.max_error), output_scale=np.float64(capture.output_scale),
                alone_vs_batch_trajectory=np.float64(error))


def selfattn_main(args, protocol, cache_paths, tokens, out):
    todo = [t for t in tokens if not (out / f"{t}_selfattn.npz").exists()]
    print(f"self-attention, shard {args.shard_index}/{args.shard_count}: {len(tokens)} scenes, {len(todo)} to do",
          flush=True)
    if not todo:
        return
    device = torch.device("cuda")
    agent = load_agent_from_config(args.eval_dir / "code/hydra/config.yaml", device)
    os.environ["NAVSIM_OSS_SENSOR_BLOBS_PATH"] = SPLITS["test"]["oss"]
    loader = make_scene_loader("test", [log_of(cache_paths, t) for t in todo], todo, agent.get_sensor_config())
    for index, token in enumerate(todo):
        start = time.time()
        scene = loader.get_scene_from_token(token)
        restricted = restrict_cameras(scene.get_agent_input(), agent.get_sensor_config())
        features = {}
        for builder in agent.get_feature_builders():
            features.update(builder.compute_features(restricted))
        result = selfattn_scene(token, agent, features, int(protocol["base_seed"]), device)
        np.savez_compressed(out / f"{token}_selfattn.npz", **result)
        print(f"[{args.shard_index}:{index + 1}/{len(todo)}] {token} {time.time() - start:.1f}s "
              f"rebuild error {float(result['max_error']):.1e} (output scale {float(result['output_scale']):.1e}) "
              f"alone-vs-batch {float(result['alone_vs_batch_trajectory']):.1e}", flush=True)


def heatmap_main(args, protocol, cache_paths):
    """Heat-map mode: the listed scenes as example scenes plus the extra arrays; <token>.json is written last."""
    spec = json.loads(args.heatmap_scenes.read_text())
    tokens = [s["token"] for s in spec["scenes"]]
    missing = [t for t in tokens if t not in cache_paths]
    if missing:
        raise ValueError(f"tokens without a navtest metric cache: {missing[:5]}")
    out = args.output_dir / "data/heatmaps"
    out.mkdir(parents=True, exist_ok=True)
    if args.shard_index == 0 and not args.selfattn:
        (args.output_dir / "data/heatmap_run.json").write_text(json.dumps(dict(
            eval_dir=str(args.eval_dir), checkpoint=protocol.get("checkpoint"), seed_protocol=protocol,
            scenes_file=str(args.heatmap_scenes), window_frames=args.window_frames, dit_windows=not args.no_dit_windows,
            teacher_window=[TEACHER_WINDOW, TEACHER_STRIDE], dit_window=[DIT_WINDOW, DIT_STRIDE],
            remove_coverage=REMOVE_COVERAGE, min_visible_pixels=MIN_VISIBLE_PIXELS, categories=CATEGORIES),
            indent=2), encoding="utf-8")
    mine = tokens[args.shard_index::args.shard_count]
    if args.limit:
        mine = mine[:args.limit]
    if args.selfattn:
        return selfattn_main(args, protocol, cache_paths, mine, out)
    todo = [t for t in mine if not (out / f"{t}.json").exists()]
    print(f"heat maps, shard {args.shard_index}/{args.shard_count}: {len(mine)} scenes, {len(todo)} to do", flush=True)
    if not todo:
        return
    device = torch.device("cuda")
    agent = load_agent_from_config(args.eval_dir / "code/hydra/config.yaml", device)
    os.environ["NAVSIM_OSS_SENSOR_BLOBS_PATH"] = SPLITS["test"]["oss"]
    loader = make_scene_loader("test", [log_of(cache_paths, t) for t in todo], todo, agent.get_sensor_config())
    sensor_blobs = Path(os.environ["OPENSCENE_DATA_ROOT"]) / "sensor_blobs" / SPLITS["test"]["data_split"]
    for index, token in enumerate(todo):
        start = time.time()
        rng = np.random.default_rng(int(token[:8], 16))  # as in the statistics pass: the same controls
        features, images, frame_dicts, log_name = scene_frames(loader, agent, token, sensor_blobs)
        stats, arrays, heavy, _ = analyse(token, agent, features, images, frame_dicts, int(protocol["base_seed"]),
                                          device, True, args.window_frames, rng, heatmap=True,
                                          dit_windows=not args.no_dit_windows)
        stats["log"] = log_name
        np.savez_compressed(out / f"{token}.npz", **heavy, **{f"stats_{k}": v for k, v in arrays.items()})
        (out / f"{token}.json").write_text(json.dumps(stats), encoding="utf-8")
        checks = stats["checks"]
        print(f"[{args.shard_index}:{index + 1}/{len(todo)}] {token} {time.time() - start:.1f}s "
              f"objects {stats['n_objects_current']} alone-vs-batch reg {checks['selected_alone_vs_batch']['registers']:.2e} "
              f"teacher-vit {checks['teacher_vit_max_error']:.1e} student-vit {checks['student_vit_max_error']:.1e}",
              flush=True)


def main():
    args = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False  # evaluation protocol: FP32 (TF32 only inside tf32(True))
    protocol = json.loads((args.eval_dir / "seed_protocol.json").read_text())
    cache_paths = MetricCacheLoader(args.metric_cache).metric_cache_paths
    if args.heatmap_scenes is not None:
        return heatmap_main(args, protocol, cache_paths)
    examples = [t for t in args.example_tokens if t in cache_paths]
    rng_pick = random.Random(args.seed)
    stats_tokens = rng_pick.sample(sorted(set(cache_paths) - set(examples)), args.num_stats)
    tokens = examples + stats_tokens
    mine = tokens[args.shard_index::args.shard_count]
    if args.limit:
        mine = mine[:args.limit]
    out = args.output_dir
    (out / "data/stats").mkdir(parents=True, exist_ok=True)
    (out / "data/examples").mkdir(parents=True, exist_ok=True)
    if args.shard_index == 0:
        (out / "data/scenes.json").write_text(json.dumps(dict(
            eval_dir=str(args.eval_dir), checkpoint=protocol.get("checkpoint"), seed_protocol=protocol,
            examples=examples, stats=stats_tokens, seed=args.seed, window_frames=args.window_frames,
            teacher_window=[TEACHER_WINDOW, TEACHER_STRIDE], dit_window=[DIT_WINDOW, DIT_STRIDE],
            remove_coverage=REMOVE_COVERAGE, min_visible_pixels=MIN_VISIBLE_PIXELS, categories=CATEGORIES),
            indent=2), encoding="utf-8")
    todo = [t for t in mine if not (out / "data/stats" / f"{t}.json").exists()]
    print(f"shard {args.shard_index}/{args.shard_count}: {len(mine)} scenes, {len(todo)} to do", flush=True)
    if not todo:
        return
    device = torch.device("cuda")
    agent = load_agent_from_config(args.eval_dir / "code/hydra/config.yaml", device)
    os.environ["NAVSIM_OSS_SENSOR_BLOBS_PATH"] = SPLITS["test"]["oss"]
    loader = make_scene_loader("test", [log_of(cache_paths, t) for t in todo], todo, agent.get_sensor_config())
    sensor_blobs = Path(os.environ["OPENSCENE_DATA_ROOT"]) / "sensor_blobs" / SPLITS["test"]["data_split"]
    # Running sum of the per-head group maps (the scene-agnostic attention prior). A scene's JSON is written only after
    # the prior that includes it is on disk, so a killed shard resumes without double counting.
    prior_path = out / "data" / f"head_prior_shard{args.shard_index}.pt"
    prior = (torch.load(prior_path, weights_only=True) if prior_path.exists()
             else dict(sum=None, count=0, tokens=[]))
    pending = []
    for index, token in enumerate(todo):
        start = time.time()
        example = token in examples
        rng = np.random.default_rng(int(token[:8], 16))
        features, images, frame_dicts, log_name = scene_frames(loader, agent, token, sensor_blobs)
        stats, arrays, heavy, head_sum = analyse(token, agent, features, images, frame_dicts,
                                                 int(protocol["base_seed"]), device, example, args.window_frames, rng)
        stats["log"], stats["example"] = log_name, example
        np.savez_compressed(out / "data/stats" / f"{token}.npz", **arrays)
        if heavy is not None:
            np.savez_compressed(out / "data/examples" / f"{token}.npz", **heavy)
        prior["sum"] = head_sum.float() if prior["sum"] is None else prior["sum"] + head_sum.float()
        prior["count"] += 1
        prior["tokens"].append(token)
        pending.append((token, stats))
        if len(pending) == 10 or index == len(todo) - 1:
            torch.save(prior, prior_path)
            for done, done_stats in pending:
                (out / "data/stats" / f"{done}.json").write_text(json.dumps(done_stats), encoding="utf-8")
            pending.clear()
        checks = stats["checks"]
        print(f"[{args.shard_index}:{index + 1}/{len(todo)}] {token}{' (example)' if example else ''} "
              f"{time.time() - start:.1f}s objects {stats['n_objects_current']} "
              f"alone-vs-batch traj {checks['selected_alone_vs_batch']['trajectory']:.2e} "
              f"reg {checks['selected_alone_vs_batch']['registers']:.2e} "
              f"masked-ref {checks['masked_path_reference_vs_alone']['registers']:.2e}", flush=True)


if __name__ == "__main__":
    main()
