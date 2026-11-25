"""Frozen nuScenes GT, CAN bus and metrics from FastWam_re (2026-11-23).

Only model-independent helpers are copied; coordinates and scoring are verbatim.
See reference_provenance.json in the evaluation output for hashes.
"""
from __future__ import annotations
import json
import math
import re
import time
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any, Optional
import numpy as np
import torch
from PIL import Image, ImageDraw
_EVAL_HORIZON_S = 3.0
_TARGET_FPS = 2.0
_NUM_SCORE_POINTS = 6


@dataclass
class _NuScenesTokenState:
    token: str
    timestamp_s: float
    timestamp_us: int
    ego_x: float
    ego_y: float
    ego_yaw: float
    image_path: str  # OSS-relative key, e.g. "samples/CAM_FRONT/....jpg"
    ann_boxes: list = field(default_factory=list)  # (cx, cy, cz, yaw, l, w, category_name)
    # Camera calibration (CAM_FRONT) for projecting trajectories onto the front view (viz only).
    camera_intrinsics: Optional[np.ndarray] = None  # [3,3]
    cam2ego_rotation: Optional[np.ndarray] = None  # [3,3] camera->ego
    cam2ego_translation: Optional[np.ndarray] = None  # [3] camera->ego


@dataclass
class _NuScenesSceneCache:
    scene_name: str
    token_states: list
    timestamps_s: np.ndarray


def _load_nuscenes_devkit():
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.splits import get_scenes_of_split
    from nuscenes.eval.common.utils import quaternion_yaw
    from pyquaternion import Quaternion

    return Quaternion, NuScenes, get_scenes_of_split, quaternion_yaw


def _parse_horizons_s(raw: str) -> list[float]:
    chunks = re.split(r"[,\s]+", str(raw).strip())
    horizons: list[float] = []
    for chunk in chunks:
        if not chunk:
            continue
        value = float(chunk)
        if value <= 0:
            raise ValueError(f"horizon must be > 0, got {value}")
        horizons.append(value)
    if not horizons:
        raise ValueError(f"Invalid metric_horizons_s: {raw!r}")
    horizons = sorted(horizons)
    deduped: list[float] = []
    for h in horizons:
        if not deduped or abs(deduped[-1] - h) > 1e-6:
            deduped.append(h)
    return deduped


def _format_horizon_label(horizon_s: float) -> str:
    rounded = int(round(float(horizon_s)))
    if abs(float(horizon_s) - float(rounded)) <= 1e-6:
        return f"{rounded}s"
    label = f"{float(horizon_s):.3f}".rstrip("0").rstrip(".").replace(".", "p")
    return f"{label}s"


def _interp_xyh_at_horizon(traj_xyh: np.ndarray, times_s: np.ndarray, horizon_s: float) -> Optional[np.ndarray]:
    traj_xyh = np.asarray(traj_xyh, dtype=np.float32)
    times_s = np.asarray(times_s, dtype=np.float64)
    if traj_xyh.ndim != 2 or traj_xyh.shape[0] == 0 or traj_xyh.shape[1] < 3:
        return None
    if times_s.ndim != 1 or times_s.shape[0] != traj_xyh.shape[0]:
        return None
    if horizon_s < float(times_s[0]) - 1e-6 or horizon_s > float(times_s[-1]) + 1e-6:
        return None
    x = float(np.interp(horizon_s, times_s, traj_xyh[:, 0]))
    y = float(np.interp(horizon_s, times_s, traj_xyh[:, 1]))
    yaw_unwrapped = np.unwrap(traj_xyh[:, 2].astype(np.float64))
    yaw = float(np.interp(horizon_s, times_s, yaw_unwrapped))
    yaw = float(np.arctan2(np.sin(yaw), np.cos(yaw)))
    return np.array([x, y, yaw], dtype=np.float32)


def _resample_xyh(traj_xyh: np.ndarray, times_s: np.ndarray, target_times_s: np.ndarray) -> np.ndarray:
    """Interpolate an XY-heading trajectory onto explicit target times."""
    target_times_s = np.asarray(target_times_s, dtype=np.float64)
    if target_times_s.ndim != 1 or target_times_s.shape[0] == 0:
        raise ValueError(f"target_times_s must be a non-empty vector, got {target_times_s.shape}")
    sampled: list[np.ndarray] = []
    for target_time_s in target_times_s.tolist():
        pose = _interp_xyh_at_horizon(traj_xyh, times_s, float(target_time_s))
        if pose is None:
            raise ValueError(
                f"Trajectory does not cover target time {target_time_s:.6f}s; "
                f"available=[{float(np.min(times_s)):.6f}, {float(np.max(times_s)):.6f}]s."
            )
        sampled.append(pose)
    return np.stack(sampled, axis=0).astype(np.float32, copy=False)


def _build_local_xyh(global_xyh: np.ndarray, anchor_xyh: np.ndarray) -> np.ndarray:
    gx = np.asarray(global_xyh[:, 0], dtype=np.float64)
    gy = np.asarray(global_xyh[:, 1], dtype=np.float64)
    gyaw = np.asarray(global_xyh[:, 2], dtype=np.float64)
    ax, ay, ayaw = float(anchor_xyh[0]), float(anchor_xyh[1]), float(anchor_xyh[2])
    c, s = math.cos(-ayaw), math.sin(-ayaw)
    dx, dy = gx - ax, gy - ay
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    lyaw = np.arctan2(np.sin(gyaw - ayaw), np.cos(gyaw - ayaw))
    return np.stack([lx, ly, lyaw], axis=-1).astype(np.float32)


def _resolve_annotation_category_name(*, nusc, ann, instance_category_cache) -> str:
    category_name = str(ann.get("category_name", "") or "")
    if category_name:
        return category_name
    instance_token = str(ann.get("instance_token", "") or "")
    if not instance_token:
        return ""
    if instance_token in instance_category_cache:
        return instance_category_cache[instance_token]
    resolved = ""
    try:
        instance_rec = nusc.get("instance", instance_token)
        category_token = str(instance_rec.get("category_token", "") or "")
        if category_token:
            category_rec = nusc.get("category", category_token)
            resolved = str(category_rec.get("name", "") or "")
    except Exception:
        resolved = ""
    instance_category_cache[instance_token] = resolved
    return resolved


def _build_nuscenes_scene_cache(*, nusc, scene_name, camera_name, quaternion_ctor, quaternion_yaw_fn) -> _NuScenesSceneCache:
    """Build per-frame ego poses + agent boxes for one scene. Modified from the reference to keep
    the OSS-relative image key (``sd['filename']``) instead of a local path join, and to store the
    ego-pose timestamp (µs) for CAN-bus lookup, plus camera calibration for visualization."""
    scene_recs = [s for s in nusc.scene if s.get("name") == scene_name]
    if len(scene_recs) == 0:
        raise RuntimeError(f"scene not found in nuScenes metadata: {scene_name}")
    scene_rec = scene_recs[0]
    instance_category_cache: dict[str, str] = {}

    states: list[_NuScenesTokenState] = []
    sample_token = scene_rec["first_sample_token"]
    while sample_token:
        sample = nusc.get("sample", sample_token)
        if camera_name not in sample["data"]:
            raise RuntimeError(f"camera={camera_name} missing in sample={sample_token} scene={scene_name}")
        sd = nusc.get("sample_data", sample["data"][camera_name])
        ego_pose = nusc.get("ego_pose", sd["ego_pose_token"])
        q_ego = quaternion_ctor(ego_pose["rotation"])
        ego_yaw = float(quaternion_yaw_fn(q_ego))
        ego_x, ego_y, _ego_z = [float(v) for v in ego_pose["translation"]]

        # Camera calibration for front-view projection (viz only); tolerate missing fields.
        camera_intrinsics = cam2ego_rotation = cam2ego_translation = None
        try:
            calib = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
            k = np.asarray(calib.get("camera_intrinsic"), dtype=np.float64)
            if k.ndim == 2 and k.shape[0] >= 3 and k.shape[1] >= 3:
                camera_intrinsics = k[:3, :3]
                cam2ego_rotation = np.asarray(quaternion_ctor(calib["rotation"]).rotation_matrix, dtype=np.float64)
                cam2ego_translation = np.asarray(calib["translation"], dtype=np.float64).reshape(-1)[:3]
        except Exception:
            camera_intrinsics = cam2ego_rotation = cam2ego_translation = None

        ann_boxes: list = []
        for ann_token in sample["anns"]:
            ann = nusc.get("sample_annotation", ann_token)
            category_name = _resolve_annotation_category_name(
                nusc=nusc, ann=ann, instance_category_cache=instance_category_cache
            )
            cx, cy, cz = [float(v) for v in ann["translation"]]
            w, l, _h = [float(v) for v in ann["size"]]
            q_ann = quaternion_ctor(ann["rotation"])
            ann_yaw = float(quaternion_yaw_fn(q_ann))
            ann_boxes.append((cx, cy, cz, ann_yaw, l, w, category_name))

        ego_timestamp_us = int(ego_pose["timestamp"])
        states.append(
            _NuScenesTokenState(
                token=str(sample_token),
                timestamp_s=float(ego_timestamp_us) / 1e6,
                timestamp_us=ego_timestamp_us,
                ego_x=ego_x,
                ego_y=ego_y,
                ego_yaw=ego_yaw,
                image_path=str(sd["filename"]),
                ann_boxes=ann_boxes,
                camera_intrinsics=camera_intrinsics,
                cam2ego_rotation=cam2ego_rotation,
                cam2ego_translation=cam2ego_translation,
            )
        )
        sample_token = sample["next"]

    if len(states) == 0:
        raise RuntimeError(f"empty scene: {scene_name}")
    timestamps_s = np.asarray([s.timestamp_s for s in states], dtype=np.float64)
    return _NuScenesSceneCache(scene_name=scene_name, token_states=states, timestamps_s=timestamps_s)


_BEV_X_MIN_M, _BEV_X_MAX_M = -50.0, 50.0


_BEV_Y_MIN_M, _BEV_Y_MAX_M = -50.0, 50.0


_BEV_LEGACY_RES_M = 0.1


_LEGACY_EGO_FRONT_SHIFT_M = 0.5 + 0.985793


def _bev_dims(bev_res_m: float) -> tuple[int, int]:
    bev_w = int(round((_BEV_X_MAX_M - _BEV_X_MIN_M) / float(bev_res_m)))
    bev_h = int(round((_BEV_Y_MAX_M - _BEV_Y_MIN_M) / float(bev_res_m)))
    return bev_w, bev_h


def _global_xy_yaw_to_local(x_global, y_global, yaw_global, anchor_x, anchor_y, anchor_yaw):
    c, s = math.cos(-float(anchor_yaw)), math.sin(-float(anchor_yaw))
    dx, dy = float(x_global) - float(anchor_x), float(y_global) - float(anchor_y)
    x_local = c * dx - s * dy
    y_local = s * dx + c * dy
    yaw_local = float(np.arctan2(np.sin(float(yaw_global) - float(anchor_yaw)), np.cos(float(yaw_global) - float(anchor_yaw))))
    return float(x_local), float(y_local), float(yaw_local)


def _oriented_box_corners(center_x, center_y, yaw, length, width):
    half_l, half_w = float(length) * 0.5, float(width) * 0.5
    corners_local = np.asarray(
        [[half_l, half_w], [half_l, -half_w], [-half_l, -half_w], [-half_l, half_w]], dtype=np.float64
    )
    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    rot = np.asarray([[c, -s], [s, c]], dtype=np.float64)
    corners = corners_local @ rot.T
    corners[:, 0] += float(center_x)
    corners[:, 1] += float(center_y)
    return [(float(x), float(y)) for x, y in corners]


def _ego_box_corners_from_rear_axle(rear_x, rear_y, yaw, length, width, *, front_shift_m):
    cx = float(rear_x) + float(front_shift_m) * math.cos(float(yaw))
    cy = float(rear_y) + float(front_shift_m) * math.sin(float(yaw))
    return _oriented_box_corners(cx, cy, yaw, length, width)


def _to_bev_pixels(poly_xy, *, bev_res_m):
    pixels = []
    for x_m, y_m in poly_xy:
        px = (float(x_m) - _BEV_X_MIN_M) / float(bev_res_m)
        py = (float(y_m) - _BEV_Y_MIN_M) / float(bev_res_m)
        pixels.append((float(px), float(py)))
    return pixels


def _build_bev_occupancy_from_future_states(future_states, *, anchor_x, anchor_y, anchor_yaw, bev_res_m) -> np.ndarray:
    bev_w, bev_h = _bev_dims(bev_res_m)
    if len(future_states) == 0:
        return np.zeros((0, bev_h, bev_w), dtype=np.bool_)
    occupancy = np.zeros((len(future_states), bev_h, bev_w), dtype=np.bool_)
    for step_idx, state in enumerate(future_states):
        img = Image.new("1", (bev_w, bev_h), 0)
        drawer = ImageDraw.Draw(img)
        for (bx, by, _bz, byaw, bl, bw, _category_name) in state.ann_boxes:
            lx, ly, lyaw = _global_xy_yaw_to_local(bx, by, byaw, anchor_x, anchor_y, anchor_yaw)
            box_poly = _oriented_box_corners(lx, ly, lyaw, float(bl), float(bw))
            drawer.polygon(_to_bev_pixels(box_poly, bev_res_m=bev_res_m), fill=1, outline=1)
        occupancy[step_idx] = np.asarray(img, dtype=np.uint8) > 0
    return occupancy


def _compute_policy_bev_collision_flags(traj_local_xy, occupancy, *, ego_length_m, ego_width_m, bev_res_m, ego_front_shift_m) -> np.ndarray:
    traj_local_xy = np.asarray(traj_local_xy, dtype=np.float64)
    n_steps = int(min(traj_local_xy.shape[0], occupancy.shape[0]))
    bev_w, bev_h = _bev_dims(bev_res_m)
    flags = np.full(n_steps, np.nan, dtype=np.float32)
    prev = np.zeros(2, dtype=np.float64)
    for step_idx in range(n_steps):
        curr = traj_local_xy[step_idx]
        if not np.isfinite(curr).all():
            continue
        delta = curr - prev
        yaw = 0.0 if float(np.linalg.norm(delta)) < 1.0 else float(np.arctan2(float(delta[1]), float(delta[0])))
        ego_poly = _ego_box_corners_from_rear_axle(
            float(curr[0]), float(curr[1]), yaw, float(ego_length_m), float(ego_width_m), front_shift_m=float(ego_front_shift_m)
        )
        ego_img = Image.new("1", (bev_w, bev_h), 0)
        ImageDraw.Draw(ego_img).polygon(_to_bev_pixels(ego_poly, bev_res_m=bev_res_m), fill=1, outline=1)
        ego_mask = np.asarray(ego_img, dtype=np.uint8) > 0
        flags[step_idx] = 1.0 if bool(np.any(np.logical_and(ego_mask, occupancy[step_idx]))) else 0.0
        prev = curr
    return flags


def _compute_collision_percent_with_horizon(*, pred_step_collision, gt_step_collision, future_times_s, horizon_s) -> float:
    horizon_indices = np.where(future_times_s <= float(horizon_s) + 1e-6)[0]
    if horizon_indices.size <= 0:
        return float("nan")
    coll_values = []
    for step_idx in horizon_indices.tolist():
        pred_coll = float(pred_step_collision[step_idx])
        if not np.isfinite(pred_coll):
            continue
        if float(gt_step_collision[step_idx]) > 0.5:  # don't penalize where GT itself collides
            pred_coll = 0.0
        coll_values.append(pred_coll)
    if len(coll_values) <= 0:
        return float("nan")
    return float(np.mean(np.asarray(coll_values, dtype=np.float32)) * 100.0)


def _compute_l2_vad_with_horizon(*, pred_step_xy_local, gt_step_xy_local, future_times_s, horizon_s) -> float:
    horizon_indices = np.where(future_times_s <= float(horizon_s) + 1e-6)[0]
    if horizon_indices.size <= 0:
        return float("nan")
    l2_vals = []
    for step_idx in horizon_indices.tolist():
        if step_idx >= int(pred_step_xy_local.shape[0]) or step_idx >= int(gt_step_xy_local.shape[0]):
            continue
        pred_xy = np.asarray(pred_step_xy_local[step_idx], dtype=np.float64)
        gt_xy = np.asarray(gt_step_xy_local[step_idx], dtype=np.float64)
        if pred_xy.shape[0] < 2 or gt_xy.shape[0] < 2:
            continue
        if not np.isfinite(pred_xy).all() or not np.isfinite(gt_xy).all():
            continue
        l2_vals.append(float(np.linalg.norm(pred_xy[:2] - gt_xy[:2])))
    if len(l2_vals) <= 0:
        return float("nan")
    return float(np.mean(np.asarray(l2_vals, dtype=np.float32)))


class _OssImageReader:
    """Minimal oss2 reader (lazy per-bucket, retry loop) for nuScenes CAM_FRONT images.

    Modeled on Qwen3.5-driving/tools/openscene_occ_processing/oss_utils.py. Full object key is
    ``oss://{bucket}/{root_prefix}/{filename}`` where ``filename`` is the devkit's ``sd['filename']``
    (e.g. ``samples/CAM_FRONT/....jpg``)."""

    def __init__(self, oss_config_path: str, bucket: str, root_prefix: str):
        import oss2  # local import: only ranks that read images need oss2

        with open(oss_config_path, encoding="utf-8") as fin:
            self.config = json.load(fin)
        self._oss2 = oss2
        self.bucket_name = str(bucket)
        self.root_prefix = str(root_prefix).strip("/")
        self._bucket = None

    def _get_bucket(self):
        if self._bucket is None:
            meta = self.config[self.bucket_name]
            auth = self._oss2.Auth(meta["access_key_id"], meta["access_key_secret"])
            self._bucket = self._oss2.Bucket(auth, meta["endpoint"], self.bucket_name)
        return self._bucket

    def read_image(self, filename: str, retries: int = 10) -> Image.Image:
        key = f"{self.root_prefix}/{str(filename).lstrip('/')}"
        last_exc: Optional[Exception] = None
        for _ in range(retries):
            try:
                data = self._get_bucket().get_object(key).read()
                return Image.open(BytesIO(data)).convert("RGB")
            except Exception as exc:  # transient OSS errors -> retry
                last_exc = exc
                time.sleep(0.1)
        raise RuntimeError(f"OSS read failed for oss://{self.bucket_name}/{key}: {last_exc}")


class _CanBusProprio:
    """Read ego-frame velocity/acceleration from the nuScenes CAN bus ``pose`` stream.

    Per scene we cache the sorted ``pose`` messages and bisect to the nearest by ``utime``. ``vel``
    and ``accel`` are already in the ego (vehicle) frame; ``accel[2]`` carries gravity so we keep
    only ``[:2]`` (forward, left), matching NavSim's 2-dim ego velocity/acceleration. Scenes on the
    CAN blacklist (or otherwise missing) fall back to zeros (counted)."""

    def __init__(self, dataroot: str):
        from nuscenes.can_bus.can_bus_api import NuScenesCanBus

        self._can = NuScenesCanBus(dataroot=str(dataroot))
        self._cache: dict[str, Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        self._errors: dict[str, str] = {}
        self.num_fallback = 0

    def _scene_poses(self, scene_name: str):
        if scene_name not in self._cache:
            try:
                msgs = self._can.get_messages(scene_name, "pose")
                if not msgs:
                    raise ValueError("empty CAN pose stream")
                msgs = sorted(msgs, key=lambda m: int(m["utime"]))
                utimes = np.asarray([int(m["utime"]) for m in msgs], dtype=np.int64)
                vel = np.asarray([m["vel"][:2] for m in msgs], dtype=np.float32)
                accel = np.asarray([m["accel"][:2] for m in msgs], dtype=np.float32)
                self._cache[scene_name] = (utimes, vel, accel)
            except Exception as exc:
                self._cache[scene_name] = None
                self._errors[scene_name] = f"{type(exc).__name__}: {exc}"
        return self._cache[scene_name]

    def lookup(self, scene_name: str, timestamp_us: int) -> tuple[np.ndarray, np.ndarray, Optional[str]]:
        entry = self._scene_poses(scene_name)
        if entry is None:
            self.num_fallback += 1
            return (
                np.zeros(2, dtype=np.float32),
                np.zeros(2, dtype=np.float32),
                self._errors.get(scene_name, "CAN pose stream unavailable"),
            )
        utimes, vel, accel = entry
        idx = int(np.searchsorted(utimes, int(timestamp_us), side="left"))
        if idx <= 0:
            j = 0
        elif idx >= len(utimes):
            j = len(utimes) - 1
        else:
            j = idx if abs(utimes[idx] - timestamp_us) < abs(utimes[idx - 1] - timestamp_us) else idx - 1
        return vel[j].copy(), accel[j].copy(), None


def _command_from_future(future_local_xyh: np.ndarray, lateral_threshold_m: float) -> np.ndarray:
    """4-dim driving command from the official future ego trajectory's final lateral offset
    (y+, left). Order matches NavSimVideoDataset._one_hot_to_cmd: [left, straight, right, unknown]."""
    cmd = np.zeros(4, dtype=np.float32)
    if future_local_xyh.ndim != 2 or future_local_xyh.shape[0] == 0:
        cmd[1] = 1.0
        return cmd
    final_lateral = float(future_local_xyh[-1, 1])
    if final_lateral > float(lateral_threshold_m):
        cmd[0] = 1.0  # left
    elif final_lateral < -float(lateral_threshold_m):
        cmd[2] = 1.0  # right
    else:
        cmd[1] = 1.0  # straight
    return cmd


def _build_proprio(
    can: _CanBusProprio,
    scene_name: str,
    anchor_state: _NuScenesTokenState,
    future_local_xyh: np.ndarray,
    lateral_threshold_m: float,
) -> tuple[torch.Tensor, Optional[str]]:
    # Deliberately use the ego-pose timestamp, not CAM_FRONT sample_data time.
    velocity, acceleration, fallback_reason = can.lookup(scene_name, anchor_state.timestamp_us)
    command = _command_from_future(future_local_xyh, lateral_threshold_m)
    proprio = np.concatenate([velocity, acceleration, command], axis=0).astype(np.float32)  # [8]
    return torch.from_numpy(proprio), fallback_reason


def _project_ego_xy_to_image(
    local_xy: np.ndarray, intrinsics: np.ndarray, cam2ego_r: np.ndarray, cam2ego_t: np.ndarray,
    image_h: int, image_w: int, eps: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Project ego-frame ground-plane points (x-fwd, y-left, z=0) onto the CAM_FRONT image.

    ego->cam is the inverse of the camera->ego extrinsics: for row vectors
    ``p_cam = (p_ego - t_cam2ego) @ R_cam2ego``, then ``K @ p_cam`` and divide by depth."""
    local_xy = np.asarray(local_xy, dtype=np.float64)
    if local_xy.ndim != 2 or local_xy.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.bool_)
    pts_ego = np.concatenate([local_xy[:, :2], np.zeros((local_xy.shape[0], 1))], axis=1)  # z=0 (ground)
    pts_cam = (pts_ego - cam2ego_t[None, :]) @ cam2ego_r
    pts_img_h = pts_cam @ intrinsics.T
    depth = pts_img_h[:, 2]
    safe = np.maximum(depth, eps)
    pts_img = pts_img_h[:, :2] / safe[:, None]
    valid = (
        (depth > eps)
        & (pts_img[:, 0] >= 0.0) & (pts_img[:, 0] <= max(0, image_w - 1))
        & (pts_img[:, 1] >= 0.0) & (pts_img[:, 1] <= max(0, image_h - 1))
        & np.isfinite(pts_img).all(axis=1)
    )
    return pts_img.astype(np.float32), valid.astype(np.bool_)


def _draw_projected_polyline(draw, points, valid_mask, *, color, width, radius) -> None:
    for i in range(1, points.shape[0]):
        if bool(valid_mask[i - 1]) and bool(valid_mask[i]):
            draw.line([tuple(points[i - 1]), tuple(points[i])], fill=color, width=max(1, int(width)))
    for i in range(points.shape[0]):
        if bool(valid_mask[i]):
            x, y = float(points[i, 0]), float(points[i, 1])
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)


def _save_projection_viz(
    *, image: Image.Image, anchor_state: _NuScenesTokenState, pred_xy: np.ndarray, gt_xy: np.ndarray,
    out_path: Path, token: str, l2_3s: Optional[float],
) -> bool:
    """Overlay GT (green) and predicted (red) trajectories on the current CAM_FRONT frame.

    Both trajectories are ego-frame x-fwd/y-left; the ego origin (0,0) is prepended so each polyline
    starts at the vehicle. Returns False if the frame has no usable camera calibration."""
    if anchor_state.camera_intrinsics is None or anchor_state.cam2ego_rotation is None or anchor_state.cam2ego_translation is None:
        return False
    out = image.convert("RGB").copy()
    h, w = out.height, out.width
    draw = ImageDraw.Draw(out)
    anchor = np.zeros((1, 2), dtype=np.float32)
    intr, r, t = anchor_state.camera_intrinsics, anchor_state.cam2ego_rotation, anchor_state.cam2ego_translation
    width = max(2, int(round(w / 320)))
    radius = max(2, int(round(width * 1.2)))
    for xy, color in ((gt_xy, (44, 160, 44)), (pred_xy, (214, 39, 40))):  # GT green, pred red
        if xy is None or len(xy) == 0:
            continue
        line = np.concatenate([anchor, np.asarray(xy, dtype=np.float32)[:, :2]], axis=0)
        proj, valid = _project_ego_xy_to_image(line, intr, r, t, h, w)
        _draw_projected_polyline(draw, proj, valid, color=color, width=width, radius=radius)
    label = f"GT=green  Pred=red  token={token[:12]}"
    if l2_3s is not None and np.isfinite(l2_3s):
        label += f"  L2@3s={l2_3s:.2f}m"
    draw.text((10, 10), label, fill=(255, 255, 0))
    out.save(out_path)
    return True


def _select_future_states(
    cache: _NuScenesSceneCache,
    anchor_idx: int,
    *,
    min_future_points: int = _NUM_SCORE_POINTS,
    horizon_s: float = _EVAL_HORIZON_S,
) -> list[_NuScenesTokenState]:
    """Return enough future states to provide N points and bracket the requested horizon."""
    if min_future_points <= 0 or horizon_s <= 0:
        raise ValueError("min_future_points and horizon_s must be positive")
    states = cache.token_states
    min_end_idx = int(anchor_idx) + int(min_future_points)
    if anchor_idx < 0 or min_end_idx >= len(states):
        return []
    anchor_time_s = float(states[anchor_idx].timestamp_s)
    horizon_end_idx = int(
        np.searchsorted(cache.timestamps_s, anchor_time_s + float(horizon_s) - 1e-6, side="left")
    )
    end_idx = max(min_end_idx, horizon_end_idx)
    if end_idx >= len(states):
        return []
    return states[anchor_idx + 1 : end_idx + 1]


def _build_sample_refs(
    scene_caches: list[_NuScenesSceneCache],
    *,
    min_future_points: int = _NUM_SCORE_POINTS,
    horizon_s: float = _EVAL_HORIZON_S,
) -> list[tuple[int, int]]:
    """Keep every current-frame anchor with six points and real-time 3s coverage."""
    sample_refs: list[tuple[int, int]] = []
    for scene_idx, cache in enumerate(scene_caches):
        for anchor_idx in range(len(cache.token_states)):
            if _select_future_states(
                cache,
                anchor_idx,
                min_future_points=min_future_points,
                horizon_s=horizon_s,
            ):
                sample_refs.append((scene_idx, anchor_idx))
    return sample_refs

