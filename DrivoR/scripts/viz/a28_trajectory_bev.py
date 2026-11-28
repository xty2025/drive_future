"""A28 trajectories on mined navtest situations, drawn with the official NAVSIM BEV renderer.

A28 = DrivoR Action-DiT with future registers (navtrain repeat, navtest PDMS 94.04). Every panel is drawn with the
unchanged official primitives of navsim/visualization (add_configured_bev_on_ax, add_trajectory_to_bev_ax,
configure_bev_ax, configure_ax, BEV_PLOT_CONFIG, the 3x3 camera layout of plot_cameras_frame_with_agent); the
trajectory is the one the evaluation scored, recomputed with its per-scene seed and verified against its CSV.

Stages (run_a28_trajectory_bev.sh runs them in this order; each one resumes):
  mine    CPU. Features of every navtest scene from the scene pickles and the nuPlan map: GT future (heading change,
          lateral offset, speed profile), driving command, annotations (agents near the path, lead vehicle, cut-ins,
          oncoming traffic, cones/barriers), intersections, lane connectors (turn type, traffic lights), car parks,
          lane changes. Categories are rules on these features; failure categories use the evaluation CSV. Scenes
          are drawn per category with a seeded RNG -> data/scene_features.csv, data/selection.json.
  infer   GPU. A28 exactly as the evaluation ran it: the saved hydra config, one scene per forward inside
          scene_randomness(base seed, token), precision 32-true -> data/infer/<token>.npz (64 proposals, ranking
          score, selected trajectory, and the evaluation's own dumped trajectory for comparison).
  score   CPU. Official PDMS (navsim.evaluate.pdm_score.pdm_score, evaluation simulator/scorer config) of the selected
          trajectory against its CSV row; pairwise official PDMS of the 64 proposals and the human GT ->
          data/scores/<token>.json, data/verification.csv. Fails if any recomputed sub-score differs from the CSV.
  render  CPU. <type>/panels/<category>/*.png (single high-resolution figures), <type>/montage/*.png, index.html,
          README.md.
  front   CPU add-on after render (no inference, no re-rendering). d_front_camera_current/panels/<category>/
          NN_<token>.jpg: the front camera CAM_F0 of the BEV's current frame, the original sensor-blob JPEG copied
          byte for byte (1920x1080), with checks that tie it to that frame -> data/front_camera_check.csv/json;
          d_front_camera_current/montage/<category>.png (front view next to the (a) panel); refreshes index.html and
          README.md.
"""

import argparse
import hashlib
import html
import json
import lzma
import math
import multiprocessing
import os
import pickle
import random
import shutil
import time
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from pyquaternion import Quaternion
from shapely.geometry import LineString, Point

from visualize_proposals_bev import DRIVOR_ROOT, PROJECT_ROOT, resolve_caller_paths

EVAL_DIR = DRIVOR_ROOT / ("exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_repeat/"
                          "gapfill_a28_repeat_seed2_20261106_123415")
EVAL_CSV = "2026.11.07.12.53.11.csv"
# run_pdm_score_multi_gpu.py dumps every predicted trajectory to $SUBSCORE_PATH/navsim1_pdm_scores/<experiment>/;
# this is the dump of the same run (started 2026.11.07 11:54:56, see its run_pdm_score_multi_gpu.log).
EVAL_DUMP = DRIVOR_ROOT / ("exp/action_dit_method17_gapfill/navsim1_pdm_scores/eval_navtest_drivoR_gapfill_a28_repeat/"
                           "2026.11.07.11.54.56.pkl")
METRIC_CACHE = PROJECT_ROOT / "data/metric_cache_navtest"
PDM_FIELDS = ("no_at_fault_collisions", "drivable_area_compliance", "ego_progress", "time_to_collision_within_bound",
              "comfort", "driving_direction_compliance", "score")
SHORT = {"no_at_fault_collisions": "NC", "drivable_area_compliance": "DAC", "ego_progress": "EP",
         "time_to_collision_within_bound": "TTC", "comfort": "C", "driving_direction_compliance": "DDC",
         "score": "PDMS"}

HISTORY, FUTURE = 4, 10          # navtest scene filter: 4 history frames (index 3 = current), 10 future frames
CURRENT, POSES = HISTORY - 1, 8  # the evaluated trajectory: 8 poses at 0.5 s (4 s)
COMMANDS = ("LEFT", "STRAIGHT", "RIGHT", "UNKNOWN")  # driving_command one-hot order (checked in the mining report)
VRU = ("pedestrian", "bicycle")
STATIC = ("traffic_cone", "barrier", "czone_sign")
MIN_GAP_S = 10.0                 # selected scenes of one log are at least this far apart
LANE_CHANGE_MIN_M = 2.0          # a lane change must carry the ego this far across within the 4 s
DEG = 180.0 / math.pi


def wrap(angle):
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


# ============================================================================ categories
# (name, title in figures, rule as text). The rules themselves are in category_masks(); failure categories (fail_*)
# are the only ones that read A28's results.
CATEGORIES = (
    ("left_turn", "Left turn", "30 deg <= heading change at 4 s < 120 deg, GT path >= 8 m, path in an intersection "
     "or on a LEFT lane connector"),
    ("right_turn", "Right turn", "-120 deg < heading change at 4 s <= -30 deg, GT path >= 8 m, path in an "
     "intersection or on a RIGHT lane connector"),
    ("u_turn_sharp", "U-turn / sharp turn", "|heading change| within 5 s >= 100 deg, or a U-TURN lane connector on "
     "the GT path"),
    ("straight_low_speed", "Straight, low speed", "|heading change| < 5 deg, |lateral offset| < 1 m, mean speed "
     "1.5-7 m/s, speed >= 1 m/s at 0 s and 4 s, no lane change"),
    ("straight_high_speed", "Straight, high speed", "|heading change| < 5 deg, |lateral offset| < 1.5 m, speed >= "
     "11 m/s at 0 s (the navtest 95th percentile is 10.9 m/s, its maximum 15.2 m/s) and >= 10 m/s at 4 s, no lane "
     "change"),
    ("lane_change_left", "Lane change left", "GT path moves to the left neighbour lane of the same lane group "
     "(nuPlan map) and >= 2 m across toward it within 4 s, |heading change| < 25 deg, speed >= 3 m/s"),
    ("lane_change_right", "Lane change right", "GT path moves to the right neighbour lane of the same lane group "
     "(nuPlan map) and >= 2 m across toward it within 4 s, |heading change| < 25 deg, speed >= 3 m/s"),
    ("intersection_traffic_light", "Intersection with traffic light, straight through", "GT path >= 10 m through "
     "an intersection, |heading change| < 20 deg, a lane connector on the path has traffic-light stop lines or a "
     "traffic-light status in the current frame"),
    ("intersection_no_traffic_light", "Intersection without traffic light, straight through", "GT path >= 10 m "
     "through an intersection on lane connectors, |heading change| < 20 deg, no traffic light on any path connector"),
    ("start_from_standstill", "Start from standstill", "speed <= 0.3 m/s at 0 s, >= 2.5 m/s at 4 s, GT path >= 3 m"),
    ("stopping", "Stopping", "speed >= 4 m/s at 0 s, <= 0.3 m/s at 4 s"),
    ("waiting_creeping", "Waiting / creeping (near standstill)", "speed <= 1 m/s from 0 to 4 s and GT path < 2 m "
     "(NAVSIM drops fully static scenes: only 3 navtest scenes stay <= 0.3 m/s)"),
    ("stop_and_go", "Stop-and-go", "speed profile from -1.5 s to +4 s goes >= 2.5 m/s, then <= 0.5 m/s, then "
     ">= 2.5 m/s again"),
    ("following_lead_vehicle", "Following a lead vehicle", "a vehicle 3-40 m ahead in the ego lane (|y| < 1.6 m, "
     "aligned) that is still 2-45 m ahead (|y| < 2 m) at 4 s; ego >= 2 m/s, |heading change| < 30 deg, no lane "
     "change"),
    ("vru_near_path", "Pedestrians / cyclists near the path", "a pedestrian or cyclist within 3 m of the GT path "
     "now, or within 4 m of the ego at the same future time"),
    ("dense_traffic", "Dense traffic", "vehicles + pedestrians + cyclists within 30 m >= the navtest 95th "
     "percentile"),
    ("construction_static", "Construction / static obstacles", "a traffic cone, barrier or construction sign within "
     "4 m of the GT path, or >= 6 of them within 30 m"),
    ("parking_lot", "Parking lot (car park area)", "ego position now or on the GT path inside a nuPlan car-park "
     "area (the maps have no pickup/drop-off layer)"),
    ("cut_in_merge", "Cut-in / merge", "a moving vehicle 2.6+ m to the side now ends up in the ego corridor ahead "
     "(|y| < 1.2 m, 0-25 m ahead, aligned) within 4 s while the ego keeps its lane"),
    ("complex_turn_with_vru", "Turn at an intersection with pedestrians / cyclists", "left or right turn (as above) "
     "with a pedestrian or cyclist within 5 m of the GT path or of the ego"),
    ("complex_unprotected_left", "Unprotected left turn (oncoming traffic)", "left turn (as above) inside an "
     "intersection with >= 1 oncoming moving vehicle 0-60 m ahead"),
    ("complex_dense_intersection", "Dense intersection", "GT path through an intersection and vehicles + VRUs "
     "within 30 m >= the navtest 95th percentile"),
    ("fail_collision", "A28 failure: at-fault collision (NC = 0)", "evaluation CSV: no_at_fault_collisions = 0"),
    ("fail_drivable_area", "A28 failure: leaves drivable area (DAC = 0)", "evaluation CSV: "
     "drivable_area_compliance = 0"),
    ("fail_ttc", "A28 failure: time-to-collision (TTC = 0, NC = DAC = 1)", "evaluation CSV: "
     "time_to_collision_within_bound = 0 with NC = DAC = 1"),
    ("fail_low_progress", "A28 failure: low ego progress (EP < 0.5, NC = DAC = 1)", "evaluation CSV: "
     "ego_progress < 0.5 with NC = DAC = 1"),
    ("fail_comfort", "A28 failure: comfort = 0", "evaluation CSV: comfort = 0"),
)
CATEGORY_TITLE = {name: title for name, title, _ in CATEGORIES}
CATEGORY_RULE = {name: rule for name, _, rule in CATEGORIES}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("mine", "infer", "score", "render", "front"))
    parser.add_argument("--output-dir", type=Path,
                        default=DRIVOR_ROOT / f"exp/viz/a28_trajectory_bev_{datetime.now():%Y%m%d_%H%M%S}")
    parser.add_argument("--eval-dir", type=Path, default=EVAL_DIR)
    parser.add_argument("--eval-dump", type=Path, default=EVAL_DUMP)
    parser.add_argument("--metric-cache", type=Path, default=METRIC_CACHE)
    parser.add_argument("--per-category", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0, help="seed of the per-category random choice")
    parser.add_argument("--workers", type=int, default=12, help="CPU processes (mine / score / render / front)")
    parser.add_argument("--shard-index", type=int, default=0, help="infer: this GPU's shard")
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help="debug: only the first N scenes of a stage")
    parser.add_argument("--tolerance", type=float, default=1e-6,
                        help="score: max |recomputed - CSV| per sub-score before the stage fails")
    return resolve_caller_paths(parser.parse_args())


# ============================================================================ stage 1: mine

_MAPS = {}


def map_bundle(map_name):
    """nuPlan map API of one location plus its lane-connector attributes (turn type, traffic-light stop lines)."""
    if map_name not in _MAPS:
        from nuplan.common.maps.abstract_map import SemanticMapLayer
        from nuplan.common.maps.nuplan_map.map_factory import get_maps_api

        api = get_maps_api(os.environ["NUPLAN_MAPS_ROOT"], os.environ.get("NUPLAN_MAP_VERSION", "nuplan-maps-v1.0"),
                           map_name)
        layer = api._get_vector_map_layer(SemanticMapLayer.LANE_CONNECTOR)  # read-only attribute table
        attributes = {str(fid): (int(turn), bool(str(stops).strip()) if stops is not None else False)
                      for fid, turn, stops in zip(layer["fid"], layer["turn_type_fid"],
                                                  layer["traffic_light_stop_line_fids"])}
        _MAPS[map_name] = (api, attributes)
    return _MAPS[map_name]


def ego_pose(frame):
    translation = frame["ego2global_translation"]
    return np.array([translation[0], translation[1], Quaternion(*frame["ego2global_rotation"]).yaw_pitch_roll[0]])


def to_local(origin, poses):
    """Global SE2 poses [N, 3] in the frame of origin (as convert_absolute_to_relative_se2_array)."""
    c, s = math.cos(origin[2]), math.sin(origin[2])
    d = poses[:, :2] - origin[:2]
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], wrap(poses[:, 2] - origin[2])], -1)


def box_arrays(frame):
    anns = frame["anns"]
    boxes = np.asarray(anns["gt_boxes"], np.float64).reshape(-1, 7)
    names = np.asarray(anns["gt_names"]).astype(str).reshape(-1)
    velocity = np.asarray(anns["gt_velocity_3d"], np.float64).reshape(-1, 3)  # absolute, in the frame's ego frame
    tracks = np.asarray(anns["track_tokens"]).astype(str).reshape(-1)
    return boxes, names, velocity, tracks


def closest_aligned(objects, point, heading, max_deviation=math.radians(60)):
    """Map object (lane / connector) whose baseline is nearest to the point among those aligned with the heading."""
    best, best_cost = None, math.inf
    for obj in objects:
        pose = obj.baseline_path.get_nearest_pose_from_position(point)
        deviation = abs(float(wrap(pose.heading - heading)))
        if deviation > max_deviation:
            continue
        cost = math.hypot(pose.x - point.x, pose.y - point.y) + 5.0 * deviation
        if cost < best_cost:
            best, best_cost = obj, cost
    return best


def lateral_offsets(lane, path_global, max_extension_m=20.0):
    """Signed lateral offset (m, left +) of each pose from the lane baseline, and whether the pose projects inside the
    lane. A pose before the lane's start or beyond its end is measured against the straight extension of the end
    point's tangent, up to max_extension_m along it (NaN further away)."""
    from nuplan.common.actor_state.state_representation import Point2D

    offsets, inside = [], []
    for x, y, _ in path_global:
        pose = lane.baseline_path.get_nearest_pose_from_position(Point2D(float(x), float(y)))
        dx, dy = x - pose.x, y - pose.y
        along = math.cos(pose.heading) * dx + math.sin(pose.heading) * dy
        lateral = -math.sin(pose.heading) * dx + math.cos(pose.heading) * dy
        offsets.append(lateral if abs(along) <= max_extension_m else math.nan)
        inside.append(abs(along) < 0.5)
    return np.array(offsets), np.array(inside)


def lane_change_motion(a, b, path_global):
    """Metres the path moves across from lane a toward the parallel lane b over the 4 s (+ = toward b). A pose's place
    across the gap is its offset to a, else its offset to b plus the a-b spacing, preferring a baseline the pose
    projects inside over a straight extension (the ego often enters lane a from an intersection connector after 0 s).
    A switch caught at its tail (the ego already straddles the line at 0 s) moves ~1 m and reads as straight driving."""
    to_a, in_a = lateral_offsets(a, path_global)
    to_b, in_b = lateral_offsets(b, path_global)
    both = in_a & in_b
    if not both.any():
        return math.nan
    spacing = float(np.median(to_a[both] - to_b[both]))  # lateral position of b relative to a (left +)
    across = np.select([in_a, in_b, np.isfinite(to_a), np.isfinite(to_b)],
                       [to_a, to_b + spacing, to_a, to_b + spacing], math.nan) * math.copysign(1.0, spacing)
    valid = np.flatnonzero(np.isfinite(across))
    return float(across[valid[-1]] - across[valid[0]])


def path_map_features(map_name, path_global, traffic_lights):
    """Map context along the current pose and the 8 GT poses (global SE2)."""
    from nuplan.common.actor_state.state_representation import Point2D
    from nuplan.common.maps.abstract_map import SemanticMapLayer as Layer

    api, connector_attributes = map_bundle(map_name)
    light_status = {str(connector): bool(red) for connector, red in traffic_lights}
    in_intersection, in_carpark, in_crosswalk, lanes, connectors = [], [], [], [], []
    for x, y, heading in path_global:
        point = Point2D(float(x), float(y))
        in_intersection.append(api.is_in_layer(point, Layer.INTERSECTION))
        in_carpark.append(api.is_in_layer(point, Layer.CARPARK_AREA))
        in_crosswalk.append(api.is_in_layer(point, Layer.CROSSWALK))
        lanes.append(closest_aligned(api.get_all_map_objects(point, Layer.LANE), point, heading))
        connectors.append(closest_aligned(api.get_all_map_objects(point, Layer.LANE_CONNECTOR), point, heading))

    turn_types, signalised, red = set(), False, False
    for connector in connectors:
        if connector is None:
            continue
        turn, has_stop_lines = connector_attributes.get(connector.id, (4, False))
        turn_types.add(("STRAIGHT", "LEFT", "RIGHT", "UTURN", "UNKNOWN")[turn])
        signalised |= has_stop_lines or connector.id in light_status
        red |= light_status.get(connector.id, False)

    # Lane change: two consecutive path points on different lanes of the same lane group (parallel lanes), and how far
    # the path moves across from the first lane toward the second within the 4 s.
    lane_change, lane_change_time, lane_change_lateral = "", -1.0, math.nan
    for i in range(len(lanes) - 1):
        a, b = lanes[i], lanes[i + 1]
        if a is None or b is None or a.id == b.id or a.get_roadblock_id() != b.get_roadblock_id():
            continue
        x, y, heading = path_global[i + 1]
        point = Point2D(float(x), float(y))
        pa = a.baseline_path.get_nearest_pose_from_position(point)
        pb = b.baseline_path.get_nearest_pose_from_position(point)
        lateral = -math.sin(heading) * (pb.x - pa.x) + math.cos(heading) * (pb.y - pa.y)
        if abs(lateral) > 1.0:
            lane_change, lane_change_time = ("left" if lateral > 0 else "right"), 0.5 * (i + 1)
            lane_change_lateral = lane_change_motion(a, b, path_global)
            break
    return dict(in_intersection_now=bool(in_intersection[0]), in_intersection_any=bool(any(in_intersection)),
                on_connector_any=any(c is not None for c in connectors),
                connector_turn_types=",".join(sorted(turn_types)), signalised_path=bool(signalised),
                red_light_on_path=bool(red), carpark_any=bool(any(in_carpark)),
                crosswalk_on_path=bool(any(in_crosswalk)),
                lane_change=lane_change, lane_change_time_s=lane_change_time,
                lane_change_lateral_m=lane_change_lateral)


def annotation_features(frames, path_local):
    """Agents around the ego: counts, VRUs / static objects near the GT path, lead vehicle, cut-in, oncoming."""
    boxes, names, velocity, tracks = box_arrays(frames[CURRENT])
    distance = np.hypot(boxes[:, 0], boxes[:, 1])
    vehicle = names == "vehicle"
    vru = np.isin(names, VRU)
    static = np.isin(names, STATIC)
    path_length = float(np.linalg.norm(np.diff(path_local, axis=0), axis=1).sum())
    path = LineString(path_local) if path_length > 0.5 else Point(0.0, 0.0)
    to_path = np.array([path.distance(Point(b[0], b[1])) for b in boxes]) if len(boxes) else np.zeros(0)
    ahead = boxes[:, 0] > -3.0
    speed = np.hypot(velocity[:, 0], velocity[:, 1])
    motion_heading = np.arctan2(velocity[:, 1], velocity[:, 0])

    later = [box_arrays(frames[CURRENT + k]) for k in range(1, POSES + 1)]
    vru_sync = math.inf  # nearest pedestrian / cyclist to the ego at the same future time (boxes are ego-relative)
    for b, n, _, _ in later:
        mask = np.isin(n, VRU)
        if mask.any():
            vru_sync = min(vru_sync, float(np.hypot(b[mask, 0], b[mask, 1]).min()))

    lead_now = vehicle & (boxes[:, 0] > 3) & (boxes[:, 0] < 40) & (np.abs(boxes[:, 1]) < 1.6) & \
        (np.abs(wrap(boxes[:, 6])) < math.radians(25))
    b8, n8, _, t8 = later[-1]
    ahead_at_4s = {t for t, b, n in zip(t8, b8, n8) if n == "vehicle" and 2 < b[0] < 45 and abs(b[1]) < 2.0}
    lead_gaps = [float(b[0]) for b, t in zip(boxes[lead_now], tracks[lead_now]) if t in ahead_at_4s]

    side_now = {t: b for t, b, n, s in zip(tracks, boxes, names, speed) if n == "vehicle" and abs(b[1]) > 2.6
                and -5 < b[0] < 40 and s > 1.0}
    cut_in_time, cut_in_side = -1.0, ""
    for k, (b, n, _, t) in enumerate(later, start=1):
        for track, box, name in zip(t, b, n):
            if track in side_now and name == "vehicle" and abs(box[1]) < 1.2 and 0 < box[0] < 25 and \
                    abs(float(wrap(box[6]))) < math.radians(30):
                cut_in_time, cut_in_side = 0.5 * k, "left" if side_now[track][1] > 0 else "right"
                break
        if cut_in_time > 0:
            break

    oncoming = vehicle & (speed > 1.5) & (np.abs(wrap(motion_heading - np.pi)) < math.radians(35)) & \
        (boxes[:, 0] > 0) & (boxes[:, 0] < 60) & (np.abs(boxes[:, 1]) < 25)
    return dict(
        n_vehicles_30m=int((vehicle & (distance <= 30)).sum()),
        n_pedestrians_30m=int(((names == "pedestrian") & (distance <= 30)).sum()),
        n_cyclists_30m=int(((names == "bicycle") & (distance <= 30)).sum()),
        n_agents_30m=int(((vehicle | vru) & (distance <= 30)).sum()),
        n_static_30m=int((static & (distance <= 30)).sum()),
        vru_path_distance_m=float(to_path[vru & ahead].min()) if (vru & ahead).any() else math.inf,
        vru_ego_distance_m=vru_sync,
        static_path_distance_m=float(to_path[static & ahead].min()) if (static & ahead).any() else math.inf,
        lead_vehicle_gap_m=min(lead_gaps) if lead_gaps else math.inf,
        cut_in_time_s=cut_in_time, cut_in_side=cut_in_side,
        n_oncoming=int(oncoming.sum()),
    )


def scene_row(frames):
    current = frames[CURRENT]
    poses = np.stack([ego_pose(frame) for frame in frames])
    local = to_local(poses[CURRENT], poses)
    future = local[CURRENT + 1:CURRENT + 1 + POSES]
    path_local = np.concatenate([[[0.0, 0.0]], future[:, :2]])
    speeds = np.array([math.hypot(*frame["ego_dynamic_state"][:2]) for frame in frames])
    unwrapped = np.unwrap(local[CURRENT:, 2])
    row = dict(
        token=current["token"], log_name=current["log_name"], map_name=current["map_location"],
        timestamp=int(current["timestamp"]), command=COMMANDS[int(np.argmax(current["driving_command"]))],
        speed_0s=speeds[CURRENT], speed_4s=speeds[CURRENT + POSES],
        speed_min_future=speeds[CURRENT:CURRENT + POSES + 1].min(),
        speed_max_future=speeds[CURRENT:CURRENT + POSES + 1].max(),
        speed_profile=" ".join(f"{s:.2f}" for s in speeds[:CURRENT + POSES + 1]),
        path_length_m=float(np.linalg.norm(np.diff(path_local, axis=0), axis=1).sum()),
        x_4s=future[-1, 0], y_4s=future[-1, 1], max_abs_y=float(np.abs(future[:, 1]).max()),
        heading_change_4s_deg=float(future[-1, 2]) * DEG, max_abs_heading_5s_deg=float(np.abs(unwrapped).max()) * DEG,
        extent_m=float(np.abs(future[:, :2]).max()),
    )
    row.update(path_map_features(current["map_location"], poses[CURRENT:CURRENT + POSES + 1],
                                 current["traffic_lights"]))
    row.update(annotation_features(frames, path_local))
    return row


def _mine_log(task):
    log_path, tokens = task
    warnings.filterwarnings("ignore", message="invalid value encountered in cast")  # nuPlan map attribute casts
    with open(log_path, "rb") as stream:
        frames = pickle.load(stream)
    rows = []
    for start in range(len(frames) - (HISTORY + FUTURE) + 1):  # SceneLoader: every start frame (frame_interval 1)
        window = frames[start:start + HISTORY + FUTURE]
        if window[CURRENT]["token"] in tokens:
            rows.append(scene_row(window))
    return rows


def read_eval_csv(eval_dir):
    frame = pd.read_csv(eval_dir / EVAL_CSV, index_col=0)
    frame = frame[frame["token"] != "average"].copy()
    for field in PDM_FIELDS:
        frame[field] = frame[field].astype(float)
    return frame.set_index("token")


def category_masks(df):
    """Boolean column per category; thresholds that come from the data are returned separately."""
    turn_types = df["connector_turn_types"].fillna("")
    turn = df["heading_change_4s_deg"]
    moving = df["path_length_m"]
    no_change = df["lane_change"].fillna("") == ""
    dense = float(np.percentile(df["n_agents_30m"], 95))
    vru_close = (df["vru_path_distance_m"] <= 5) | (df["vru_ego_distance_m"] <= 5)
    left = (turn >= 30) & (turn < 120) & (moving >= 8) & (df["in_intersection_any"] | turn_types.str.contains("LEFT"))
    right = (turn <= -30) & (turn > -120) & (moving >= 8) & \
        (df["in_intersection_any"] | turn_types.str.contains("RIGHT"))
    straight = turn.abs() < 20
    profile = df["speed_profile"].map(lambda text: np.array([float(v) for v in text.split()]))

    def stop_and_go(speeds):
        high = np.flatnonzero(speeds >= 2.5)
        low = np.flatnonzero(speeds <= 0.5)
        return any(high[0] < j < high[-1] for j in low) if len(high) >= 2 else False

    masks = {
        "left_turn": left,
        "right_turn": right,
        "u_turn_sharp": (df["max_abs_heading_5s_deg"] >= 100) | turn_types.str.contains("UTURN"),
        "straight_low_speed": (turn.abs() < 5) & (df["y_4s"].abs() < 1.0) & (df["max_abs_y"] < 1.2)
        & (moving / 4.0).between(1.5, 7.0) & (df["speed_0s"] >= 1.0) & (df["speed_4s"] >= 1.0) & no_change,
        "straight_high_speed": (turn.abs() < 5) & (df["y_4s"].abs() < 1.5) & (df["speed_0s"] >= 11)
        & (df["speed_4s"] >= 10) & no_change,
        "lane_change_left": (df["lane_change"] == "left") & (df["lane_change_lateral_m"] >= LANE_CHANGE_MIN_M)
        & (turn.abs() < 25) & (df["speed_0s"] >= 3),
        "lane_change_right": (df["lane_change"] == "right") & (df["lane_change_lateral_m"] >= LANE_CHANGE_MIN_M)
        & (turn.abs() < 25) & (df["speed_0s"] >= 3),
        "intersection_traffic_light": straight & (moving >= 10) & df["in_intersection_any"] & df["signalised_path"],
        "intersection_no_traffic_light": straight & (moving >= 10) & df["in_intersection_any"]
        & df["on_connector_any"] & ~df["signalised_path"],
        "start_from_standstill": (df["speed_0s"] <= 0.3) & (df["speed_4s"] >= 2.5) & (moving >= 3),
        "stopping": (df["speed_0s"] >= 4) & (df["speed_4s"] <= 0.3),
        "waiting_creeping": (df["speed_max_future"] <= 1.0) & (moving < 2.0),
        "stop_and_go": profile.map(stop_and_go).astype(bool),
        "following_lead_vehicle": np.isfinite(df["lead_vehicle_gap_m"]) & (df["speed_0s"] >= 2) & (turn.abs() < 30)
        & no_change,
        "vru_near_path": (df["vru_path_distance_m"] <= 3) | (df["vru_ego_distance_m"] <= 4),
        "dense_traffic": df["n_agents_30m"] >= dense,
        "construction_static": (df["static_path_distance_m"] <= 4) | (df["n_static_30m"] >= 6),
        "parking_lot": df["carpark_any"].astype(bool),
        "cut_in_merge": (df["cut_in_time_s"] > 0) & no_change & (df["y_4s"].abs() < 1.5) & (turn.abs() < 30),
        "complex_turn_with_vru": (left | right) & vru_close,
        "complex_unprotected_left": left & df["in_intersection_any"] & (df["n_oncoming"] >= 1),
        "complex_dense_intersection": df["in_intersection_any"] & (df["n_agents_30m"] >= dense),
        "fail_collision": df["no_at_fault_collisions"] == 0,
        "fail_drivable_area": df["drivable_area_compliance"] == 0,
        "fail_ttc": (df["time_to_collision_within_bound"] == 0) & (df["no_at_fault_collisions"] == 1)
        & (df["drivable_area_compliance"] == 1),
        "fail_low_progress": (df["ego_progress"] < 0.5) & (df["no_at_fault_collisions"] == 1)
        & (df["drivable_area_compliance"] == 1),
        "fail_comfort": df["comfort"] == 0,
    }
    assert set(masks) == set(CATEGORY_TITLE), set(masks) ^ set(CATEGORY_TITLE)
    return {name: masks[name].fillna(False).astype(bool).to_numpy() for name in CATEGORY_TITLE}, dict(
        dense_agents_30m_p95=dense)


def select_scenes(df, masks, per_category, seed):
    """Seeded random choice per category. Situation categories go first (rarest first), failure categories last, so
    the choice in a situation category never depends on A28's results. A scene is used once, and two chosen scenes of
    one log are at least MIN_GAP_S apart (scenes overlap in time)."""
    tokens = df["token"].to_numpy()
    logs, stamps = df["log_name"].to_numpy(), df["timestamp"].to_numpy()
    situation = sorted((n for n in CATEGORY_TITLE if not n.startswith("fail_")), key=lambda n: (masks[n].sum(), n))
    failures = [n for n in CATEGORY_TITLE if n.startswith("fail_")]
    taken, by_log, chosen = set(), defaultdict(list), {}
    for name in situation + failures:
        pool = sorted(np.flatnonzero(masks[name]), key=lambda i: tokens[i])
        random.Random(f"{seed}:{name}").shuffle(pool)
        picks = []
        for i in pool:
            if len(picks) == per_category:
                break
            if tokens[i] in taken or any(abs(stamps[i] - other) < MIN_GAP_S * 1e6 for other in by_log[logs[i]]):
                continue
            picks.append(str(tokens[i]))
            taken.add(tokens[i])
            by_log[logs[i]].append(stamps[i])
        chosen[name] = picks
    return chosen


def mine(args):
    from navsim.common.dataloader import MetricCacheLoader

    out = args.output_dir / "data"
    out.mkdir(parents=True, exist_ok=True)
    features_path = out / "scene_features.csv"
    scores = read_eval_csv(args.eval_dir)
    cache_paths = MetricCacheLoader(args.metric_cache).metric_cache_paths
    navtest = sorted(set(scores.index) & set(cache_paths))
    if not features_path.exists():
        by_log = defaultdict(set)
        for token in navtest:
            by_log[Path(cache_paths[token]).parts[-4]].add(token)
        logs_dir = Path(os.environ["OPENSCENE_DATA_ROOT"]) / "navsim_logs/test"
        tasks = sorted(((logs_dir / f"{log}.pkl", tokens) for log, tokens in by_log.items()),
                       key=lambda task: -len(task[1]))
        if args.limit:
            tasks = tasks[:args.limit]
        start, rows = time.time(), []
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
            for index, log_rows in enumerate(pool.map(_mine_log, tasks), start=1):
                rows.extend(log_rows)
                if index % 10 == 0 or index == len(tasks):
                    print(f"[mine] {index}/{len(tasks)} logs, {len(rows)} scenes, {time.time() - start:.0f}s",
                          flush=True)
        features = pd.DataFrame(rows)
        missing = set(navtest) - set(features["token"]) if not args.limit else set()
        if missing:
            raise RuntimeError(f"{len(missing)} navtest tokens were not found in the scene pickles, e.g. "
                               f"{sorted(missing)[:3]}")
        features.to_csv(features_path, index=False)
    features = pd.read_csv(features_path, keep_default_na=False, na_values=[""])
    for column in ("lane_change", "cut_in_side", "connector_turn_types"):
        features[column] = features[column].fillna("")
    for column in ("in_intersection_now", "in_intersection_any", "on_connector_any", "signalised_path",
                   "red_light_on_path", "carpark_any", "crosswalk_on_path"):
        features[column] = features[column].astype(str).str.lower().eq("true")
    df = features.merge(scores[list(PDM_FIELDS)], left_on="token", right_index=True, how="left")
    masks, thresholds = category_masks(df)
    chosen = select_scenes(df, masks, args.per_category, args.seed)

    # Driving command vs GT turn (the command is a model input, so check that it means what COMMANDS says).
    gt_turn = np.where(df["heading_change_4s_deg"] >= 15, "GT left (>= 15 deg)",
                       np.where(df["heading_change_4s_deg"] <= -15, "GT right (<= -15 deg)", "GT straight"))
    command_table = pd.crosstab(df["command"], gt_turn)
    tags = {token: [name for name in CATEGORY_TITLE if masks[name][i]] for i, token in enumerate(df["token"])}
    selection = dict(
        created=datetime.now().isoformat(timespec="seconds"), eval_dir=str(args.eval_dir), seed=args.seed,
        per_category=args.per_category, min_gap_same_log_s=MIN_GAP_S, navtest_scenes=int(len(df)),
        thresholds=thresholds,
        command_vs_gt_turn={command: {k: int(v) for k, v in row.items()} for command, row in command_table.iterrows()},
        categories=[dict(name=name, title=CATEGORY_TITLE[name], rule=CATEGORY_RULE[name],
                         eligible=int(masks[name].sum()), selected=chosen[name]) for name in CATEGORY_TITLE],
        tags={token: tags[token] for picks in chosen.values() for token in picks},
    )
    (out / "selection.json").write_text(json.dumps(selection, indent=1), encoding="utf-8")
    print(command_table.to_string(), flush=True)
    print(f"[mine] dense threshold (p95 agents within 30 m): {thresholds['dense_agents_30m_p95']:.0f}", flush=True)
    for category in selection["categories"]:
        print(f"[mine] {category['name']:32s} eligible {category['eligible']:5d}  selected {len(category['selected'])}",
              flush=True)
    print(f"[mine] {sum(len(c['selected']) for c in selection['categories'])} scenes -> {out / 'selection.json'}",
          flush=True)


def selected_tokens(output_dir):
    selection = json.loads((output_dir / "data/selection.json").read_text())
    return [(category["name"], token) for category in selection["categories"] for token in category["selected"]]


# ============================================================================ stage 2: infer (GPU)

def infer(args):
    """A28 on the selected scenes exactly as run_pdm_score_multi_gpu.py ran it: the agent of the saved evaluation
    config (instantiate + initialize), features from scene.get_agent_input() with the agent's own sensor config,
    batch of one, AgentLightningModule.predict_step_drivor's scene_randomness(base seed, token), no autocast."""
    import torch

    from navsim.agents.drivoR.proposal_analysis import HEADS, load_agent_from_config, log_of, make_scene_loader
    from navsim.common.dataloader import MetricCacheLoader
    from navsim.planning.training.inference_seed import SEED_PROTOCOL, scene_randomness, scene_seed

    # The evaluation ran with precision 32-true and sets no TF32 flag anywhere, i.e. PyTorch's defaults; matmul TF32
    # is off by default and stated here explicitly, cuDNN keeps its default.
    torch.backends.cuda.matmul.allow_tf32 = False
    protocol = json.loads((args.eval_dir / "seed_protocol.json").read_text())
    if protocol["protocol"] != SEED_PROTOCOL or not protocol.get("one_scene_per_forward"):
        raise ValueError(f"unexpected seed protocol {protocol}")
    base_seed = int(protocol["base_seed"])
    out = args.output_dir / "data/infer"
    out.mkdir(parents=True, exist_ok=True)
    tokens = sorted({token for _, token in selected_tokens(args.output_dir)})[args.shard_index::args.shard_count]
    if args.limit:
        tokens = tokens[:args.limit]
    todo = [token for token in tokens if not (out / f"{token}.npz").exists()]
    print(f"[infer {args.shard_index}/{args.shard_count}] {len(tokens)} scenes, {len(todo)} to do, "
          f"base seed {base_seed}, device {os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
    if not todo:
        return
    with open(args.eval_dump, "rb") as stream:
        dumped = pickle.load(stream)  # {token: {"trajectory": Trajectory}}, written by the evaluation itself
    device = torch.device("cuda")
    agent = load_agent_from_config(args.eval_dir / "code/hydra/config.yaml", device)
    checkpoint = str(agent._checkpoint_path)
    if checkpoint != protocol["checkpoint"]:
        raise ValueError(f"agent checkpoint {checkpoint} is not the evaluated {protocol['checkpoint']}")
    cache_paths = MetricCacheLoader(args.metric_cache).metric_cache_paths
    loader = make_scene_loader("test", [log_of(cache_paths, token) for token in todo], todo, agent.get_sensor_config())
    for index, token in enumerate(todo, start=1):
        start = time.time()
        scene = loader.get_scene_from_token(token)
        agent_input = scene.get_agent_input()
        features = {}
        for builder in agent.get_feature_builders():
            features.update(builder.compute_features(agent_input))
        batch = {key: value[None].to(device) for key, value in features.items()}
        with torch.no_grad(), scene_randomness(base_seed, token, device) as seed:
            output = agent.forward(batch)
        proposals = output["proposals"][0].float().cpu().numpy()
        ranking = output["pdm_score"][0].float().cpu().numpy()
        trajectory = output["trajectory"][0].detach().float().cpu().numpy()
        selected = int(np.argmax(ranking))
        if not np.array_equal(trajectory, proposals[selected]):
            raise RuntimeError(f"{token}: output trajectory is not the argmax proposal")
        reference = np.asarray(dumped[token]["trajectory"].poses, np.float32)
        head_probs = np.stack([torch.sigmoid(output["pred_logit"][name][0].float()).cpu().numpy()
                               for name in HEADS], -1)
        np.savez(out / f"{token}.npz", proposals=proposals, ranking_score=ranking, head_probs=head_probs,
                 selected=np.int64(selected), trajectory=trajectory, eval_trajectory=reference,
                 human=scene.get_future_trajectory(POSES).poses.astype(np.float32),
                 scene_seed=np.uint64(seed), seed_check=np.uint64(scene_seed(base_seed, token)))
        print(f"[infer {args.shard_index}:{index}/{len(todo)}] {token} selected #{selected} "
              f"max|traj - evaluation dump| {np.abs(trajectory - reference).max():.2e} {time.time() - start:.1f}s",
              flush=True)


# ============================================================================ stage 3: score (official PDMS)

_SIMULATOR = None
_SCORER = None


def _score_task(task):
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pairwise_pdm_score import pairwise_pdm_details, pairwise_pdm_scores
    from navsim.evaluate.pdm_score import pdm_score

    token, cache_path, record = task
    with lzma.open(cache_path, "rb") as stream:
        metric_cache = pickle.load(stream)
    official = pdm_score(metric_cache, Trajectory(record["trajectory"]), _SIMULATOR.proposal_sampling, _SIMULATOR,
                         _SCORER)
    result = dict(token=token, official={field: float(getattr(official, field)) for field in PDM_FIELDS})
    if not np.array_equal(record["trajectory"], record["eval_trajectory"]):
        dumped = pdm_score(metric_cache, Trajectory(record["eval_trajectory"]), _SIMULATOR.proposal_sampling,
                           _SIMULATOR, _SCORER)
        result["official_eval_dump"] = {field: float(getattr(dumped, field)) for field in PDM_FIELDS}
    rows = pairwise_pdm_scores(metric_cache, np.concatenate([record["proposals"], record["human"][None]]), _SIMULATOR,
                               _SCORER)
    result["proposal_rows"] = rows[:-1].tolist()
    result["human_row"] = rows[-1].tolist()
    _, details = pairwise_pdm_details(metric_cache, record["trajectory"][None], _SIMULATOR, _SCORER)
    detail = details[0]
    result["events"] = {name: (None if detail[name] is None else round(detail[name]["time_s"], 2))
                        for name in ("collision", "ttc", "off_road")}
    result["progress_m"], result["pdm_closed_progress_m"] = detail["progress_m"], detail["pdm_closed_progress_m"]
    return result


def score(args):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from navsim.common.dataloader import MetricCacheLoader

    global _SIMULATOR, _SCORER
    cfg = OmegaConf.load(args.eval_dir / "code/hydra/config.yaml")
    _SIMULATOR, _SCORER = instantiate(cfg.simulator), instantiate(cfg.scorer)
    out = args.output_dir / "data/scores"
    out.mkdir(parents=True, exist_ok=True)
    picks = selected_tokens(args.output_dir)
    if args.limit:
        picks = picks[:args.limit]
    cache_paths = MetricCacheLoader(args.metric_cache).metric_cache_paths
    tasks = []
    for _, token in picks:
        if (out / f"{token}.json").exists():
            continue
        with np.load(args.output_dir / "data/infer" / f"{token}.npz") as data:
            record = {key: data[key] for key in ("trajectory", "eval_trajectory", "proposals", "human")}
        tasks.append((token, cache_paths[token], record))
    print(f"[score] {len(picks)} scenes, {len(tasks)} to score", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for index, result in enumerate(pool.map(_score_task, tasks), start=1):
            (out / f"{result['token']}.json").write_text(json.dumps(result), encoding="utf-8")
            if index % 20 == 0 or index == len(tasks):
                print(f"[score] {index}/{len(tasks)}", flush=True)

    csv_rows = read_eval_csv(args.eval_dir)
    rows = []
    for category, token in picks:
        result = json.loads((out / f"{token}.json").read_text())
        with np.load(args.output_dir / "data/infer" / f"{token}.npz") as data:
            trajectory, reference = data["trajectory"], data["eval_trajectory"]
            selected = int(data["selected"])
        row = dict(category=category, token=token, selected=selected,
                   max_abs_trajectory_diff_vs_eval_dump=float(np.abs(trajectory - reference).max()))
        for field in PDM_FIELDS:
            row[f"csv_{field}"] = float(csv_rows.loc[token, field])
            row[f"recomputed_{field}"] = result["official"][field]
            row[f"abs_diff_{field}"] = abs(result["official"][field] - row[f"csv_{field}"])
        row["max_abs_diff_vs_csv"] = max(row[f"abs_diff_{field}"] for field in PDM_FIELDS)
        pairwise = np.asarray(result["proposal_rows"])[selected]
        row["pairwise_selected_vs_official_max_diff"] = float(max(
            abs(pairwise[i] - result["official"][field]) for i, field in enumerate(PDM_FIELDS)))
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(args.output_dir / "data/verification.csv", index=False)
    worst = table.loc[table["max_abs_diff_vs_csv"].idxmax()]
    summary = dict(
        scenes=int(len(table)), tolerance=args.tolerance,
        max_abs_diff_vs_csv=float(table["max_abs_diff_vs_csv"].max()),
        worst_token=str(worst["token"]),
        max_abs_trajectory_diff_vs_eval_dump=float(table["max_abs_trajectory_diff_vs_eval_dump"].max()),
        trajectories_bitwise_equal_to_eval_dump=int((table["max_abs_trajectory_diff_vs_eval_dump"] == 0).sum()),
        max_pairwise_vs_official_diff=float(table["pairwise_selected_vs_official_max_diff"].max()),
        passed=bool(table["max_abs_diff_vs_csv"].max() <= args.tolerance),
    )
    (args.output_dir / "data/verification.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"[score] {json.dumps(summary)}", flush=True)
    if not summary["passed"]:
        raise SystemExit(f"[score] recomputed PDMS differs from the evaluation CSV by up to "
                         f"{summary['max_abs_diff_vs_csv']:.3e} (> {args.tolerance}); not rendering unverified "
                         f"trajectories, see data/verification.csv")


# ============================================================================ stage 4: render
# Every BEV is drawn by navsim.visualization exactly as plot_bev_with_agent / plot_cameras_frame_with_agent draw it;
# only the trajectory comes from the seeded evaluation forward instead of agent.compute_trajectory (which would draw
# fresh flow-matching noise). Extra overlays are further add_trajectory_to_bev_ax calls with a config dict in the
# official format. Text (captions, legends) stays outside the BEV axes.

FRONT_DIR = "d_front_camera_current"   # written by the front stage
TYPES = {
    "a_official_bev": "Official NAVSIM BEV: human GT + A28 selected trajectory",
    "b_official_bev_proposals": "Official NAVSIM BEV + all 64 A28 proposals",
    "c_official_cameras_bev": "Official 8-camera + BEV composite",
    FRONT_DIR: "Front camera CAM_F0 at the BEV's current frame + official NAVSIM BEV",
}
# Montages of the photo composites are JPEG (quality 92); the single BEV panels are always PNG. The front-camera
# panels are the original JPEG files, their pair montages PNG.
MONTAGE_SUFFIX = {"a_official_bev": ".png", "b_official_bev_proposals": ".png", "c_official_cameras_bev": ".jpg",
                  FRONT_DIR: ".png"}
INK, INK_2 = "#0b0b0b", "#52514e"
CAPTION_FIELDS = ("no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound",
                  "ego_progress", "comfort")
PANEL_DPI, CAMERA_DPI = 400, 250   # 5x5 in BEV -> 2000 px; 12x7.45 in composite -> 3000 px wide
CAPTION_IN = 0.62                  # extra height of the composite for caption + legend rows (cells keep official size)
OFFICIAL_HALF_M = 32.0
VISIBLE_HALF_M = 30.5              # beyond this a pose (and its marker) is clipped by the official window


def official_configs():
    from navsim.visualization.config import TRAJECTORY_CONFIG

    human, agent = TRAJECTORY_CONFIG["human"], TRAJECTORY_CONFIG["agent"]
    # Same keys as TRAJECTORY_CONFIG; thin neutral lines for the 64 proposals under the official trajectories, and a
    # dashed violet line (dash = second cue next to colour) for the proposal the official PDMS ranks best. The best
    # one sits ON TOP of the official pair (both zorder 3): it is thin with small markers, and a short best path (ego
    # nearly stopped) would otherwise vanish under the official markers inside the ego box.
    proposal = dict(agent, line_color="#3d3d3d", line_color_alpha=0.3, line_width=0.6, line_style="-", marker="",
                    marker_size=0, marker_edge_color="none", zorder=2.5)
    best = dict(agent, line_color="#6250d6", line_color_alpha=1.0, line_width=1.4, line_style="--", marker="o",
                marker_size=3, marker_edge_color="black", zorder=3.5)
    return human, agent, proposal, best


def legend_handle(config, label):
    return Line2D([0], [0], color=config["line_color"], alpha=max(config["line_color_alpha"], 0.6),
                  linewidth=max(config["line_width"], 1.0), linestyle=config["line_style"],
                  marker=config["marker"] or None, markersize=min(config["marker_size"], 4) or None,
                  markeredgecolor=config["marker_edge_color"], label=label)


@contextmanager
def bev_window(half_m):
    """Official renderer with a wider window: BEV_PLOT_CONFIG['figure_margin'] sets both the map query radius and the
    axis limits of configure_bev_ax; None keeps the official (64, 64), i.e. +-32 m."""
    from navsim.visualization.config import BEV_PLOT_CONFIG

    saved = BEV_PLOT_CONFIG["figure_margin"]
    if half_m is not None:
        BEV_PLOT_CONFIG["figure_margin"] = (2 * half_m, 2 * half_m)
    try:
        yield
    finally:
        BEV_PLOT_CONFIG["figure_margin"] = saved


def zoom_half(*trajectories):
    """Half-width of a zoomed-out window that holds every pose, or None if the official +-32 m window does."""
    extent = max(float(np.abs(np.asarray(t)[:, :2]).max()) for t in trajectories)
    return None if extent <= VISIBLE_HALF_M else float(8 * math.ceil((extent + 6.0) / 8))


def fmt_sub(value):
    return f"{value:.2f}" if 0 < value < 1 else f"{value:.0f}"


def caption_lines(info):
    csv_row, feature = info["csv"], info["feature"]
    subs = " | ".join(f"{SHORT[f]} {fmt_sub(csv_row[f])}" for f in CAPTION_FIELDS)
    events = ", ".join(f"{name.replace('_', '-')} at {t:.1f} s" for name, t in info["events"].items() if t is not None)
    lines = [f"token {info['token']}  |  {feature['log_name']}",
             f"A28 PDMS {csv_row['score']:.3f}  ({subs})  |  command {feature['command']}",
             f"ego {feature['speed_0s']:.1f} m/s  |  GT 4 s: {feature['path_length_m']:.0f} m, heading "
             f"{feature['heading_change_4s_deg']:+.0f} deg" + (f"  |  PDM events: {events}" if events else "")]
    return lines


def bev_panel(scene, overlays, info, title, footer, legend, half_m=None):
    from navsim.visualization.bev import add_configured_bev_on_ax, add_trajectory_to_bev_ax
    from navsim.visualization.config import BEV_PLOT_CONFIG
    from navsim.visualization.plots import configure_ax, configure_bev_ax

    with bev_window(half_m):
        # plot_bev_with_agent, with the evaluated trajectory
        fig, ax = plt.subplots(1, 1, figsize=BEV_PLOT_CONFIG["figure_size"])
        add_configured_bev_on_ax(ax, scene.map_api, scene.frames[CURRENT])
        for trajectory, config in overlays:
            add_trajectory_to_bev_ax(ax, trajectory, config)
        configure_bev_ax(ax)
        configure_ax(ax)
    fig.text(0.5, 0.992, title, ha="center", va="top", fontsize=7.2, fontweight="bold", color=INK)
    fig.text(0.5, 0.955, "\n".join(caption_lines(info)), ha="center", va="top", fontsize=5.6, color=INK,
             linespacing=1.35)
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.035 + 0.022 * footer.count("\n")),
               ncol=len(legend), fontsize=5.6,
               frameon=False, handlelength=2.4, columnspacing=1.2, labelcolor=INK)
    fig.text(0.5, 0.012, footer, ha="center", va="bottom", fontsize=5.0, color=INK_2)
    return fig


def cameras_panel(scene, human, agent_trajectory, info, title):
    """plot_cameras_frame_with_agent's 3x3 layout with the evaluated trajectory; the figure is CAPTION_IN taller so
    the caption sits above the official grid, whose cells keep their size."""
    from navsim.visualization.bev import add_configured_bev_on_ax, add_trajectory_to_bev_ax
    from navsim.visualization.camera import add_camera_ax
    from navsim.visualization.config import CAMERAS_PLOT_CONFIG, TRAJECTORY_CONFIG
    from navsim.visualization.plots import configure_all_ax, configure_bev_ax

    width, height = CAMERAS_PLOT_CONFIG["figure_size"]
    frame = scene.frames[CURRENT]
    fig, ax = plt.subplots(3, 3, figsize=(width, height + CAPTION_IN))
    add_camera_ax(ax[0, 0], frame.cameras.cam_l0)
    add_camera_ax(ax[0, 1], frame.cameras.cam_f0)
    add_camera_ax(ax[0, 2], frame.cameras.cam_r0)
    add_camera_ax(ax[1, 0], frame.cameras.cam_l1)
    add_configured_bev_on_ax(ax[1, 1], scene.map_api, frame)
    add_trajectory_to_bev_ax(ax[1, 1], human, TRAJECTORY_CONFIG["human"])
    add_trajectory_to_bev_ax(ax[1, 1], agent_trajectory, TRAJECTORY_CONFIG["agent"])
    add_camera_ax(ax[1, 2], frame.cameras.cam_r1)
    add_camera_ax(ax[2, 0], frame.cameras.cam_l2)
    add_camera_ax(ax[2, 1], frame.cameras.cam_b0)
    add_camera_ax(ax[2, 2], frame.cameras.cam_r2)
    configure_all_ax(ax)
    configure_bev_ax(ax[1, 1])
    fig.tight_layout()
    total = height + CAPTION_IN
    fig.subplots_adjust(wspace=0.01, hspace=0.01, left=0.01, right=0.99, top=1 - (0.01 * height + CAPTION_IN) / total,
                        bottom=0.01 * height / total)
    lines = caption_lines(info)
    fig.text(0.5, 1 - 0.04 / total, f"{title}   |   {lines[0]}", ha="center", va="top", fontsize=9.5,
             fontweight="bold", color=INK)
    fig.text(0.5, 1 - 0.24 / total, f"{lines[1]}   |   {lines[2]}", ha="center", va="top", fontsize=8.2,
             color=INK)
    # The legend gets its own centred row: in a corner it collided with long caption lines (PDM event times).
    human_config, agent_config = TRAJECTORY_CONFIG["human"], TRAJECTORY_CONFIG["agent"]
    fig.legend(handles=[legend_handle(human_config, "Human GT (4 s)"),
                        legend_handle(agent_config, "A28 selected (eval seed)")],
               loc="upper center", bbox_to_anchor=(0.5, 1 - 0.38 / total), ncol=2, fontsize=7.5, frameon=False,
               handlelength=2.4, columnspacing=1.6, borderaxespad=0, labelcolor=INK)
    return fig


def save(fig, path, dpi):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)


def _render_log(task):
    """All selected scenes of one log (one SceneLoader per log, all 8 cameras of the current frame)."""
    from navsim.agents.drivoR.proposal_analysis import make_scene_loader
    from navsim.common.dataclasses import SensorConfig, Trajectory

    output_dir, log_name, items = task
    warnings.filterwarnings("ignore", message="invalid value encountered in cast")
    current = [CURRENT]
    cameras = SensorConfig(cam_f0=current, cam_l0=current, cam_l1=current, cam_l2=current, cam_r0=current,
                           cam_r1=current, cam_r2=current, cam_b0=current, lidar_pc=[])
    loader = make_scene_loader("test", [log_name], [item["token"] for item in items], cameras)
    human_config, agent_config, proposal_config, best_config = official_configs()
    done = []
    for item in items:
        token, category, stem = item["token"], item["category"], item["stem"]
        start, outputs, notes = time.time(), {}, []
        try:
            scene = loader.get_scene_from_token(token)
        except Exception as error:  # a camera image that cannot be read: draw the BEVs without the composite
            notes.append(f"camera images unavailable ({type(error).__name__}); composite skipped")
            front_only = SensorConfig(cam_f0=[], cam_l0=[], cam_l1=[], cam_l2=[], cam_r0=[], cam_r1=[], cam_r2=[],
                                      cam_b0=[], lidar_pc=[])
            scene = make_scene_loader("test", [log_name], [token], front_only).get_scene_from_token(token)
        human = scene.get_future_trajectory(POSES)
        assert np.allclose(human.poses, item["human"], atol=1e-6), token
        selected = Trajectory(item["trajectory"])
        proposals = [Trajectory(p) for p in item["proposals"]]
        rows = np.asarray(item["proposal_rows"])
        best_index = int(np.argmax(rows[:, PDM_FIELDS.index("score")]))
        best_score, selected_score = rows[best_index, -1], rows[item["selected"], -1]
        show_best = best_score > selected_score + 1e-9
        title = CATEGORY_TITLE[category]
        legend_a = [legend_handle(human_config, "Human GT (4 s)"),
                    legend_handle(agent_config, "A28 selected (eval seed)")]
        official_note = "official NAVSIM BEV (navsim.visualization), window \u00b132 m"

        # (a) plain official panel, plus a zoomed-out one if a pose leaves the +-32 m window
        overlays_a = [(human, human_config), (selected, agent_config)]
        path = output_dir / "a_official_bev/panels" / category / f"{stem}.png"
        save(bev_panel(scene, overlays_a, item, title, official_note, legend_a), path, PANEL_DPI)
        outputs["a"] = path
        half = zoom_half(human.poses, selected.poses)
        if half is not None:
            path = output_dir / "a_official_bev/panels" / category / f"{stem}_zoom{half:.0f}m.png"
            footer = f"official renderer zoomed out to \u00b1{half:.0f} m (equal aspect; official window \u00b132 m)"
            save(bev_panel(scene, overlays_a, item, title, footer, legend_a, half), path, PANEL_DPI)
            outputs["a_zoom"] = path

        # (b) the same + all 64 proposals (thin) and the proposal with the best official PDMS if it beats the choice
        overlays_b = [(proposal, proposal_config) for proposal in proposals]
        legend_b = [legend_handle(proposal_config, "64 proposals")]
        if show_best:
            overlays_b.append((proposals[best_index], best_config))
            legend_b.append(legend_handle(best_config, f"best official PDMS (#{best_index})"))
        overlays_b += overlays_a
        legend_b += legend_a
        info_b = dict(item)
        better = int((rows[:, -1] > selected_score + 1e-9).sum())  # proposals the scorer should have preferred
        failed = rows[:, -1] == 0
        footer = (f"64 proposals, official PDMS: best {best_score:.3f} (#{best_index}), median "
                  f"{np.median(rows[:, -1]):.2f}, {int(failed.sum())} at 0  |  A28 picked #{item['selected']}: "
                  f"{better} of 64 score higher")
        path = output_dir / "b_official_bev_proposals/panels" / category / f"{stem}.png"
        save(bev_panel(scene, overlays_b, info_b, title, footer, legend_b), path, PANEL_DPI)
        outputs["b"] = path
        extents = np.abs(np.asarray(item["proposals"])[:, :, :2]).max(axis=(1, 2))
        spread = np.asarray(item["proposals"])[extents <= np.percentile(extents, 90)]
        half_b = zoom_half(human.poses, selected.poses, proposals[best_index].poses, *spread)
        if half_b is not None:
            path = output_dir / "b_official_bev_proposals/panels" / category / f"{stem}_zoom{half_b:.0f}m.png"
            footer_zoom = footer + (f"\nofficial renderer zoomed out to \u00b1{half_b:.0f} m (equal aspect; "
                                    "official window \u00b132 m)")
            save(bev_panel(scene, overlays_b, info_b, title, footer_zoom, legend_b, half_b), path, PANEL_DPI)
            outputs["b_zoom"] = path

        # (c) official camera composite
        if scene.frames[CURRENT].cameras.cam_l0.image is not None:
            path = output_dir / "c_official_cameras_bev/panels" / category / f"{stem}.png"
            save(cameras_panel(scene, human, selected, item, title), path, CAMERA_DPI)
            outputs["c"] = path
        done.append(dict(token=token, category=category, stem=stem, notes=notes, n_proposals_better=better,
                         best_proposal=best_index, best_proposal_score=float(best_score),
                         selected_proposal_score=float(selected_score), n_proposals_pdms0=int(failed.sum()),
                         median_proposal_score=float(np.median(rows[:, -1])),
                         outputs={key: str(value.relative_to(output_dir)) for key, value in outputs.items()},
                         seconds=round(time.time() - start, 1)))
    return done


def montage(paths, header_lines, out_path, tile_width, columns):
    from PIL import Image, ImageDraw, ImageFont

    font_path = matplotlib.font_manager.findfont("DejaVu Sans")
    bold_path = matplotlib.font_manager.findfont(matplotlib.font_manager.FontProperties(family="DejaVu Sans",
                                                                                        weight="bold"))
    tiles = []
    for path in paths:
        with Image.open(path) as image:
            image = image.convert("RGB")
            tiles.append(image.resize((tile_width, round(image.height * tile_width / image.width)),
                                      Image.Resampling.LANCZOS))
    rows = math.ceil(len(tiles) / columns)
    tile_height = max(tile.height for tile in tiles)
    gap, header = 12, 30 + 34 * len(header_lines)
    canvas = Image.new("RGB", (columns * tile_width + (columns + 1) * gap,
                               header + rows * tile_height + (rows + 1) * gap), "white")
    draw = ImageDraw.Draw(canvas)
    for i, line in enumerate(header_lines):
        draw.text((gap + 4, 14 + 34 * i), line, fill=INK if i == 0 else INK_2,
                  font=ImageFont.truetype(bold_path if i == 0 else font_path, 30 if i == 0 else 22))
    for k, tile in enumerate(tiles):
        r, c = divmod(k, columns)
        canvas.paste(tile, (gap + c * (tile_width + gap), header + gap + r * (tile_height + gap)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True, **({"quality": 92} if out_path.suffix == ".jpg" else {}))


def thumbnail(path, out_path, width=520):
    from PIL import Image

    with Image.open(path) as image:
        image = image.convert("RGB")
        image.resize((width, round(image.height * width / image.width)), Image.Resampling.LANCZOS) \
            .save(out_path, quality=85)


def render(args):
    from navsim.agents.drivoR.proposal_analysis import SPLITS

    # Only CAM_F0 is stored locally; the other cameras come from OSS (read at image-load time, cached on disk).
    os.environ["NAVSIM_OSS_SENSOR_BLOBS_PATH"] = SPLITS["test"]["oss"]
    verification = json.loads((args.output_dir / "data/verification.json").read_text())
    if not verification["passed"]:
        raise SystemExit("[render] the official PDMS verification failed; see data/verification.csv")
    selection = json.loads((args.output_dir / "data/selection.json").read_text())
    features = pd.read_csv(args.output_dir / "data/scene_features.csv", keep_default_na=False,
                           na_values=[""]).set_index("token")
    csv_rows = read_eval_csv(args.eval_dir)
    picks = selected_tokens(args.output_dir)
    if args.limit:
        picks = picks[:args.limit]
    by_log, numbering = defaultdict(list), Counter()
    for category, token in picks:
        numbering[category] += 1
        result = json.loads((args.output_dir / "data/scores" / f"{token}.json").read_text())
        with np.load(args.output_dir / "data/infer" / f"{token}.npz") as data:
            item = dict(token=token, category=category, stem=f"{numbering[category]:02d}_{token}",
                        trajectory=data["trajectory"], proposals=data["proposals"], human=data["human"],
                        selected=int(data["selected"]))
        feature = features.loc[token]
        item.update(proposal_rows=result["proposal_rows"], events=result["events"],
                    csv={field: float(csv_rows.loc[token, field]) for field in PDM_FIELDS},
                    feature=dict(log_name=feature["log_name"], command=feature["command"],
                                 speed_0s=float(feature["speed_0s"]), path_length_m=float(feature["path_length_m"]),
                                 heading_change_4s_deg=float(feature["heading_change_4s_deg"])))
        by_log[feature["log_name"]].append(item)
    tasks = sorted(((args.output_dir, log, items) for log, items in by_log.items()), key=lambda t: -len(t[2]))
    print(f"[render] {len(picks)} scenes from {len(tasks)} logs, {args.workers} workers", flush=True)
    start, records = time.time(), []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for index, done in enumerate(pool.map(_render_log, tasks), start=1):
            records.extend(done)
            print(f"[render] {index}/{len(tasks)} logs, {len(records)} scenes, {time.time() - start:.0f}s", flush=True)
    order = {(category, token): i for i, (category, token) in enumerate(picks)}
    records.sort(key=lambda r: order[(r["category"], r["token"])])
    (args.output_dir / "data/render_records.json").write_text(json.dumps(records, indent=1), encoding="utf-8")

    # montages: per type and category; a scene's zoomed-out panel follows its official panel
    categories = {c["name"]: c for c in selection["categories"]}
    for name in CATEGORY_TITLE:
        mine_records = [r for r in records if r["category"] == name]
        if not mine_records:
            continue
        header = [f"{CATEGORY_TITLE[name]}  ({len(mine_records)} of {categories[name]['eligible']} eligible navtest "
                  f"scenes, seeded random choice, seed {selection['seed']})", f"Rule: {CATEGORY_RULE[name]}"]
        for kind, keys, width, columns in (("a_official_bev", ("a", "a_zoom"), 1000, 4),
                                           ("b_official_bev_proposals", ("b", "b_zoom"), 1000, 4),
                                           ("c_official_cameras_bev", ("c",), 1500, 2)):
            paths = [args.output_dir / r["outputs"][key] for r in mine_records for key in keys if key in r["outputs"]]
            if paths:
                montage(paths, [f"{TYPES[kind]}  -  " + header[0], header[1]],
                        args.output_dir / kind / "montage" / f"{name}{MONTAGE_SUFFIX[kind]}", width, columns)
        print(f"[render] montage {name}", flush=True)

    thumbs = args.output_dir / "index_assets/thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)
    for record in records:
        for key in ("a", "b", "c"):
            if key in record["outputs"]:
                thumbnail(args.output_dir / record["outputs"][key],
                          thumbs / f"{record['category']}_{record['stem']}_{key}.jpg")
    write_index(args, selection, records, csv_rows, verification)
    write_readme(args, selection, records, verification)
    print(f"[render] done in {time.time() - start:.0f}s -> {args.output_dir / 'index.html'}", flush=True)


# ============================================================================ stage 5: front camera (CPU add-on)
# The front camera (CAM_F0) of every rendered scene at the BEV's current frame, saved under the same
# <category>/NN_<token> name as its BEV panels: the original sensor-blob JPEG, bytes unchanged (no overlay, resize or
# crop). Only if that file were missing locally would the pixels the NAVSIM loader returns be saved, as lossless PNG.

FRONT_ROW_HEIGHT = 720   # pair montage rows: front view 1280x720 next to the (a) BEV panel at 720x720
FRONT_CHECKS = ("scene_current_frame_is_token", "same_file_as_agent_input", "pixels_equal_agent_input",
                "native_1920x1080", "neighbour_frames_have_other_images")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _front_log(task):
    """Front camera of the BEV's current frame for the selected scenes of one log, with the checks that tie the image
    to that frame: the log frame carrying the scene token is scene.frames[CURRENT] (same token and timestamp); its
    CAM_F0 file is the one scene.get_agent_input().cameras[-1].cam_f0 was loaded from (same path, identical pixels);
    the previous and next frames (-0.5 s / +0.5 s) have other CAM_F0 images, so an off-by-one frame would show."""
    from PIL import Image

    from navsim.agents.drivoR.proposal_analysis import make_scene_loader
    from navsim.common.dataclasses import SensorConfig
    from navsim.common.oss_image import load_camera_image

    output_dir, log_name, items = task
    data_root = Path(os.environ["OPENSCENE_DATA_ROOT"])
    blobs = data_root / "sensor_blobs/test"
    with open(data_root / "navsim_logs/test" / f"{log_name}.pkl", "rb") as stream:
        frames = pickle.load(stream)
    position = {frame["token"]: i for i, frame in enumerate(frames)}
    front_only = SensorConfig(cam_f0=[CURRENT], cam_l0=[], cam_l1=[], cam_l2=[], cam_r0=[], cam_r1=[], cam_r2=[],
                              cam_b0=[], lidar_pc=[])
    loader = make_scene_loader("test", [log_name], [item["token"] for item in items], front_only)
    rows = []
    for item in items:
        token = item["token"]
        i = position[token]
        frame = frames[i]
        data_path = frame["cams"]["CAM_F0"]["data_path"]
        source = blobs / data_path
        row = dict(token=token, category=item["category"], stem=item["stem"], log_name=log_name,
                   frame_index_in_log=i, frame_timestamp_us=int(frame["timestamp"]),
                   frame_time_utc=datetime.fromtimestamp(frame["timestamp"] / 1e6, tz=timezone.utc)
                   .isoformat(timespec="milliseconds"),
                   camera_token=Path(data_path).stem, data_path=data_path, file=None, format="missing", passed=False)
        try:
            scene = loader.get_scene_from_token(token)
            camera = scene.get_agent_input().cameras[-1].cam_f0
            if camera.image is None:
                raise FileNotFoundError(data_path)
        except Exception as error:  # reported per scene, never silently skipped
            row["error"] = f"{type(error).__name__}: {error}"
            rows.append(row)
            continue
        folder = output_dir / FRONT_DIR / "panels" / item["category"]
        folder.mkdir(parents=True, exist_ok=True)
        if source.is_file():
            target = folder / f"{item['stem']}.jpg"
            shutil.copyfile(source, target)
            row["format"] = "jpeg_copy"
            row["bytes_identical_to_sensor_blob"] = sha256_file(source) == sha256_file(target)
        else:
            target = folder / f"{item['stem']}.png"
            Image.fromarray(camera.image).save(target)
            row["format"] = "png_lossless_from_loader"
            row["bytes_identical_to_sensor_blob"] = None
        with Image.open(target) as image:
            row["width"], row["height"] = image.size
        row["file"] = str(target.relative_to(output_dir))
        row["sha256"] = sha256_file(target)
        current = scene.frames[CURRENT]  # the frame bev_panel draws (= official num_history_frames - 1)
        row["scene_current_frame_is_token"] = bool(scene.scene_metadata.num_history_frames - 1 == CURRENT
                                                   and current.token == token
                                                   and int(current.timestamp) == row["frame_timestamp_us"])
        row["same_file_as_agent_input"] = bool(camera.image_path == data_path == current.cameras.cam_f0.image_path)
        row["pixels_equal_agent_input"] = bool(np.array_equal(load_camera_image(target.parent, target.name),
                                                              camera.image))
        row["native_1920x1080"] = (row["width"], row["height"]) == (1920, 1080)
        reference = sha256_file(source) if source.is_file() else None
        neighbours_differ = True
        for side, j in (("prev", i - 1), ("next", i + 1)):
            if not 0 <= j < len(frames):
                continue
            other = frames[j]["cams"]["CAM_F0"]["data_path"]
            other_file = blobs / other
            differs = other != data_path and (reference is None or not other_file.is_file()
                                              or sha256_file(other_file) != reference)
            row[f"{side}_camera_token"] = Path(other).stem
            row[f"{side}_dt_s"] = round((frames[j]["timestamp"] - frame["timestamp"]) / 1e6, 3)
            neighbours_differ &= bool(differs)
        row["neighbour_frames_have_other_images"] = neighbours_differ
        row["passed"] = all(row[name] for name in FRONT_CHECKS) and row["bytes_identical_to_sensor_blob"] is not False
        rows.append(row)
    return rows


def wrap_text(draw, text, font, max_width):
    lines, line = [], ""
    for word in text.split(" "):
        candidate = f"{line} {word}".strip()
        if line and draw.textlength(candidate, font=font) > max_width:
            lines.append(line)
            line = word
        else:
            line = candidate
    return lines + [line]


def pair_montage(rows, header_lines, out_path, row_height=FRONT_ROW_HEIGHT):
    """One row per scene under a one-line title: the front camera (left) and the official BEV panel (right), both
    only scaled to the row height. Nothing is drawn on either image."""
    from PIL import Image, ImageDraw, ImageFont

    font_path = matplotlib.font_manager.findfont("DejaVu Sans")
    bold_path = matplotlib.font_manager.findfont(matplotlib.font_manager.FontProperties(family="DejaVu Sans",
                                                                                        weight="bold"))
    gap, title_height = 12, 40
    pairs = []
    for title, left, right in rows:
        scaled = []
        for path in (left, right):
            with Image.open(path) as image:
                image = image.convert("RGB")
                scaled.append(image.resize((round(image.width * row_height / image.height), row_height),
                                           Image.Resampling.LANCZOS))
        pairs.append((title, scaled))
    width = max(sum(image.width for image in scaled) + 3 * gap for _, scaled in pairs)
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    fonts = [ImageFont.truetype(bold_path, 30)] + [ImageFont.truetype(font_path, 22)] * (len(header_lines) - 1)
    header = [(line, font) for text, font in zip(header_lines, fonts)
              for line in wrap_text(measure, text, font, width - 2 * gap - 8)]
    top = 16 + sum(40 if font is fonts[0] else 30 for _, font in header) + 8
    canvas = Image.new("RGB", (width, top + len(pairs) * (title_height + row_height + gap) + gap), "white")
    draw = ImageDraw.Draw(canvas)
    y = 16
    for line, font in header:
        draw.text((gap + 4, y), line, fill=INK if font is fonts[0] else INK_2, font=font)
        y += 40 if font is fonts[0] else 30
    title_font = ImageFont.truetype(font_path, 24)
    y = top
    for title, scaled in pairs:
        draw.text((gap + 4, y + 8), title, fill=INK, font=title_font)
        x = gap
        for image in scaled:
            canvas.paste(image, (x, y + title_height))
            x += image.width + gap
        y += title_height + row_height + gap
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)


def front(args):
    """CPU add-on after render (no inference, no re-rendering): the current-frame front camera of every rendered scene
    with its checks (data/front_camera_check.csv/json), front + BEV pair montages, index thumbnails; refreshes
    index.html and README.md."""
    from navsim.agents.drivoR.proposal_analysis import SPLITS

    os.environ["NAVSIM_OSS_SENSOR_BLOBS_PATH"] = SPLITS["test"]["oss"]  # fallback only; CAM_F0 is stored locally
    records_path = args.output_dir / "data/render_records.json"
    if not records_path.exists():
        raise SystemExit("[front] data/render_records.json is missing: run the render stage first")
    records = json.loads(records_path.read_text())
    selection = json.loads((args.output_dir / "data/selection.json").read_text())
    verification = json.loads((args.output_dir / "data/verification.json").read_text())
    picks = selected_tokens(args.output_dir)
    if [(record["category"], record["token"]) for record in records] != picks:
        raise SystemExit("[front] data/render_records.json does not match data/selection.json: re-run render first")
    features = pd.read_csv(args.output_dir / "data/scene_features.csv", keep_default_na=False,
                           na_values=[""]).set_index("token")
    csv_rows = read_eval_csv(args.eval_dir)
    by_log = defaultdict(list)
    for record in records:
        by_log[features.loc[record["token"], "log_name"]].append(
            {key: record[key] for key in ("token", "category", "stem")})
    tasks = sorted(((args.output_dir, log, items) for log, items in by_log.items()), key=lambda t: -len(t[2]))
    print(f"[front] {len(records)} scenes from {len(tasks)} logs, {args.workers} workers", flush=True)
    start, checks = time.time(), []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for done in pool.map(_front_log, tasks):
            checks.extend(done)
    order = {pick: i for i, pick in enumerate(picks)}
    checks.sort(key=lambda row: order[(row["category"], row["token"])])
    pd.DataFrame(checks).to_csv(args.output_dir / "data/front_camera_check.csv", index=False)
    present = [row for row in checks if row["file"]]
    deltas = {side: [row[f"{side}_dt_s"] for row in present if f"{side}_dt_s" in row] for side in ("prev", "next")}
    summary = dict(
        scenes=len(checks), formats=dict(Counter(row["format"] for row in checks)),
        missing=[row["token"] for row in checks if not row["file"]],
        sizes=dict(Counter(f"{row['width']}x{row['height']}" for row in present)),
        bytes_identical_to_sensor_blob=sum(row.get("bytes_identical_to_sensor_blob") is True for row in present),
        checks_passed={name: sum(bool(row.get(name)) for row in checks) for name in FRONT_CHECKS},
        neighbour_dt_s={side: [min(values), max(values)] for side, values in deltas.items() if values},
        # neighbours that are not 0.5 s away: a gap in the log next to the current frame (the current frame is unaffected)
        neighbour_gaps=[dict(token=row["token"], side=side, dt_s=row[f"{side}_dt_s"]) for row in present
                        for side in ("prev", "next") if abs(abs(row.get(f"{side}_dt_s", 0.5)) - 0.5) > 0.05],
        all_passed=all(row["passed"] for row in checks), failed=[row["token"] for row in checks if not row["passed"]],
        examples=[{key: row.get(key) for key in ("token", "frame_index_in_log", "frame_timestamp_us",
                                                  "frame_time_utc", "camera_token", "prev_camera_token",
                                                  "prev_dt_s", "next_camera_token", "next_dt_s", "file")}
                  for row in present[::max(1, len(present) // 5)][:5]])
    (args.output_dir / "data/front_camera_check.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"[front] {json.dumps({k: v for k, v in summary.items() if k != 'examples'})} "
          f"{time.time() - start:.0f}s", flush=True)
    if not summary["all_passed"]:
        raise SystemExit(f"[front] {len(summary['failed'])} scenes failed the front-camera checks: "
                         f"{summary['failed'][:5]}; see data/front_camera_check.csv")

    files = {(row["category"], row["token"]): row["file"] for row in checks}
    for record in records:
        record["outputs"]["d"] = files[(record["category"], record["token"])]
    records_path.write_text(json.dumps(records, indent=1), encoding="utf-8")
    categories = {category["name"]: category for category in selection["categories"]}
    for name in CATEGORY_TITLE:
        mine_records = [record for record in records if record["category"] == name]
        if not mine_records:
            continue
        rows = [(f"token {record['token']}  |  {CATEGORY_TITLE[name]}  |  A28 PDMS "
                 f"{csv_rows.loc[record['token'], 'score']:.3f}",
                 args.output_dir / record["outputs"]["d"], args.output_dir / record["outputs"]["a"])
                for record in mine_records]
        header = [f"{TYPES[FRONT_DIR]}  -  {CATEGORY_TITLE[name]}  ({len(mine_records)} of "
                  f"{categories[name]['eligible']} eligible navtest scenes, seeded random choice, seed "
                  f"{selection['seed']})",
                  "Left: front camera CAM_F0 at the BEV's current frame (original JPEG). Right: the official NAVSIM BEV "
                  "panel of a_official_bev. Both are only scaled to the row height; nothing is drawn on them.",
                  f"Rule: {CATEGORY_RULE[name]}"]
        pair_montage(rows, header, args.output_dir / FRONT_DIR / "montage" / f"{name}{MONTAGE_SUFFIX[FRONT_DIR]}")
        print(f"[front] montage {name}", flush=True)
    thumbs = args.output_dir / "index_assets/thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)
    for record in records:
        thumbnail(args.output_dir / record["outputs"]["d"], thumbs / f"{record['category']}_{record['stem']}_d.jpg")
    write_index(args, selection, records, csv_rows, verification)
    write_readme(args, selection, records, verification)
    print(f"[front] done in {time.time() - start:.0f}s -> {args.output_dir / FRONT_DIR}", flush=True)


def scene_summary(record, csv_rows):
    row = csv_rows.loc[record["token"]]
    subs = " | ".join(f"{SHORT[f]} {fmt_sub(row[f])}" for f in CAPTION_FIELDS)
    return f"PDMS {row['score']:.3f} ({subs})"


def write_index(args, selection, records, csv_rows, verification):
    features = pd.read_csv(args.output_dir / "data/scene_features.csv", keep_default_na=False,
                           na_values=[""]).set_index("token")
    esc = html.escape
    nav, sections = [], []
    by_category = defaultdict(list)
    for record in records:
        by_category[record["category"]].append(record)
    for category in selection["categories"]:
        name = category["name"]
        nav.append(f'<a href="#{name}">{esc(category["title"])} <span>{len(category["selected"])}/'
                   f'{category["eligible"]}</span></a>')
        montages = " · ".join(f'<a href="{kind}/montage/{name}{MONTAGE_SUFFIX[kind]}">{label}</a>'
                              for kind, label in (("a_official_bev", "montage (a)"),
                                                  ("b_official_bev_proposals", "montage (b)"),
                                                  ("c_official_cameras_bev", "montage (c)"),
                                                  (FRONT_DIR, "montage (d) front camera + BEV"))
                              if (args.output_dir / kind / "montage" / f"{name}{MONTAGE_SUFFIX[kind]}").exists())
        cards = []
        for record in by_category.get(name, []):
            feature = features.loc[record["token"]]
            outputs = record["outputs"]
            thumbs = "".join(
                f'<div class="thumbs {row}">' + "".join(
                    f'<a href="{esc(outputs[key])}" title="{label}"><img loading="lazy" alt="{label}" '
                    f'src="index_assets/thumbs/{name}_{record["stem"]}_{key}.jpg"></a>'
                    for key, label in keys if key in outputs) + "</div>"
                for row, keys in (("ad", (("a", "official BEV"), ("d", "front camera, current frame"))),
                                  ("bc", (("b", "BEV + 64 proposals"), ("c", "cameras + BEV")))))
            zooms = " · ".join(f'<a href="{esc(outputs[key])}">{label}</a>' for key, label in
                               (("a_zoom", "zoom (a)"), ("b_zoom", "zoom (b)")) if key in outputs)
            notes = "; ".join(record["notes"])
            cards.append(
                f'<div class="card">{thumbs}<div class="meta">'
                f'<b>{esc(record["token"])}</b> <span class="muted">{esc(feature["log_name"])}</span><br>'
                f'A28 {esc(scene_summary(record, csv_rows))} · command {esc(feature["command"])}<br>'
                f'ego {feature["speed_0s"]:.1f} m/s · GT 4 s {feature["path_length_m"]:.0f} m, '
                f'{feature["heading_change_4s_deg"]:+.0f}° · {record["n_proposals_better"]}/64 proposals score '
                f'higher than the pick (best {record["best_proposal_score"]:.3f})'
                + (f"<br>{zooms}" if zooms else "") + (f'<br><span class="warn">{esc(notes)}</span>' if notes else "")
                + "</div></div>")
        sections.append(
            f'<section id="{name}"><h2>{esc(category["title"])}</h2>'
            f'<p class="rule"><b>{category["eligible"]}</b> eligible navtest scenes, {len(category["selected"])} '
            f'shown (seeded random, seed {selection["seed"]}). Rule: {esc(category["rule"])}</p>'
            f'<p>{montages}</p><div class="grid">{"".join(cards) or "<p>No eligible scene.</p>"}</div></section>')
    verified = (f"{verification['scenes']} drawn trajectories re-scored with the official PDM scorer: "
                f"max |recomputed - CSV| = {verification['max_abs_diff_vs_csv']:.1e}; "
                f"{verification['trajectories_bitwise_equal_to_eval_dump']}/{verification['scenes']} trajectories "
                f"bitwise equal to the evaluation's own trajectory dump.")
    front_check = args.output_dir / "data/front_camera_check.json"
    if front_check.exists():
        front_summary = json.loads(front_check.read_text())
        front_note = (f"Front camera (d) = the original CAM_F0 JPEG of the BEV's current frame, copied byte for byte "
                      f"({front_summary['bytes_identical_to_sensor_blob']}/{front_summary['scenes']} scenes, "
                      f"{', '.join(front_summary['sizes'])}); all checks tying it to that frame "
                      f"{'passed' if front_summary['all_passed'] else 'did NOT pass'} "
                      f"(data/front_camera_check.csv).")
    else:
        front_note = ""
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>A28 trajectory BEV gallery</title>
<style>
:root {{ --surface: #fcfcfb; --ink: #0b0b0b; --ink2: #52514e; --line: #e1e0d9; --accent: #2a78d6; }}
body {{ margin: 0; background: var(--surface); color: var(--ink); font: 14px/1.45 system-ui, sans-serif; }}
header, main {{ max-width: 1500px; margin: 0 auto; padding: 16px; }}
h1 {{ font-size: 22px; margin: 8px 0; }} h2 {{ font-size: 18px; margin: 28px 0 4px; }}
nav {{ display: flex; flex-wrap: wrap; gap: 6px; }}
nav a {{ border: 1px solid var(--line); border-radius: 6px; padding: 3px 8px; color: var(--ink); text-decoration: none;
        font-size: 13px; }}
nav a span {{ color: var(--ink2); }}
a {{ color: var(--accent); }}
.rule, .muted {{ color: var(--ink2); }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(560px, 1fr)); gap: 14px; }}
.card {{ border: 1px solid var(--line); border-radius: 8px; padding: 8px; background: white; }}
.thumbs {{ display: grid; gap: 4px; align-items: start; }}
.thumbs.ad {{ grid-template-columns: 1fr 1.778fr; }}  /* equal heights: BEV 1:1, front camera 16:9 */
.thumbs.bc {{ grid-template-columns: 1fr 1.575fr; margin-top: 4px; }}  /* BEV 1:1, composite 3000x1905 */
.thumbs img {{ width: 100%; height: auto; display: block; }}
.meta {{ font-size: 12.5px; margin-top: 6px; }}
.warn {{ color: #b3261e; }}
@media (max-width: 640px) {{ .grid {{ grid-template-columns: 1fr; }} .thumbs.ad, .thumbs.bc {{ grid-template-columns: 1fr; }} }}
</style></head><body>
<header><h1>A28 trajectories on mined navtest situations — official NAVSIM BEV</h1>
<p>A28 = DrivoR Action-DiT + future registers (navtest PDMS 94.04). Trajectories are recomputed exactly as the
evaluation ran them (saved config, per-scene seed navsim_scene_seed_v1 with base seed 2, FP32) and drawn with the
unchanged official renderer (<code>navsim/visualization</code>). {esc(verified)} {esc(front_note)}
Each card: official BEV (a) next to the front camera at the same frame (d), then BEV + 64 proposals (b) and the
8-camera composite (c). Thumbnails link to the full-resolution files; see README.md for the folders, the selection rules and seeds.
Green = human GT (4 s), red = A28 selected (official colours), grey = the 64 proposals, dashed violet = the proposal
with the best official PDMS when it beats the chosen one.</p>
<nav>{"".join(nav)}</nav></header>
<main>{"".join(sections)}</main></body></html>
"""
    (args.output_dir / "index.html").write_text(page, encoding="utf-8")


def write_readme(args, selection, records, verification):
    """Chinese README: folders, selection rules / seeds / eligible counts, verification, notes, observations."""
    total_size = sum(f.stat().st_size for f in args.output_dir.rglob("*") if f.is_file())
    zooms = sum(1 for r in records if "a_zoom" in r["outputs"])
    no_camera = [r["token"] for r in records if "c" not in r["outputs"]]
    front_check = args.output_dir / "data/front_camera_check.json"
    front_summary = json.loads(front_check.read_text()) if front_check.exists() else None
    lines = [
        "# A28 轨迹可视化：NAVSIM 官方 BEV，按场景类型挖掘",
        "",
        f"生成：{datetime.now():%Y-%m-%d %H:%M}，脚本 `DrivoR/scripts/viz/a28_trajectory_bev.py`（启动器 "
        "`DrivoR/scripts/viz/run_a28_trajectory_bev.sh`）。",
        "",
        "模型：A28（DrivoR Action-DiT + future registers，navtrain repeat，navtest PDMS 94.04）。",
        f"评测目录：`{args.eval_dir.relative_to(DRIVOR_ROOT)}`；逐场景结果 `{EVAL_CSV}`；"
        f"checkpoint 见该目录 `seed_protocol.json`。",
        "",
        "## 目录",
        "",
        "| 目录 | 内容 |",
        "|---|---|",
        "| `a_official_bev/panels/<类别>/NN_<token>.png` | 官方 BEV（原样调用 `navsim/visualization`）：人类 GT（绿）+ A28 "
        "选中轨迹（红）。官方窗口 ±32 m（`figure_margin=(64,64)`）、官方 5×5 in 画布，400 dpi（2000×2000 px）。 |",
        "| `a_official_bev/panels/<类别>/NN_<token>_zoom<H>m.png` | 轨迹超出 ±32 m 时额外的缩小视图：同一渲染器，只把 "
        "`BEV_PLOT_CONFIG[\"figure_margin\"]` 临时设为 (2H, 2H)（地图查询半径和坐标范围一起放大，等比例、无拉伸），"
        "范围写在图下方。 |",
        "| `b_official_bev_proposals/panels/...` | 同 (a)，另加 64 条 proposal（细灰线），以及官方 PDMS 最高的 proposal"
        "（紫色虚线小点，仅当它比 A28 选中的更好时画出；画在 GT/A28 之上，自车几乎不动时它短到落在自车框里也看得见）；"
        "图下方给出 64 条 proposal 的官方 PDMS 统计，以及有几条 proposal 的官方 PDMS 高于 A28 选中的那条。 |",
        "| `c_official_cameras_bev/panels/...` | 官方 8 相机 + BEV 拼图（`plot_cameras_frame_with_agent` 的 3×3 布局，"
        "网格单元保持官方尺寸，上方加标题和图例两行），250 dpi。 |",
        "| `<类型>/montage/<类别>.png`（(c) 为 `.jpg`，quality 92） | 每个类别一张拼图（与单张高清图分开存放）；(a)(b) "
        "中需要缩小视图的场景，其缩小图紧跟在官方图后面。单张图全部是 PNG。 |",
    ]
    if front_summary:
        lines.append(
            f"| `{FRONT_DIR}/panels/<类别>/NN_<token>.jpg`，`{FRONT_DIR}/montage/<类别>.png` | BEV 当前帧（`scene.frames[3]`，"
            "即 `get_agent_input().cameras[-1]`）的前视相机 CAM_F0 原图：sensor blob 里的原始 JPEG 逐字节复制（1920×1080），"
            "不叠加、不缩放、不裁剪；文件名与 `a_official_bev/panels` 一一对应。拼图每个场景一行（标题：token、类别、A28 PDMS），"
            "左边前视图、右边 (a) 的官方 BEV 原图，两者只缩放到同一行高，没有画任何东西。 |")
    lines += [
        "| `index.html` | 浏览页：按类别列出缩略图（每个场景：(a) 与同一帧的前视图 (d) 并排，下面是 (b) 和 (c)），"
        "点击打开高清原图。 |",
        "| `data/` | `scene_features.csv`（全部 12146 个 navtest 场景的挖掘特征）、`selection.json`（类别、规则、合格数、"
        "选中 token、seed）、`infer/<token>.npz`（64 条 proposal、打分、选中轨迹、评测时转存的轨迹）、"
        "`scores/<token>.json`（官方 PDMS）、`verification.csv/json`、`render_records.json`"
        + ("、`front_camera_check.csv/json`（前视图与 BEV 当前帧的对应校验）" if front_summary else "") + "。 |",
        "| `logs/` | 各阶段日志。 |",
        "",
        "每张图的标题：类别、token、log、A28 的 PDMS 与子分数（取自评测 CSV）、driving command、当前车速、GT 4 s 的路程和"
        "航向变化；失败场景还给出官方打分器找到的事件时刻（collision / ttc / off-road）。图中文字为英文（本机无中文字体）。",
        "",
        "## 轨迹从哪来、怎么验证",
        "",
        "- 不直接调用 `plot_bev_with_agent(scene, agent)`：它内部调用 `agent.compute_trajectory`，不带评测的逐场景随机种子，"
        "而 A28 的 flow matching 要采样噪声，画出来就不是被评测的那条轨迹。这里按评测流程（`run_pdm_score_multi_gpu.py` → "
        "`AgentLightningModule.predict_step_drivor`）重算：用评测保存的 hydra 配置构建 agent，`scene.get_agent_input()` → "
        "agent 自己的 feature builder，batch=1，`scene_randomness(base_seed=2, token)`，precision 32-true（不开 TF32），"
        "取 `output[\"trajectory\"]`（= 打分最高的 proposal）；再用官方绘图函数原样画出。",
        f"- 重算的轨迹与评测本身转存的轨迹（`{EVAL_DUMP.relative_to(DRIVOR_ROOT)}`）逐位比较："
        f"{verification['trajectories_bitwise_equal_to_eval_dump']}/{verification['scenes']} 条逐位相同，"
        f"最大差 {verification['max_abs_trajectory_diff_vs_eval_dump']:.1e} m。",
        f"- 每条画出的轨迹都用官方 PDM 打分器（`navsim.evaluate.pdm_score.pdm_score`，评测配置里的 simulator/scorer，"
        f"navtest metric cache）重新打分，与 CSV 对应行逐项比较 7 个字段：最大 |重算 − CSV| = "
        f"**{verification['max_abs_diff_vs_csv']:.1e}**（{verification['scenes']} 个场景，容差 {verification['tolerance']:g}，"
        f"{'通过' if verification['passed'] else '未通过'}）。逐场景结果在 `data/verification.csv`。",
        f"- 64 条 proposal 的官方 PDMS 用 `navsim.evaluate.pairwise_pdm_score.pairwise_pdm_scores`（与 `pdm_score` 等价，"
        f"一次模拟所有候选）；它对选中那条的结果与 `pdm_score` 的最大差 {verification['max_pairwise_vs_official_diff']:.1e}。",
        "- 只报告 CSV / 官方打分器给出的逐场景数字，不计算任何聚合 NAVSIM 指标。",
        "",
        "## 场景挖掘：类别、规则、合格数",
        "",
        f"特征只来自场景 pickle（GT 未来轨迹、driving command、标注框）和 nuPlan 地图（路口、lane connector 的转向类型和"
        f"红绿灯、停车场、同一 lane group 内的换道），CPU 上对全部 {selection['navtest_scenes']} 个 navtest 场景计算，"
        f"不看模型。每个类别在合格场景里用固定种子随机抽取（`random.Random(\"{selection['seed']}:<类别>\")` 打乱排序后的"
        f"合格 token，依次取），每类最多 {selection['per_category']} 个；一个场景只用一次，同一 log 中选出的场景相隔至少 "
        f"{selection['min_gap_same_log_s']:.0f} s（相邻场景在时间上重叠）。先处理情景类别（合格数少的先选），失败类别最后，"
        "所以情景类别的选择与 A28 的成绩无关；**只有 `fail_*` 类别按 A28 的 CSV 子分数筛选**。",
        f"密集交通阈值 = navtest 上 30 m 内车辆+行人+骑车人数量的 95 分位数 = "
        f"{selection['thresholds']['dense_agents_30m_p95']:.0f}。",
        "",
        "| 类别 | 规则 | 合格场景数 | 选中 |",
        "|---|---|---:|---:|",
    ]
    for category in selection["categories"]:
        lines.append(f"| `{category['name']}` {category['title']} | {category['rule']} | {category['eligible']} | "
                     f"{len(category['selected'])} |")
    command = selection["command_vs_gt_turn"]
    columns = sorted({key for row in command.values() for key in row})
    lines += [
        "",
        "driving command（模型输入）与 GT 4 s 航向变化的对照（全部 navtest 场景），确认 one-hot 顺序是 "
        "[LEFT, STRAIGHT, RIGHT, UNKNOWN]：",
        "",
        "| command | " + " | ".join(columns) + " |",
        "|---|" + "---:|" * len(columns),
    ]
    for name, row in command.items():
        lines.append(f"| {name} | " + " | ".join(str(row.get(c, 0)) for c in columns) + " |")
    lines += [
        "",
        "## 说明与偏差",
        "",
        "- 人类 GT 画 4 s（8 个点，`scene.get_future_trajectory(8)`），与 A28 输出和 PDMS 评测的时长一致；官方示例在 10 帧"
        "未来的场景上会画 5 s，那样会让 GT 看起来比 A28 长。",
        "- 颜色沿用官方配置（GT 绿 `#59a14f`、agent 红 `#DE7061`），这对红绿在红绿色弱下难区分（官方配色本身的问题），"
        "所以图例放在 BEV 外并写明名称；额外叠加的 proposal 用细灰线，最佳 proposal 用紫色虚线（颜色 + 虚线两种线索）。"
        "GT 很短时（自车几乎不动）它被画在上层的 A28 圆点盖住，这是官方的绘制顺序（先 GT 后 agent），没有改。",
        "- 换道：只看“最近车道换成同一 lane group 的相邻车道”会把只拍到换道尾声的场景也算进来（0 s 时自车已压线，4 s "
        f"内只横移约 1 m，图上像直行），所以另要求 4 s 内朝目标车道横移 ≥ {LANE_CHANGE_MIN_M:.0f} m（超过车道间距的一半）。"
        "横移按两条车道中心线量；自车 0 s 时还在路口的 lane connector 上、车道从后面才开始时，用车道端点切线的直线延长"
        "（≤ 20 m）来量。“无换道”条件（直行、跟车、加塞）仍排除所有检测到的车道切换。",
        "- nuPlan 地图没有 pickup/drop-off（PUDO）图层，`parking_lot` 只用 car-park area。",
        "- NAVSIM 筛掉了静止场景（navtest 里 0–4 s 车速都 ≤ 0.3 m/s 的只有 3 个），所以“等待”类放宽为车速 ≤ 1 m/s 且 4 s "
        "路程 < 2 m（含缓慢蠕行）。",
        "- navtest 最高车速 15.2 m/s，95 分位 10.9 m/s；“高速直行”用 ≥ 11 m/s。",
        "- A28 在 navtest 上 comfort 全部为 1，`fail_comfort` 没有合格场景。",
        f"- 共 {len(records)} 个场景，{zooms} 个需要 (a) 的缩小视图。"
        + (f" 相机图读取失败、未生成 (c) 的场景：{', '.join(no_camera)}。" if no_camera else " 所有场景都生成了 (c)。"),
        f"- 输出总大小约 {total_size / 1e9:.2f} GB。",
        "",
    ]
    if front_summary:
        formats = {"jpeg_copy": "原始 JPEG 逐字节复制", "png_lossless_from_loader": "本地无原图、由加载器像素存成的无损 PNG",
                   "missing": "缺失"}
        passed = front_summary["checks_passed"]
        example = front_summary["examples"][0]
        lines += [
            "## 前视图与 BEV 当前帧的对应",
            "",
            f"- {front_summary['scenes']} 个场景：" + "，".join(f"{count} 个{formats.get(name, name)}"
                                                           for name, count in front_summary["formats"].items())
            + f"（其中 {front_summary['bytes_identical_to_sensor_blob']} 个与 sensor blob 的 sha256 相同）；尺寸 "
            + "，".join(f"{size}：{count}" for size, count in front_summary["sizes"].items()) + "；缺失："
            + ("、".join(front_summary["missing"]) or "无") + "。",
            "- 数据里没有相机自己的时间戳（OpenScene pickle 只有帧时间戳，即 LiDAR 时间；JPEG 没有 EXIF；本机没有 nuPlan "
            "DB），所以按帧的对应关系校验，对全部场景逐一检查：",
            f"  1. 带这个 token 的 log 帧就是 BEV 画的当前帧 `scene.frames[3]`（token、时间戳都相同）："
            f"{passed['scene_current_frame_is_token']}/{front_summary['scenes']}；",
            f"  2. 该帧 pickle 里 CAM_F0 的 `data_path` = `get_agent_input().cameras[-1].cam_f0.image_path` = "
            f"`scene.frames[3].cameras.cam_f0.image_path`：{passed['same_file_as_agent_input']}/{front_summary['scenes']}；",
            f"  3. 用 NAVSIM 自己的读图函数（`load_camera_image`）解码保存下来的文件，像素与 "
            f"`get_agent_input().cameras[-1].cam_f0.image` 逐位相同：{passed['pixels_equal_agent_input']}/"
            f"{front_summary['scenes']}；1920×1080：{passed['native_1920x1080']}/{front_summary['scenes']}；",
            f"  4. 前一帧、后一帧（Δt = {front_summary['neighbour_dt_s']['prev'][0]:+.2f}…"
            f"{front_summary['neighbour_dt_s']['prev'][1]:+.2f} s / {front_summary['neighbour_dt_s']['next'][0]:+.2f}…"
            f"{front_summary['neighbour_dt_s']['next'][1]:+.2f} s）的 CAM_F0 是另外的图像（相机 token 与文件哈希都不同），"
            f"所以错一帧会被发现：{passed['neighbour_frames_have_other_images']}/{front_summary['scenes']}。"
            + ("Δt 不是 0.5 s 的只有 " + "、".join(f"`{gap['token']}`（{'后' if gap['side'] == 'next' else '前'}一帧 "
                                                f"{gap['dt_s']:+.2f} s，log 在这里有间隔）"
                                                for gap in front_summary.get("neighbour_gaps", []))
               + "，当前帧本身不受影响。" if front_summary.get("neighbour_gaps") else ""),
            f"- 结果：{'全部通过' if front_summary['all_passed'] else '有场景未通过：' + '、'.join(front_summary['failed'])}。"
            f"逐场景记录（帧序号、帧时间戳与 UTC 时间、相机 token、前后帧相机 token 与 Δt、sha256）在 "
            f"`data/front_camera_check.csv`；例：token `{example['token']}`，帧时间 {example['frame_time_utc']}，"
            f"CAM_F0 `{example['camera_token']}`，前一帧 `{example['prev_camera_token']}`（{example['prev_dt_s']:+.2f} s），"
            f"后一帧 `{example['next_camera_token']}`（{example['next_dt_s']:+.2f} s）。",
            "",
        ]
    observations = args.output_dir / "data/observations.md"
    if observations.exists():
        lines += ["## 观察", "", observations.read_text(encoding="utf-8").strip(), ""]
    (args.output_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    {"mine": mine, "infer": infer, "score": score, "render": render, "front": front}[args.stage](args)


if __name__ == "__main__":
    main()
