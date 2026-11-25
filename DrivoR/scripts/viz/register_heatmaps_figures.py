"""Many-scene attention heat maps of A28 (navtest 94.04): where the 4 registers of the EMA teacher look on the logged
future frames (the training targets), and where the Action-DiT's register tokens look in the current frame.

  select   choose navtest scenes by driving situation from the statistics scenes of an evidence run
           (register_evidence_compute.py): ego motion and NAVSIM boxes only, never the model's outputs; seeded; only
           from the evidence run's held-out half B, i.e. scenes NOT used to choose the DiT heads shown here.
  figures  draw the heat maps that register_evidence_compute.py --heatmap-scenes computed for those scenes.

Layout of the output directory: <NN_name>/panels/<category>/<NN>_<token>/*.png are single images at the camera
resolution 1920x1080; <NN_name>/montage/<category>/<NN>_<token>*.png are stitched figures; 00_overview holds one
montage per category; README.md (Chinese) and index.html describe everything.
"""

import argparse
import html
import json
import os
import random
import textwrap
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import register_evidence_figures as ref
from register_evidence_figures import scene_split

# Driving situations, from annotations and the logged ego motion only. name: (figure label, README description)
CATEGORIES = {
    "following": ("following a lead vehicle",
                  "跟车：本车 4 s 内行驶 ≥ 10 m，当前帧前方 3–40 m 有车，且离本车 4 s 路径 < 1.5 m"),
    "stopped": ("stopped behind a vehicle",
                "停车等待：本车 4 s 内移动 < 2 m，当前帧正前方（纵向 0–25 m、横向 < 2 m）有车"),
    "vru": ("pedestrian / cyclist near the path",
            "行人或自行车：某一帧里可见的行人或自行车离本车 4 s 路径 < 3 m"),
    "crossing": ("agent crossing or cutting in",
                 "横穿或切入：车辆、行人或自行车至少可见 3 帧、始终在本车前方、横向移动 > 3 m，且离本车路径 < 2 m"),
    "turning": ("turning",
                "转弯：本车 4 s 内行驶 > 8 m，开头和结尾的行驶方向相差 > 30°"),
    "static_on_path": ("static obstacle near the path",
                       "静态障碍物：锥桶、护栏、施工标志或其他静态物体离本车 4 s 路径 < 2 m"),
    "open_road": ("open road",
                  "空旷道路：本车行驶 ≥ 10 m，任何一帧都没有物体离路径 < 4 m，当前帧前方 40 m 内（横向 < 3.5 m）没有车"),
    "random": ("random scene", "随机：从剩下的场景里随机抽取"),
    "examples": ("earlier example scene", "之前证据可视化里的 8 个示例场景（沿用，不是按情境挑的）"),
}
# Rarer situations are filled first, so a scene that fits several goes to the rarest.
PRIORITY = ["crossing", "vru", "static_on_path", "turning", "stopped", "following", "open_road", "random"]


def caller_path(path):
    caller = Path(os.environ.get("DRIVOR_CALLER_CWD", os.getcwd()))
    return path if path.is_absolute() else (caller / path).resolve()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    select = sub.add_parser("select", help="choose the scenes (CPU, seconds)")
    select.add_argument("--evidence-run", type=Path, required=True)
    select.add_argument("--output-dir", type=Path, required=True)
    select.add_argument("--per-category", type=int, default=8)
    select.add_argument("--seed", type=int, default=7)
    figures = sub.add_parser("figures", help="draw the heat maps (CPU)")
    figures.add_argument("--run", type=Path, required=True, help="output directory of the heat-map compute pass")
    figures.add_argument("--evidence-run", type=Path, required=True, help="for the DiT heads, block and prior")
    figures.add_argument("--workers", type=int, default=16)
    figures.add_argument("--only", nargs="*", help="folders to (re)draw, e.g. 02 07")
    figures.add_argument("--tokens", nargs="*", help="debug: only these scenes")
    args = parser.parse_args()
    for key in ("evidence_run", "output_dir", "run"):
        if getattr(args, key, None) is not None:
            setattr(args, key, caller_path(getattr(args, key)))
    return args


# ----------------------------------------------------------------------------- select

def situation(stats):
    """The driving situations a statistics scene fits, each with a short reason; from annotations and ego motion."""
    ego = np.asarray(stats["ego_xy"], np.float64)
    travel = float(np.linalg.norm(np.diff(ego, axis=0), axis=1).sum())

    def heading(a, b):
        v = ego[b] - ego[a]
        return np.arctan2(v[1], v[0]) if np.hypot(*v) > 1.0 else None

    h0, h1 = heading(0, 2), heading(6, 8)
    turn = float(abs(np.degrees((h1 - h0 + np.pi) % (2 * np.pi) - np.pi))) if None not in (h0, h1) else 0.0
    tracks = {}
    for frame in stats["frames"]:
        for o in frame["objects"]:
            t = tracks.setdefault(o["track"], dict(group=o["group"], name=o["name"].replace("_", " "),
                                                   path=o.get("path_distance", np.inf), xy={}))
            t["xy"][frame["frame"]] = o["xy_current"]
    current = stats["frames"][0]["objects"]
    found = {}
    lead = [o for o in current if o["group"] == "vehicle" and 0 < o["xy_current"][0] < 25 and abs(o["xy_current"][1]) < 2]
    if travel < 2 and lead:
        o = min(lead, key=lambda o: o["xy_current"][0])
        found["stopped"] = f"ego moves {travel:.1f} m in 4 s; vehicle {o['xy_current'][0]:.0f} m ahead"
    follow = [o for o in current if o["group"] == "vehicle" and o.get("path_distance", np.inf) < 1.5
              and 3 < o["xy_current"][0] < 40]
    if travel >= 10 and follow:
        o = min(follow, key=lambda o: o["xy_current"][0])
        found["following"] = f"lead vehicle {o['xy_current'][0]:.0f} m ahead; ego drives {travel:.0f} m in 4 s"
    vru = [t for t in tracks.values() if t["group"] == "vru" and t["path"] < 3]
    if vru:
        t = min(vru, key=lambda t: t["path"])
        found["vru"] = f"{t['name']} {t['path']:.1f} m from the ego's 4 s path"

    def lateral(t):
        return float(np.ptp([xy[1] for xy in t["xy"].values()]))

    crossing = [t for t in tracks.values() if t["group"] in ("vehicle", "vru") and len(t["xy"]) >= 3 and t["path"] < 2
                and lateral(t) > 3 and min(xy[0] for xy in t["xy"].values()) > 0]
    if crossing:
        t = max(crossing, key=lateral)
        found["crossing"] = f"{t['name']} moves {lateral(t):.1f} m sideways, {t['path']:.1f} m from the path"
    if travel > 8 and turn > 30:
        found["turning"] = f"heading changes {turn:.0f}° over {travel:.0f} m"
    static = [t for t in tracks.values() if t["group"] == "static" and t["path"] < 2]
    if static:
        t = min(static, key=lambda t: t["path"])
        found["static_on_path"] = f"{t['name']} {t['path']:.1f} m from the path"
    near = [t for t in tracks.values() if t["path"] < 4]
    ahead = [o for o in current if o["group"] == "vehicle" and 0 < o["xy_current"][0] < 40 and abs(o["xy_current"][1]) < 3.5]
    if travel >= 10 and not near and not ahead:
        found["open_road"] = f"nothing within 4 m of the path; ego drives {travel:.0f} m in 4 s"
    return found, dict(travel=travel, turn=turn)


def select(args):
    evidence = args.evidence_run
    meta = json.loads((evidence / "data/scenes.json").read_text())
    examples = list(meta["examples"])
    pool = {p.stem: json.loads(p.read_text()) for p in sorted((evidence / "data/stats").glob("*.json"))}
    half_b = sorted(t for t in pool if t not in examples and scene_split(t) == 1)
    found = {t: situation(pool[t]) for t in half_b}
    rng = random.Random(args.seed)
    taken, scenes, counts = set(), [], {}
    for category in PRIORITY:
        if category == "random":
            candidates = [t for t in half_b if t not in taken]
        else:
            candidates = [t for t in half_b if category in found[t][0] and t not in taken]
        counts[category] = dict(matching=sum(category in found[t][0] for t in half_b) if category != "random"
                                else len(half_b), available=len(candidates))
        for token in rng.sample(candidates, min(args.per_category, len(candidates))):
            taken.add(token)
            reasons, motion = found[token]
            reason = reasons.get(category, "random pick" + (f" (also: {', '.join(sorted(reasons))})" if reasons else ""))
            scenes.append(dict(token=token, category=category, reason=reason, also=sorted(set(reasons) - {category}),
                               **motion))
    for token in examples:
        reasons, motion = situation(pool[token]) if token in pool else ({}, {})
        scenes.append(dict(token=token, category="examples", reason="earlier example scene", also=sorted(reasons),
                           **motion))
    out = args.output_dir / "data"
    out.mkdir(parents=True, exist_ok=True)
    spec = dict(evidence_run=str(evidence), seed=args.seed, per_category=args.per_category,
                pool=dict(statistics_scenes=len(pool), half_b=len(half_b)), counts=counts,
                criteria={k: v[1] for k, v in CATEGORIES.items()}, priority=PRIORITY, scenes=scenes)
    (out / "scenes_selected.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
    for category in PRIORITY + ["examples"]:
        chosen = [s for s in scenes if s["category"] == category]
        print(f"{category:15s} {len(chosen):2d} chosen  {counts.get(category, {})}")
    print(f"wrote {out / 'scenes_selected.json'} ({len(scenes)} scenes)")


# ----------------------------------------------------------------------------- drawing

FOLDERS = {
    "00": "00_overview",
    "01": "01_scene_summary",
    "02": "02_vit_future_register_attention",
    "03": "03_vit_future_each_register",
    "04": "04_vit_register_attention_by_layer",
    "05": "05_vit_future_occlusion",
    "06": "06_vit_current_frame_registers",
    "07": "07_dit_register_attention_by_block",
    "08": "08_dit_focus_heads",
    "09": "09_dit_register_vs_target",
    "10": "10_dit_above_prior",
    "11": "11_dit_patch_removal",
    "12": "12_dit_joint_self_attention",
}
PATH_COLOR = (255, 64, 200, 255)   # logged ego path: magenta, a hue viridis does not contain
PRED_COLOR = (255, 255, 255, 255)  # A28's selected trajectory: white dashed centre line
SHADOW = (0, 0, 0, 120)
ON_PATH_M = 1.5                    # boxes this close to the ego's logged 4 s path are outlined orange-red
EGO_HALF_WIDTH_M = 1.0
GROUND_Z_DEFAULT = -0.32           # median bottom of vehicle boxes < 30 m in a navtest log (rear-axle coordinates)
NEAR_M = 1.0
SINK_ROWS = 2                      # DiT: the top 2 patch rows take ~14% of the register attention in every scene
RATIO_LIMIT = 2.0                  # log2 ratio colour range: 1/4x .. 4x
BAR_VIRIDIS = (ref.HEAT, "0", "p99.5", "heat maps: each map from 0 to its own 99.5th percentile")
BAR_RATIO = (ref.DIVERGING, "¼×", "4×", "ratio maps: attention ÷ the same map averaged over the other scenes")
LEGEND_VIT = ("magenta: the ego's logged path from this frame on (≈ 2 m wide); orange-red: boxes within 1.5 m of "
              "the ego's logged 4 s path; white: other boxes")
LEGEND_DIT = ("magenta: the ego's logged path; white dashed: A28's selected trajectory; orange-red: boxes within "
              "1.5 m of the logged 4 s path; white: other boxes; top 2 patch rows (an attention sink, ~14% of the "
              "register attention in every scene) greyed out and left out of the colour scale")
_FONT = {}


def font(size):
    if size not in _FONT:
        from matplotlib import font_manager
        from PIL import ImageFont
        _FONT[size] = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)
    return _FONT[size]


def ground_ribbon(xy, yaw, z, steps=12):
    """Dense centre line and +-1 m edges on the ground through poses (x, y, yaw), Hermite curves with heading tangents.
    pos = fractional pose index of every dense point (pose i = i * 0.5 s)."""
    points, heights, pos = [], [], []
    for i in range(len(xy) - 1):
        length = float(np.linalg.norm(xy[i + 1] - xy[i]))
        if length < .05:
            continue
        s = np.linspace(0, 1, steps, endpoint=False)[:, None]
        t0 = length * np.array([np.cos(yaw[i]), np.sin(yaw[i])])
        t1 = length * np.array([np.cos(yaw[i + 1]), np.sin(yaw[i + 1])])
        points.append((2 * s ** 3 - 3 * s ** 2 + 1) * xy[i] + (s ** 3 - 2 * s ** 2 + s) * t0
                      + (-2 * s ** 3 + 3 * s ** 2) * xy[i + 1] + (s ** 3 - s ** 2) * t1)
        heights.append(z[i] + (z[i + 1] - z[i]) * s[:, 0])
        pos.append(i + s[:, 0])
    if not points:
        return None
    points.append(xy[-1:])
    heights.append(z[-1:])
    pos.append([len(xy) - 1])
    centre, height = np.vstack(points), np.concatenate(heights)
    direction = np.gradient(centre, axis=0)
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9)
    normal = np.stack([-direction[:, 1], direction[:, 0]], 1)
    lift = lambda p: np.c_[p, height]
    return dict(centre=lift(centre), left=lift(centre + EGO_HALF_WIDTH_M * normal),
                right=lift(centre - EGO_HALF_WIDTH_M * normal), pos=np.concatenate(pos), knots=np.c_[xy, z])


def runs(mask):
    index = np.flatnonzero(mask)
    return np.split(index, np.flatnonzero(np.diff(index) > 1) + 1) if len(index) else []


def dashed_line(draw, points, fill, width, dash=28, gap=18):
    length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    start = 0.0
    while start < length[-1]:
        end = min(start + dash, length[-1])
        inner = points[(length > start) & (length < end)]
        a = [np.interp(start, length, points[:, k]) for k in (0, 1)]
        b = [np.interp(end, length, points[:, k]) for k in (0, 1)]
        draw.line([tuple(a)] + [tuple(p) for p in inner] + [tuple(b)], fill=fill, width=width, joint="curve")
        start = end + gap


def blend(image, level, grid, cmap=ref.HEAT, signed=False):
    """As register_evidence_figures.overlay, from a given level map in [0, 1] (signed: [-1, 1], diverging)."""
    h, w = image.shape[:2]
    r, c = ref.cell_index(h, w, *grid)
    level = np.asarray(level, np.float64).reshape(grid)[r][:, c]
    strength = np.abs(level) if signed else level
    alpha = (ref.WASH[0] + (ref.WASH[1] - ref.WASH[0]) * strength ** 2)[..., None]
    colour = cmap((level + 1) / 2 if signed else level)[..., :3]
    out = image.astype(np.float32) / 255 * (1 - alpha) + colour.astype(np.float32) * alpha
    return (np.clip(out, 0, 1) * 255 + .5).astype(np.uint8)


def grey_sink(image, grid):
    from PIL import Image, ImageDraw
    h, w = image.shape[:2]
    band = ref.cell_index(h, w, *grid)[0] < SINK_ROWS
    out = image.copy()
    out[band] = (out[band].astype(np.float32) * .3 + 140 * .7).astype(np.uint8)
    canvas = Image.fromarray(out)
    ImageDraw.Draw(canvas).text((w - 14, band.sum() / 2), "top 2 patch rows: attention sink, not coloured",
                                fill=(255, 255, 255), font=font(22), anchor="rm")
    return np.asarray(canvas)


def overlay_dit(image, values, grid):
    values = np.asarray(values, np.float64).reshape(grid)
    scale = max(float(np.percentile(values[SINK_ROWS:], ref.CLIP)), 1e-12)
    return grey_sink(blend(image, np.clip(values / scale, 0, 1), grid), grid)


def overlay_ratio(image, log2_ratio, grid):
    level = np.clip(np.asarray(log2_ratio, np.float64).reshape(grid) / RATIO_LIMIT, -1, 1)
    return grey_sink(blend(image, level, grid, ref.DIVERGING, signed=True), grid)


def montage(rows, path, title, subtitle="", row_titles=None, tile_px=480, bars=(BAR_VIRIDIS,), dpi=200,
            left_in=None):
    """One stitched figure: rows of (image, caption) or None; wrapped title/subtitle; colour bars at the bottom."""
    import matplotlib.pyplot as plt
    tiles = [t for row in rows for t in row if t is not None]
    if not tiles:
        return
    n_rows, n_cols = len(rows), max(len(row) for row in rows)
    tile_w = tile_px / dpi
    tile_h = tile_w * tiles[0][0].shape[0] / tiles[0][0].shape[1]
    gap_x, caption_h = .06, .24
    left = left_in if left_in is not None else (1.5 if row_titles else .15)
    fig_w = left + n_cols * tile_w + (n_cols - 1) * gap_x + .15
    title_lines = textwrap.wrap(title, max(30, int((fig_w - .3) * 8.8)))
    sub_lines = [line for para in subtitle.split("\n") for line in textwrap.wrap(para, max(40, int((fig_w - .3) * 14)))]
    top = .2 + .27 * len(title_lines) + .18 * len(sub_lines) + .16
    bottom = .62 if bars else .15
    fig_h = top + n_rows * (tile_h + caption_h) + bottom
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi)
    y = fig_h - .2
    for line in title_lines:
        fig.text(.15 / fig_w, (y - .12) / fig_h, line, fontsize=13, fontweight="bold", color=ref.INK, va="center")
        y -= .27
    for line in sub_lines:
        fig.text(.15 / fig_w, (y - .08) / fig_h, line, fontsize=8.5, color=ref.INK2, va="center")
        y -= .18
    for i, row in enumerate(rows):
        y0 = fig_h - top - (i + 1) * (tile_h + caption_h)
        if row_titles and row_titles[i]:
            fig.text(.15 / fig_w, (y0 + tile_h / 2) / fig_h, row_titles[i], fontsize=8.5, color=ref.INK, va="center",
                     ha="left", linespacing=1.35)
        for j, tile in enumerate(row):
            if tile is None:
                continue
            image, caption = tile
            ax = fig.add_axes([(left + j * (tile_w + gap_x)) / fig_w, y0 / fig_h, tile_w / fig_w, tile_h / fig_h])
            ax.imshow(ref.thumbnail(image, int(tile_px * 1.5)), interpolation="lanczos")
            ax.set_axis_off()
            if caption:
                ax.text(0, 1.03, caption, transform=ax.transAxes, fontsize=7.5, color=ref.INK2, va="bottom", ha="left")
    x = left
    for cmap, lo, hi, note in bars:
        width = 1.6
        cax = fig.add_axes([x / fig_w, .24 / fig_h, width / fig_w, .1 / fig_h])
        cax.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap=cmap)
        cax.set_yticks([])
        cax.set_xticks([0, 255])
        cax.set_xticklabels([lo, hi], fontsize=7, color=ref.MUTED)
        cax.tick_params(length=0)
        cax.grid(False)
        for spine in cax.spines.values():
            spine.set_visible(False)
        fig.text((x + width + .12) / fig_w, .29 / fig_h, note, fontsize=7.5, color=ref.MUTED, va="center")
        x += width + .12 + .062 * len(note) + .35
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


# ----------------------------------------------------------------------------- one scene

def reduce_maps(head_groups, heads, block):
    """Per-head group maps [L, H, 9, N] (group 0: mean of the 8 action tokens; f: mean of the 4 register tokens of
    future frame f) -> the maps the figures show. Linear, so it also reduces a sum over scenes."""
    focus = np.stack([np.asarray(head_groups[b, h], np.float64) for b, h in heads])  # [n_heads, 9, N]
    whole = np.asarray(head_groups[block], np.float64)  # [H, 9, N]
    return dict(focus_registers=focus[:, 1:].mean((0, 1)), focus_actions=focus[:, 0].mean(0),
                block_registers=whole[:, 1:].mean((0, 1)), block_actions=whole[:, 0].mean(0),
                focus_frames=focus[:, 1:].mean(0), block_frames=whole[:, 1:].mean(0))


class Scene:
    def __init__(self, run, entry):
        from PIL import Image, ImageDraw  # noqa: F401  (workers import lazily)
        self.token, self.category, self.index = entry["token"], entry["category"], entry["index"]
        self.reason, self.pdms = entry["reason"], entry.get("pdms")
        self.name = f"{self.index:02d}_{self.token}"
        self.stats = json.loads((run / "data/heatmaps" / f"{self.token}.json").read_text())
        self.data = np.load(run / "data/heatmaps" / f"{self.token}.npz")
        d = self.data
        self.images = d["images"]
        self.tgrid, self.sgrid = tuple(self.stats["grids"]["teacher"]), tuple(self.stats["grids"]["student"])
        self.R, self.t, self.K = d["camera_R"], d["camera_t"], d["camera_K"]
        self.rel = d["ego_relative"]
        candidates = d["ground_z_candidates"]
        self.ground = float(np.median(candidates)) if len(candidates) >= 3 else GROUND_Z_DEFAULT
        self.polys = {f: ref.polygons_of(d, f) for f in range(9)}
        self.on_path = {f: {o["key"] for o in self.stats["frames"][f]["objects"]
                            if o.get("path_distance", np.inf) < ON_PATH_M} for f in range(9)}
        self.selected = int(d["selected"])
        poses = self.rel[:, :3, 3]
        yaw = np.arctan2(self.rel[:, 1, 0], self.rel[:, 0, 0])
        self.logged = ground_ribbon(poses[:, :2], yaw, poses[:, 2] + self.ground)
        proposal = d["proposals"][self.selected].astype(np.float64)  # [8, 3] x, y, heading at +0.5 .. +4.0 s
        self.predicted = ground_ribbon(np.vstack([[0, 0], proposal[:, :2]]), np.r_[0, proposal[:, 2]],
                                       poses[:9, 2] + self.ground)

    def pixels(self, points, frame):
        """Frame-0 ego coordinates [n, 3] -> pixels in the front camera of `frame`, and the in-front mask."""
        inverse = np.linalg.inv(self.rel[frame])
        cam = (points @ inverse[:3, :3].T + inverse[:3, 3] - self.t) @ self.R
        ok = cam[:, 2] > NEAR_M
        return (cam @ self.K.T)[:, :2] / np.where(ok, cam[:, 2], 1.0)[:, None], ok

    def ribbon(self, draw, ribbon, frame, start, colour, dashed=False):
        keep = ribbon["pos"] >= start - 1e-9
        h, w = self.images.shape[1:3]
        for key in (("centre",) if dashed else ("left", "right")):
            uv, ok = self.pixels(ribbon[key], frame)
            for index in runs(ok & keep):
                if len(index) < 2:
                    continue
                points = uv[index]
                if dashed:
                    dashed_line(draw, points, SHADOW, 8)
                    dashed_line(draw, points, colour, 4)
                else:
                    draw.line([tuple(p) for p in points], fill=SHADOW, width=8, joint="curve")
                    draw.line([tuple(p) for p in points], fill=colour, width=4, joint="curve")
        uv, ok = self.pixels(ribbon["knots"], frame)
        for i, (p, inside) in enumerate(zip(uv, ok)):
            if inside and i >= start and 0 <= p[0] < w and 0 <= p[1] < h:
                draw.ellipse([p[0] - 7, p[1] - 7, p[0] + 7, p[1] + 7], fill=colour, outline=(0, 0, 0, 200), width=2)

    def decorate(self, image, frame, predicted=False):
        from PIL import Image, ImageDraw
        canvas = Image.fromarray(image)
        draw = ImageDraw.Draw(canvas, "RGBA")
        if self.logged is not None:
            self.ribbon(draw, self.logged, frame, frame, PATH_COLOR)
        if predicted and self.predicted is not None:
            self.ribbon(draw, self.predicted, frame, 0, PRED_COLOR, dashed=True)
        return ref.draw_polygons(np.asarray(canvas), self.polys[frame], self.on_path[frame])


def render_scene(job):
    run, out, entry, info, only = job
    sc = Scene(run, entry)
    want = lambda key: not only or key in only
    cat, name = sc.category, sc.name
    header = f"A28 · {CATEGORIES[cat][0]} · scene {sc.token}"
    note = sc.reason + (f" · A28's navtest PDMS on this scene: {sc.pdms:.1f}" if sc.pdms is not None else "")
    images, tl = sc.images, sc.data["teacher_last"]  # teacher_last [9, CLS + 4 registers, 576], last layer
    paths = {}

    def panel(key, stem, image):
        path = out / FOLDERS[key] / "panels" / cat / name / f"{stem}.png"
        if want(key):
            ref.save_png(image, path)
        return path

    def mont(key, rows, title, subtitle, suffix="", **kw):
        if want(key):
            montage(rows, out / FOLDERS[key] / "montage" / cat / f"{name}{suffix}.png", title, subtitle, **kw)

    teacher = lambda f, values: sc.decorate(ref.overlay(images[f], values, sc.tgrid), f)
    student = lambda values: sc.decorate(ref.overlay(images[0], values, sc.sgrid), 0)
    dit = lambda values: sc.decorate(overlay_dit(images[0], values, sc.sgrid), 0, predicted=True)
    causal = lambda values: sc.decorate(ref.overlay(images[0], values, sc.sgrid), 0, predicted=True)
    now_logged = sc.decorate(images[0], 0)
    now_paths = sc.decorate(images[0], 0, predicted=True)
    targets = {f: teacher(f, tl[f, 1:].mean(0)) for f in range(9)}

    # ---- 02 target registers (EMA teacher), mean of the 4, on now + the 8 logged future frames
    paths["now_logged"] = panel("02", "f0_t+0.0s_photo_boxes_path", now_logged)
    tiles = []
    for f in range(9):
        paths[f"target_{f}"] = panel("02", f"{ref.frame_stem(f)}_registers_mean", targets[f])
        tiles.append((targets[f], "now: input frame, not a target" if f == 0 else f"{ref.FRAME_TIMES[f - 1]} · target"))
    mont("02", [tiles[0:3], tiles[3:6], tiles[6:9]],
         f"{header} · where the 4 target registers of each future frame look",
         f"{note}\nEMA-teacher DINOv3 (last layer, heads averaged): attention of its 4 registers (mean) over the 24×24 "
         f"patches of each logged front frame; the registers of +0.5 … +4.0 s are A28's training targets. {LEGEND_VIT}",
         tile_px=600)

    # ---- 03 each of the 4 target registers on the 8 future frames
    rows = [[] for _ in range(4)]
    for f in range(1, 9):
        for r in range(4):
            image = teacher(f, tl[f, r + 1])
            panel("03", f"{ref.frame_stem(f)}_register{r + 1}", image)
            rows[r].append((image, ref.FRAME_TIMES[f - 1] if r == 0 else None))
    mont("03", rows, f"{header} · each of the 4 target registers on the 8 future frames",
         f"{note}\nEMA teacher, last layer, heads averaged; one row per register. {LEGEND_VIT}",
         row_titles=[f"register {r + 1}" for r in range(4)], tile_px=420)

    # ---- 04 inside the teacher ViT: register attention layer by layer (one future frame)
    layers = sc.data["teacher_layer_maps"].astype(np.float32)  # [L, 9, CLS + 4, 576] attention mass on the patches
    f = 4
    tiles = []
    for layer in range(layers.shape[0]):
        values = layers[layer, f, 1:]
        image = teacher(f, values.mean(0))
        panel("04", f"{ref.frame_stem(f)}_layer{layer + 1:02d}", image)
        tiles.append((image, f"layer {layer + 1} · {100 * values.sum(-1).mean():.0f}% on patches"))
    mont("04", [tiles[i:i + 6] for i in range(0, len(tiles), 6)],
         f"{header} · inside the teacher ViT: register attention layer by layer ({ref.FRAME_TIMES[f - 1]} frame)",
         f"{note}\nMean of the 4 registers over the 576 patches, heads averaged, in each of the 24 DINOv3-L layers "
         f"(caption: share of the registers' attention that goes to patches rather than to CLS/registers). {LEGEND_VIT}",
         tile_px=440)

    # ---- 05 occlusion of a future frame: where the 4 target registers change
    meta = info["meta"]
    window, stride = meta["teacher_window"]
    rows = [[], []]
    for f in meta["window_frames"]:
        key = f"teacher_window_{f}"
        if key not in sc.data.files:
            continue
        cells = ref.window_cells(sc.data[key].mean(-1), *sc.tgrid, window // ref.TEACHER_PATCH_PX,
                                 stride // ref.TEACHER_PATCH_PX)
        image = teacher(f, cells)
        panel("05", f"{ref.frame_stem(f)}_occlusion_sensitivity", image)
        rows[0].append((targets[f], f"{ref.FRAME_TIMES[f - 1]} · register attention"))
        rows[1].append((image, f"{ref.FRAME_TIMES[f - 1]} · occlusion sensitivity"))
    if rows[0]:
        mont("05", rows, f"{header} · occluding part of a future frame: how much do its 4 target registers change?",
             f"{note}\nRow 1: register attention (as in 02). Row 2: a {window}×{window} px grey square slides over the "
             f"384×384 teacher input (stride {stride}); colour = mean change (1 − cos) of the 4 register tokens over "
             f"the squares covering each cell. {LEGEND_VIT}",
             row_titles=["attention", "occlusion\nsensitivity"], tile_px=560)

    # ---- 06 the current frame through A28's own encoder (these registers are NOT given to the DiT)
    sl = sc.data["student_last"]  # [CLS + 4, 3024]
    first = [(now_logged, "now · boxes + logged ego path"), (student(sl[1:].mean(0)), "4 registers (mean)"),
             (student(sl[0]), "CLS")]
    second = [(student(sl[r]), f"register {r}") for r in range(1, 5)]
    panel("06", "now_photo_boxes_path", now_logged)
    panel("06", "registers_mean", first[1][0])
    panel("06", "cls", first[2][0])
    for r in range(4):
        panel("06", f"register{r + 1}", second[r][0])
    mont("06", [first + [None], second],
         f"{header} · current frame, A28's own encoder: register attention over its 3024 patch tokens",
         f"{note}\nDINOv3-L + LoRA, last layer, heads averaged, 42×72 patches. A28 discards these registers and gives "
         f"the DiT all 3024 patch tokens. {LEGEND_VIT}", tile_px=520)

    # ---- 07 Action-DiT, head-averaged, block by block (selected proposal, last Euler step)
    cross = sc.data["cross"].astype(np.float32)  # [30, 8 actions + 32 registers, 3024]
    paths["now_paths"] = panel("07", "now_photo_paths", now_paths)
    reg_tiles, act_tiles = [], []
    for b in range(cross.shape[0]):
        reg, act = dit(cross[b, 8:].mean(0)), dit(cross[b, :8].mean(0))
        if b in info["key_blocks"]:
            p = panel("07", f"registers_block{b + 1:02d}", reg)
            panel("07", f"actions_block{b + 1:02d}", act)
            if b == info["block"]:
                paths["dit_block"] = p
        reg_tiles.append((reg, f"block {b + 1}"))
        act_tiles.append((act, f"block {b + 1}"))
    panel("07", "registers_30block_mean", dit(cross[:, 8:].mean((0, 1))))
    panel("07", "actions_30block_mean", dit(cross[:, :8].mean((0, 1))))
    sub = (f"{note}\nSelected proposal, last of the 10 Euler steps, 24 heads averaged, over the 42×72 current-frame "
           f"patch tokens. {LEGEND_DIT}")
    grid6 = lambda tiles: [tiles[i:i + 6] for i in range(0, len(tiles), 6)]
    mont("07", grid6(reg_tiles), f"{header} · Action-DiT: the 32 future register tokens' attention to the current "
                                 f"frame, block by block", sub, suffix="_registers", tile_px=440)
    mont("07", grid6(act_tiles), f"{header} · Action-DiT: the 8 action tokens' attention to the current frame, "
                                 f"block by block (for comparison)", sub, suffix="_actions", tile_px=440)
    del reg_tiles, act_tiles

    # ---- 08 the focus heads (chosen on the other half of the evidence scenes)
    head_groups = sc.data["head_group_maps"]  # [30, 24, 9, 3024] fp16
    own = reduce_maps(head_groups, info["heads"], info["block"])
    rows = [[], []]
    for i, (b, h) in enumerate(info["heads"]):
        maps = head_groups[b, h].astype(np.float32)
        reg, act = dit(maps[1:].mean(0)), dit(maps[0])
        panel("08", f"head{i + 1}_block{b + 1:02d}_head{h:02d}_registers", reg)
        panel("08", f"head{i + 1}_block{b + 1:02d}_head{h:02d}_actions", act)
        rows[0].append((reg, f"block {b + 1}, head {h}"))
        rows[1].append((act, None))
    focus_reg, focus_act = dit(own["focus_registers"]), dit(own["focus_actions"])
    paths["dit_focus"] = panel("08", "registers_mean_of_focus_heads", focus_reg)
    panel("08", "actions_mean_of_focus_heads", focus_act)
    rows[0].append((focus_reg, f"mean of these {len(info['heads'])} heads"))
    rows[1].append((focus_act, None))
    mont("08", rows, f"{header} · the {len(info['heads'])} DiT heads whose register tokens look most at the "
                     f"targets' object", f"{note}\nHeads ranked on half A of the {info['n_evidence']} evidence scenes; "
                                     f"the scenes here are from half B or earlier examples (not used for the ranking). "
                                     f"{LEGEND_DIT}",
         row_titles=["32 register\ntokens", "8 action\ntokens"], tile_px=420)

    # ---- 09 per future frame: what its target registers look at vs where the DiT's registers of that frame look now
    rows = [[], [], []]
    for f in range(1, 9):
        a, b = dit(own["focus_frames"][f - 1]), dit(own["block_frames"][f - 1])
        panel("09", f"{ref.frame_stem(f)}_dit_focus_heads", a)
        panel("09", f"{ref.frame_stem(f)}_dit_block{info['block'] + 1:02d}", b)
        rows[0].append((targets[f], f"{ref.FRAME_TIMES[f - 1]} · target"))
        rows[1].append((a, None))
        rows[2].append((b, None))
    mont("09", rows, f"{header} · each future frame: its target registers (top) and the DiT's registers of that "
                     f"frame looking at the current frame", f"{note}\nRow 1: EMA-teacher register attention on the logged "
                                                           f"future frame (mean of 4). Rows 2–3: A28's 4 register tokens "
                                                           f"of the same future frame, attention over the current frame. "
                                                           f"{LEGEND_DIT}",
         row_titles=["target\n(future frame)", "DiT registers\n(focus heads)", f"DiT registers\n(block {info['block'] + 1})"],
         tile_px=400)

    # ---- 10 scene-specific attention: the map divided by the same map averaged over the other evidence scenes
    n_tokens = cross.shape[-1]
    eps = 1.0 / n_tokens  # uniform level: patches with little attention in both maps stay near 1x (no noise colour)
    prior, count = info["prior"], info["prior_count"]
    loo = {k: (prior[k] - own[k]) / (count - 1) if sc.token in info["prior_tokens"] else prior[k] / count
           for k in ("focus_registers", "block_registers", "focus_actions")}
    ratio_tiles = []
    for k, caption in (("focus_registers", "registers · focus heads"), ("block_registers", f"registers · block {info['block'] + 1}"),
                       ("focus_actions", "actions · focus heads")):
        image = sc.decorate(overlay_ratio(images[0], np.log2((own[k] + eps) / (loo[k] + eps)), sc.sgrid), 0,
                            predicted=True)
        p = panel("10", f"{k}_vs_other_scenes", image)
        if k == "focus_registers":
            paths["dit_ratio"] = p
        ratio_tiles.append((image, caption + " ÷ other scenes"))
    raw = [(focus_reg, "registers · focus heads"), (dit(own["block_registers"]), f"registers · block {info['block'] + 1}"),
           (focus_act, "actions · focus heads")]
    mont("10", [raw, ratio_tiles], f"{header} · what is specific to this scene: DiT attention ÷ its average over other "
                                   f"scenes", f"{note}\nRow 1: attention (viridis). Row 2: log2 of the same map divided "
                                              f"by its mean over the other {count - 1} evidence scenes (same heads, "
                                              f"same image positions; both + 1/3024, the uniform level, so only "
                                              f"patches with real attention get strong colours): red = more than this head/block usually gives "
                                              f"to that position, blue = less. {LEGEND_DIT}",
         row_titles=["attention", "÷ other\nscenes"], tile_px=560, bars=(BAR_VIRIDIS, BAR_RATIO))

    # ---- 11 causal: remove 4x4-patch windows of the current frame from the DiT's cross-attention
    if "dit_window_registers" in sc.data.files:
        window, stride = meta["dit_window"]
        reg_window = sc.data["dit_window_registers"].astype(np.float64)  # [nr, nc, 8 frames, 4 slots]
        cells = lambda values: ref.window_cells(values, *sc.sgrid, window, stride)
        reg_all = causal(cells(reg_window.mean((-1, -2))))
        traj = causal(cells(sc.data["dit_window_trajectory"].astype(np.float64)))
        paths["removal_registers"] = panel("11", "registers_all_frames", reg_all)
        paths["removal_trajectory"] = panel("11", "selected_trajectory", traj)
        tiles = [(reg_all, "all 32 predicted registers"), (traj, "selected trajectory (m)")]
        for f in range(8):
            image = causal(cells(reg_window[:, :, f].mean(-1)))
            panel("11", f"registers_{ref.frame_stem(f + 1)}", image)
            tiles.append((image, f"registers of {ref.FRAME_TIMES[f]}"))
        mont("11", [tiles[:5], tiles[5:]], f"{header} · which current-frame patches A28's predictions depend on "
                                           f"(remove them and see what changes)",
             f"{note}\nEach {window}×{window}-patch window of the current frame is removed from the DiT's "
             f"cross-attention in turn (stride {stride}, same noise); colour = change of the predicted registers "
             f"(1 − cos) or of the selected trajectory (mean distance, m), averaged over the windows covering each "
             f"patch. Causal, so the top rows are not greyed out. Magenta: logged path; white dashed: selected trajectory.",
             tile_px=500)

    # ---- 12 the DiT's joint self-attention over its 8 action + 32 register tokens
    selfattn_path = run / "data/heatmaps" / f"{sc.token}_selfattn.npz"
    if want("12") and selfattn_path.exists():
        sa = np.load(selfattn_path)
        weights, mask = sa["head_mean"][-1].astype(np.float64), sa["mask"].astype(bool)  # [blocks, T, T], last step
        for b in sorted(set(info["key_blocks"]) | set(SELFATTN_BLOCKS)):
            fig, ax = plt_subplots(figsize=(6.6, 6.2))
            attention_matrix(ax, weights[b], mask, f"block {b + 1} · 24 heads averaged · last Euler step")
            ref.save_chart(fig, out / FOLDERS["12"] / "panels" / cat / name / f"block{b + 1:02d}")
        fig, ax = plt_subplots(figsize=(6.6, 6.2))
        attention_matrix(ax, weights.mean(0), mask, "mean of the 30 blocks · last Euler step")
        ref.save_chart(fig, out / FOLDERS["12"] / "panels" / cat / name / "mean_of_30_blocks")
        matrix_montage(weights, mask, out / FOLDERS["12"] / "montage" / cat / f"{name}.png",
                       f"{header} · inside the Action-DiT: joint self-attention of the 8 action and 32 register tokens",
                       f"{note}\nRows = queries, columns = keys; selected proposal, last of the 10 Euler steps, 24 heads "
                       f"averaged; each matrix coloured from 0 to its own 99.5th percentile. Grey = masked by A28's "
                       f"attention_mode 'register_reads_action': action tokens can never read register tokens, so the "
                       f"register branch does not reach the trajectory at inference.")

    # ---- 01 one-page summary of the scene
    if want("01"):
        row1 = [(now_logged, "now · boxes + logged ego path")] + \
               [(targets[f], f"{ref.FRAME_TIMES[f - 1]} · target registers") for f in (2, 4, 8)]
        row2 = [(focus_reg, "DiT registers · focus heads"), (dit(own["block_registers"]), f"DiT registers · block {info['block'] + 1}"),
                (ratio_tiles[0][0], "focus heads ÷ other scenes")]
        if "removal_registers" in paths:
            row2.append((reg_all, "removing patches → registers change"))
        montage([row1, row2], out / FOLDERS["01"] / "montage" / cat / f"{name}.png", header,
                f"{note}\nTop: where the 4 target registers look on the logged future frames (EMA teacher, mean of 4). "
                f"Bottom: A28's Action-DiT on the current frame — its register tokens' attention (6 focus heads; block "
                f"{info['block'] + 1}, heads averaged), that attention relative to other scenes, and how much the "
                f"predicted registers change when 4×4-patch windows are removed. {LEGEND_DIT}",
                row_titles=["targets\n(future frames)", "Action-DiT\n(current frame)"], tile_px=560,
                bars=(BAR_VIRIDIS, BAR_RATIO))
    return dict(token=sc.token, category=cat, name=name, paths={k: str(v) for k, v in paths.items()})


# ----------------------------------------------------------------------------- overview, README, index

SELFATTN_BLOCKS = (5, 7, 11, 18, 25, 26, 28, 29)  # 0-based: blocks 6, 8, 12, 19, 26, 27, 29, 30


def plt_subplots(**kw):
    import matplotlib.pyplot as plt
    return plt.subplots(**kw)


def token_ticks(actions=8, frames=8, slots=4):
    positions = [(actions - 1) / 2] + [actions + f * slots + (slots - 1) / 2 for f in range(frames)]
    labels = ["actions"] + [ref.FRAME_TIMES[f].replace(" ", "") + " regs" for f in range(frames)]
    return positions, labels


def attention_matrix(ax, weights, mask, title, actions=8, frames=8, slots=4, small=False):
    """One [T, T] self-attention matrix: viridis 0 -> p99.5 of the allowed entries, masked entries grey."""
    import matplotlib.colors as mcolors
    cmap = ref.HEAT.copy()
    cmap.set_bad("#cfcec7")
    vmax = max(float(np.percentile(weights[mask], ref.CLIP)), 1e-9)
    image = ax.imshow(np.ma.masked_where(~mask, weights), cmap=cmap, norm=mcolors.Normalize(0, vmax),
                      interpolation="nearest")
    for f in range(frames + 1):
        line = actions + f * slots - .5
        width = 1.6 if f == 0 else .5
        ax.axhline(line, color="white", lw=width)
        ax.axvline(line, color="white", lw=width)
    positions, labels = token_ticks(actions, frames, slots)
    size = 5 if small else 7
    ax.set_xticks(positions)
    ax.set_xticklabels(labels if not small else [""] * len(labels), rotation=90, fontsize=size)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels if not small else [""] * len(labels), fontsize=size)
    ax.tick_params(length=0)
    ax.grid(False)
    if not small:
        ax.set_xlabel("key token (what is read)")
        ax.set_ylabel("query token (who reads)")
        ax.text(actions + frames * slots / 2 - .5, (actions - 1) / 2, "masked: action tokens\ncannot read registers",
                ha="center", va="center", fontsize=8, color=ref.INK2)
        bar = ax.figure.colorbar(image, ax=ax, fraction=.04, pad=.02)
        bar.ax.tick_params(labelsize=7, colors=ref.MUTED)
        bar.set_label("attention weight", fontsize=7.5, color=ref.INK2)
        bar.outline.set_visible(False)
    ax.set_title(title, fontsize=9 if not small else 7.5, pad=6)


def matrix_montage(weights, mask, path, title, subtitle):
    import matplotlib.pyplot as plt
    blocks = weights.shape[0]
    cols, rows = 6, (blocks + 5) // 6
    fig = plt.figure(figsize=(cols * 2.3 + .3, rows * 2.45 + 1.6), dpi=200)
    top = 1.35
    fig.text(.02, 1 - .25 / fig.get_figheight(), "\n".join(textwrap.wrap(title, 120)), fontsize=12, fontweight="bold",
             color=ref.INK, va="top")
    fig.text(.02, 1 - .62 / fig.get_figheight(),
             "\n".join(line for para in subtitle.split("\n") for line in textwrap.wrap(para, 185)), fontsize=7.5,
             color=ref.INK2, va="top")
    for b in range(blocks):
        r, c = divmod(b, cols)
        ax = fig.add_axes([(.15 + c * 2.3) / fig.get_figwidth(),
                           1 - (top + (r + 1) * 2.45 - .1) / fig.get_figheight(),
                           2.0 / fig.get_figwidth(), 2.0 / fig.get_figheight()])
        attention_matrix(ax, weights[b], mask, f"block {b + 1}", small=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def selfattn_statistics(run, out, scenes):
    """Over all scenes: per block, where the register tokens' self-attention goes (action tokens / registers of the
    same future frame / registers of other frames), and whether the registers of frame f prefer action token f."""
    import matplotlib.pyplot as plt
    rows = []
    for s in scenes:
        path = run / "data/heatmaps" / f"{s['token']}_selfattn.npz"
        if path.exists():
            rows.append(np.load(path)["head_mean"][-1].astype(np.float64))  # [blocks, T, T]
    if not rows:
        return {}
    w = np.stack(rows)  # [scenes, blocks, T, T]
    actions, frames, slots = 8, 8, 4
    reg = w[:, :, actions:, :]  # register queries
    to_actions = reg[..., :actions].sum(-1).mean(-1)  # [scenes, blocks]
    grid = reg[..., actions:].reshape(*reg.shape[:2], frames, slots, frames, slots).sum(-1)  # [S, B, qf, qs, kf]
    itself = np.diagonal(reg[..., actions:], axis1=-2, axis2=-1).mean(-1)  # weight of each register on itself
    same = np.mean([grid[:, :, f, :, f] for f in range(frames)], axis=(0, 3)) - itself
    other = grid.sum(-1).mean((2, 3)) - same - itself
    action_by_frame = reg[..., :actions].reshape(*reg.shape[:2], frames, slots, actions).mean(3)  # [S, B, qf, action]
    aligned = np.mean([action_by_frame[:, :, f, f] for f in range(frames)], axis=0) / \
        np.maximum(action_by_frame.mean((2, 3)), 1e-12)
    folder = out / FOLDERS["12"] / "statistics"
    xs = np.arange(1, w.shape[1] + 1)
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    series = [(to_actions, "the 8 action tokens (the trajectory)", ref.SERIES[1]),
              (itself, "itself", ref.SERIES[3]),
              (same, "the other 3 registers of its frame", ref.SERIES[0]),
              (other, "registers of the other 7 frames", ref.SERIES[2])]
    for values, label, colour in series:
        median = np.median(values, 0)
        lo, hi = np.percentile(values, [25, 75], axis=0)
        ax.fill_between(xs, lo, hi, color=colour, alpha=.18, lw=0)
        ax.plot(xs, median, color=colour, label=label, marker="o", markersize=3.5)
    ax.set_xlim(.5, len(xs) + .5)
    ax.set_ylim(0, 1)
    ax.set_xticks(xs)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_xlabel("DiT block")
    ax.set_ylabel("share of the register tokens'\nself-attention")
    ax.set_title(f"What the 32 register tokens read inside the Action-DiT (median and IQR over {len(rows)} scenes)",
                 pad=22)
    ax.text(0, 1.02, "last Euler step, heads averaged; action tokens read only action tokens (100%, by A28's mask)",
            transform=ax.transAxes, fontsize=7.5, color=ref.MUTED)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncol=4, fontsize=7.5)
    ref.save_chart(fig, folder / "register_self_attention_by_block")
    fig, ax = plt.subplots(figsize=(8.2, 3.4))
    median = np.median(aligned, 0)
    lo, hi = np.percentile(aligned, [25, 75], axis=0)
    ax.fill_between(xs, lo, hi, color=ref.SERIES[1], alpha=.18, lw=0)
    ax.plot(xs, median, color=ref.SERIES[1], marker="o", markersize=3.5)
    ax.axhline(1, color=ref.MUTED, lw=1, ls=(0, (4, 3)))
    ax.set_xlim(.5, len(xs) + .5)
    ax.set_xticks(xs)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_xlabel("DiT block")
    ax.set_ylabel("weight on action token f ÷\nmean action weight")
    ax.set_title("Do the registers of future frame f read the action token of the same time step?", pad=22)
    ax.text(0, 1.02, f"median and IQR over {len(rows)} scenes; 1 = no preference (dashed)", transform=ax.transAxes,
            fontsize=7.5, color=ref.MUTED)
    ax.grid(axis="x", visible=False)
    ref.save_chart(fig, folder / "register_time_alignment_by_block")
    return dict(scenes=len(rows), register_to_actions=np.median(to_actions, 0).tolist(),
                register_to_itself=np.median(itself, 0).tolist(),
                register_to_same_frame=np.median(same, 0).tolist(), register_to_other_frames=np.median(other, 0).tolist(),
                time_alignment=np.median(aligned, 0).tolist())


def load_rgb(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"))


def overview(out, category, scenes, info):
    label = CATEGORIES[category][0]
    titles = [f"{s['index']:02d}  {s['token']}\n" + "\n".join(textwrap.wrap(s["reason"], 30)) +
              (f"\nPDMS {s['pdms']:.1f}" if s.get("pdms") is not None else "") for s in scenes]
    vit_cols = [("now_logged", "now · boxes + logged path")] + [(f"target_{f}", f"{ref.FRAME_TIMES[f - 1]} · target")
                                                                 for f in (2, 4, 6, 8)]
    dit_cols = [("now_paths", "now · logged path + A28"), ("dit_focus", "registers · focus heads"),
                ("dit_block", f"registers · block {info['block'] + 1}"), ("dit_ratio", "focus heads ÷ other scenes"),
                ("removal_registers", "removal → registers"), ("removal_trajectory", "removal → trajectory")]
    for suffix, cols, title, bars in (
            ("vit_targets", vit_cols, "where the 4 target registers look on the logged future frames (EMA teacher)",
             (BAR_VIRIDIS,)),
            ("dit", dit_cols, "A28's Action-DiT on the current frame: register-token attention and patch removal",
             (BAR_VIRIDIS, BAR_RATIO))):
        rows = []
        for s in scenes:
            row = []
            for key, caption in cols:
                p = s["paths"].get(key)
                row.append((load_rgb(p), caption) if p and Path(p).exists() else None)
            rows.append(row)
        legend = LEGEND_VIT if suffix == "vit_targets" else LEGEND_DIT
        montage(rows, out / FOLDERS["00"] / f"{category}_{suffix}.png", f"A28 · {label} ({len(scenes)} scenes) · {title}",
                f"{CATEGORIES[category][0]}: scenes chosen from annotations and ego motion only (criteria in README). "
                f"{legend}", row_titles=titles, tile_px=400, left_in=2.25, bars=bars)


def figures(args):
    run, evidence = args.run, args.evidence_run
    spec = json.loads((run / "data/scenes_selected.json").read_text())
    meta = json.loads((run / "data/heatmap_run.json").read_text())
    numbers = json.loads((evidence / "data/figure_numbers.json").read_text())
    dit_numbers = numbers["dit"]
    heads = [(h["block"] - 1, h["head"]) for h in dit_numbers["top_heads"][:6]]
    block = int(dit_numbers["best_block"]) - 1
    import torch
    priors = [torch.load(p, weights_only=True) for p in sorted((evidence / "data").glob("head_prior_shard*.pt"))]
    prior_count = sum(p["count"] for p in priors)
    prior = reduce_maps(sum(p["sum"] for p in priors).numpy(), heads, block)
    key_blocks = sorted({b - 1 for b in dit_numbers.get("blocks_above_prior", [])} | {b for b, _ in heads} | {block})
    info = dict(meta=meta, heads=heads, block=block, prior=prior, prior_count=prior_count, key_blocks=key_blocks,
                prior_tokens={t for p in priors for t in p["tokens"]}, n_evidence=len(list((evidence / "data/stats").glob("*.json"))))
    pdms = ref.read_csv_scores(ref.CSVS["a28"])
    scenes, index = [], {}
    for s in spec["scenes"]:
        if not (run / "data/heatmaps" / f"{s['token']}.json").exists():
            print(f"missing heat-map data for {s['token']} ({s['category']}), skipped", flush=True)
            continue
        s = dict(s, index=index.setdefault(s["category"], 0), pdms=pdms.get(s["token"]))
        index[s["category"]] += 1
        scenes.append(s)
    if args.tokens:
        scenes = [s for s in scenes if s["token"] in args.tokens]
    only = set(args.only or [])
    jobs = [(run, run, s, info, only) for s in scenes]
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(render_scene, jobs):
            results[result["token"]] = result
            print(f"rendered {result['category']}/{result['name']}", flush=True)
    for s in scenes:
        s["paths"] = results[s["token"]]["paths"]
    if not only or "00" in only:
        categories = [c for c in PRIORITY + ["examples"] if any(s["category"] == c for s in scenes)]
        with ProcessPoolExecutor(max_workers=min(args.workers, len(categories))) as pool:
            list(pool.map(overview, [run] * len(categories), categories,
                          [[s for s in scenes if s["category"] == c] for c in categories], [info] * len(categories)))
    (run / "data/figure_scenes.json").write_text(json.dumps(dict(
        heads=[dict(block=b + 1, head=h) for b, h in heads], block=block + 1, key_blocks=[b + 1 for b in key_blocks],
        prior_count=prior_count, scenes=scenes), indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    # Persisted so that a later partial redraw (e.g. --only 00) still writes the folder-12 numbers into the README.
    stats_path = run / "data/selfattn_statistics.json"
    if not only or "12" in only:
        info["selfattn"] = selfattn_statistics(run, run, scenes)
        if info["selfattn"] and not args.tokens:
            stats_path.write_text(json.dumps(info["selfattn"], indent=2))
    elif stats_path.exists():
        info["selfattn"] = json.loads(stats_path.read_text())
    write_readme(run, spec, scenes, info, numbers)
    write_index(run, scenes)
    print("done", flush=True)


FOLDER_TEXT = {
    "00": "每类一张总览拼图，每行一个场景。`<类别>_vit_targets.png`：当前帧（框 + 本车真实路径）和 +1.0/+2.0/+3.0/+4.0 s "
          "未来帧上 4 个目标 register 的注意力；`<类别>_dit.png`：当前帧上 A28 的 Action-DiT —— register token 的注意力"
          "（focus heads / 关键 block）、相对其他场景的比值、以及逐块去掉当前帧 patch 后预测的 register / 轨迹变化。",
    "01": "每个场景一页：上排是未来帧上的目标 register 注意力（+1.0/+2.0/+4.0 s），下排是 Action-DiT 在当前帧上的 register "
          "注意力（focus heads、关键 block）、相对其他场景的比值、去掉 patch 后预测 register 的变化。先看这个文件夹。",
    "02": "EMA 教师（DINOv3-L，A28 的目标编码器）最后一层：4 个 register 的平均注意力在当前帧和 8 个未来帧（24×24 patch）上的"
          "分布。+0.5…+4.0 s 这 8 帧的 register 就是 A28 训练时要预测的目标。单张图 `f<帧>_t+<秒>s_registers_mean.png`。",
    "03": "同上，但 4 个 register 分开画（4 行 × 8 个未来帧）。能看出分工：哪个 register 盯车、哪个铺在路面上。",
    "04": "教师 ViT 内部逐层（24 层）的 register 注意力（+2.0 s 那一帧，4 个 register 平均）。标题里的百分比是这一层 register 的"
          "注意力有多少落在 patch 上（其余落在 CLS/register 自己身上）。",
    "05": "遮挡敏感度（因果）：在 384×384 的教师输入上滑动一个 48×48 的灰块，看 4 个目标 register 变了多少（1 − cos）。"
          "第 1 行注意力，第 2 行遮挡敏感度；+1.0/+2.0/+3.0/+4.0 s 四帧。",
    "06": "当前帧经 A28 自己的编码器（DINOv3-L + LoRA，42×72 patch）时 4 个 register 与 CLS 的注意力。A28 不用这些 register，"
          "DiT 读的是全部 3024 个 patch token —— 放在这里对照。",
    "07": "Action-DiT 逐 block（30 个）的 cross-attention：32 个未来 register token（平均）和 8 个 action token（平均）"
          "在当前帧 3024 个 patch 上的分布，选中的 proposal，10 步 Euler 的最后一步，24 个 head 平均。单张图只存关键 block 和 30 层平均。",
    "08": "6 个 focus head（在证据 run 的 A 半场景上，按 register token 对目标物体的注意力挑出来的）：每个 head 的 register token / "
          "action token 注意力，以及 6 个 head 的平均。",
    "09": "逐个未来帧对照：第 1 行是该帧的目标 register 在未来帧上看哪里，第 2/3 行是 DiT 里**同一帧**的 4 个 register token 在"
          "当前帧上看哪里（focus heads / 关键 block）。",
    "10": "这个场景特有的注意力：DiT 注意力 ÷ 同一 head/block 在其他所有证据场景上同一位置的平均注意力（log2，红多蓝少，¼×–4×）。"
          "去掉了「位置先验」，剩下的才是场景内容决定的部分。",
    "11": "因果图：把当前帧的 4×4 patch 窗口依次从 DiT 的 cross-attention 里拿掉（同样的噪声），看预测的 32 个 register（以及各帧）"
          "和选中轨迹变了多少。不看注意力，直接看依赖。",
    "12": "Action-DiT 内部的联合 self-attention（8 个 action token + 32 个 register token，40×40 矩阵，行 = 谁在读，列 = 读谁）："
          "关键 block 的单张矩阵、30 个 block 的拼图，以及 `statistics/` 里全部场景的汇总曲线（register token 的注意力有多少给了 "
          "action token / 它自己 / 同一帧的其他 3 个 register / 其他帧的 register；第 f 帧的 register 是否更偏向第 f 个 action token）。"
          "灰色 = 被 A28 的 mask 屏蔽（action 读 register）。",
}


def write_readme(run, spec, scenes, info, numbers):
    c, o, d, r = (numbers.get(k, {}) for k in ("categories", "occlusion", "dit", "removal"))
    on_path = "< 1.5 m\n(on the path)"
    lines = ["# A28 多场景注意力热力图：目标 register 看哪里，Action-DiT 的 register token 看哪里", "",
             "模型：A28（navtrain 复现，navtest 94.04），用评测保存的 hydra 配置和 checkpoint 重建，按评测协议（逐场景 seed，"
             "base 2，FP32）重跑；热力图都由模块自己的 Q/K 重算（自检误差 ≤ 5e-5），模型没有任何改动。", "",
             "**先看** `01_scene_summary/montage/<类别>/` 和 `00_overview/`。每个子文件夹里 `panels/<类别>/<序号>_<token>/` 是"
             "单张高清图（相机原分辨率 1920×1080 PNG），`montage/<类别>/` 是拼图，两者分开放。`index.html` 是按类别排的总览。", "",
             "## 场景怎么选的", "",
             f"- 场景池：证据可视化 run（`{Path(spec['evidence_run']).name}`，{spec['pool']['statistics_scenes']} 个 navtest "
             f"场景）里**留出的 B 半**（{spec['pool']['half_b']} 个场景，按 crc32(token) 划分）。DiT 的 focus head 和关键 block "
             "是在 **A 半**上挑的，所以这里的场景没有参与挑 head —— 热力图不是在\"挑 head 用的场景\"上自证。",
             "- 只按标注和本车日志轨迹分类（NAVSIM 3D 框、track token、本车 4 s 位姿），**不看模型输出、不看分数**；"
             f"每类在符合条件的场景里用固定 seed（{spec['seed']}）随机抽 {spec['per_category']} 个（不足就全取）。"
             "一个场景符合多类时归到更少见的那类（" + " → ".join(spec["priority"]) + "）。",
             "- 另外沿用之前证据可视化的 8 个示例场景（examples，不是按情境挑的）。", "",
             "| 类别 | 判据 | 符合条件 | 选中 |", "|---|---|---|---|"]
    for category in spec["priority"] + ["examples"]:
        n = sum(s["category"] == category for s in scenes)
        count = spec["counts"].get(category, {})
        lines.append(f"| {category}（{CATEGORIES[category][0]}） | {CATEGORIES[category][1]} | "
                     f"{count.get('matching', '—')} | {n} |")
    lines += ["", "每个场景的入选理由（如 \"pedestrian 1.2 m from the ego's 4 s path\"）写在图的副标题里，也在 "
              "`data/figure_scenes.json`。A28 在该场景的 navtest PDMS 取自评测 CSV，只作参考。", "",
              "## 图例（所有图通用）", "",
              "- 热力图：viridis，一个 patch 一块；**每张图各自**从 0 到自己的 99.5 分位着色，所以不同图之间颜色不可比、只看分布；"
              "照片上叠一层随数值增强的半透明色（不透明度 0.18 → 0.9）。",
              "- **洋红色带**：本车日志里真实走过的路径（宽约 2 m，点 = 每 0.5 s）。未来帧上只画\"从这一帧往后\"的部分（日志最多到 +5 s）。",
              "- **白色虚线**：A28 选中的轨迹（只画在当前帧的 DiT 图上）。",
              "- 框：NAVSIM 3D 框投影到前视相机。**橙红** = 离本车 4 s 日志路径 < 1.5 m 的物体（\"路径上的物体\"，用真值定义，"
              "与模型无关）；白色 = 其他物体。",
              "- DiT 图最上面两行 patch **灰掉**：在每个场景里它们都拿走约 14% 的 register 注意力（与场景内容无关，像 attention "
              "sink）。灰掉且不参与色标，否则其余区域会被压成暗色。因果图（11）不灰。",
              "- 比值图（10、01 下排第 3 张）：log2((本场景注意力 + 1/3024) ÷ (其他场景同一 head、同一位置的平均 + 1/3024))，红 = 多、蓝 = 少，¼×–4×。分子分母都加上均匀分布的水平 1/3024，这样两边注意力都很小的 patch 不会因为噪声显出很深的颜色。", "",
              "## 子文件夹", ""]
    lines += [f"- `{FOLDERS[k]}/`：{text}" for k, text in FOLDER_TEXT.items()]
    heads = info["heads"]
    lines += ["", f"focus heads（block/head，block 从 1 数）：" + "、".join(f"{b + 1}/{h}" for b, h in heads) +
              f"；关键 block：{info['block'] + 1}（证据 run 里 A 半选出、B 半上验证）。", "",
              "## 怎么读（数字来自 808 场景的证据 run，见该 run 的 README）", ""]
    if c:
        area, reg = np.asarray(c["area"]), np.asarray(c["registers"])
        per = np.asarray(c["per_register"]) / area
        path_ratio = c.get("object_enrichment_by_path", {}).get(on_path)
        lines.append(f"- **目标 register（Q1）**：车辆拿到的注意力是其面积占比的 {c['enrichment'][0]:.2f} 倍，但 "
                     f"{100 * (1 - reg[:3].sum()):.0f}% 的注意力仍落在背景（路面、天空、建筑）上；"
                     + (f"离本车路径 < 1.5 m 的物体中位数是面积占比的 {path_ratio[0]:.1f} 倍（n = {path_ratio[1]}），"
                        if path_ratio else "")
                     + "其余物体约 0.9 倍。4 个 register 分工：" +
                     "，".join(f"register {i + 1} 对车 {per[i, 0]:.2f}×" for i in range(4)) + "。")
    if o:
        occ = o.get("object_ratio_by_path", {}).get(on_path)
        lines.append(f"- **遮挡（因果，Q1）**：遮住一帧里所有交通参与者，4 个目标 register 的变化是遮住等面积背景的 "
                     f"{o['ratio_median']:.1f} 倍（{100 * o['agents_greater']:.0f}% 的帧更大）"
                     + (f"；只遮一个路径上的物体就是 {occ[0]:.1f} 倍（{100 * occ[2]:.0f}% 的情况更大）" if occ else "") + "。")
    if d:
        lines.append(f"- **Action-DiT（Q2）**：只有第 {', '.join(map(str, d.get('blocks_above_prior', [])))} 层的 register "
                     f"token（head 平均）对目标物体的注意力高于位置先验；focus heads 在留出场景上给目标物体 "
                     f"{2 ** min(t['split_b'] for t in d['top_heads'][:6]):.1f}–{2 ** max(t['split_b'] for t in d['top_heads'][:6]):.1f}"
                     f" 倍于先验的注意力。逐帧特异性几乎为零（对角 − 非对角 = {d.get('frame_specificity_diag_minus_off', 0):+.3f}）："
                     "DiT 并不为不同的未来帧去看当前帧的不同地方，所以 09 里 8 列下排基本一样。")
    if r:
        f_ = r.get("focus", {})
        lines.append(f"- **去掉 patch（因果，Q2）**：从 DiT 的 cross-attention 里拿掉目标物体在当前帧的 patch，预测 register 的变化是"
                     f"拿掉等量背景 patch 的 {f_.get('ratio_median', float('nan')):.1f} 倍（{100 * f_.get('greater', 0):.0f}% 的场景更大，"
                     f"n = {f_.get('n', 0)}）；轨迹平均移动 {f_.get('traj_median', 0):.3f} m（背景对照 "
                     f"{f_.get('ctrl_traj_median', 0):.3f} m）。")
    sa = info.get("selfattn") or {}
    if sa:
        to_actions = np.asarray(sa["register_to_actions"])
        align = np.asarray(sa["time_alignment"])
        busy = [i + 1 for i, v in enumerate(to_actions) if v >= .2]
        busy_text = (f"{busy[0]}–{busy[-1]}" if busy and busy == list(range(busy[0], busy[-1] + 1))
                     else ", ".join(map(str, busy)) or "—")
        busy_align = align[[b - 1 for b in busy]] if busy else align
        odd = [(i + 1, align[i], to_actions[i]) for i in range(len(align)) if abs(align[i] - 1) > .1]
        odd_text = ("、".join(f"第 {b} 层 {a:.2f}×" for b, a, _ in odd) +
                    f"，但这些层里 register 读 action 的比例中位数最多 {max(t for *_, t in odd):.2f}，几乎不读轨迹"
                    if odd else "没有")
        lines.append(f"- **DiT 内部的联合（12）**：register token 在 self-attention 里读 action token（也就是轨迹），"
                     f"在第 {busy_text} 层最多（{sa['scenes']} 个场景的中位数最高 "
                     f"{to_actions.max():.2f}，即 {100 * to_actions.max():.0f}% 的注意力给了 8 个 action token）；靠后的层里 register "
                     f"主要读自己（第 {int(np.argmax(sa['register_to_itself'])) + 1} 层中位数 {max(sa['register_to_itself']):.2f}），"
                     f"读 action 的比例很低（第 19–{len(to_actions) - 1} 层中位数 "
                     f"{min(to_actions[18:-1]):.2f}–{max(to_actions[18:-1]):.2f}），最后一层回升到 {to_actions[-1]:.2f}。"
                     f"在 register 真正读轨迹的那几层（第 {busy_text} 层），第 f 帧的 register 对 8 个 action token 一视同仁"
                     f"（读同一时刻 action token 的权重 ÷ 平均权重 = {busy_align.min():.2f}–{busy_align.max():.2f}，1 = 无偏好）；"
                     f"30 层里 {int(np.sum(np.abs(align - 1) <= .1))} 层在 0.9–1.1 之间，偏离较大的是{odd_text}。"
                     f"也就是说，register 读的是整条轨迹，而不是\"自己那一时刻\"的那个点。")
    lines += ["", "## 一个容易讲错的地方：register 不在推理时把信息交给轨迹", "",
              "A28 的配置是 `attention_mode: register_reads_action`（`navsim/agents/drivoR_action_dit_register/dit.py` 里 "
              "`mask[action_slice, register_slice] = False`）：**action token 永远读不到 register token**，12 里 action 行的 register 列"
              "权重逐位为 0。cross-attention 和 FFN 又是逐 token 的，所以推理时轨迹完全不经过 register 分支。",
              "因此 \"register 关注到当前帧该关注的物体，然后才有相应的预测\" 里的\"预测\"，在 A28 里成立的是**未来帧 register 的预测**"
              "（register token 读当前帧的物体 + 读轨迹 → 预测未来帧的 4 个 register）；对**轨迹**的帮助只能来自训练：register 目标的"
              "梯度塑造了 action 和 register 共享的 30 个 DiT block 与当前帧编码器。11 里\"去掉 patch → 轨迹变化\"走的是 action token "
              "自己的 cross-attention，不是 register。要论证 register 对轨迹有帮助，证据是训练消融（有/无 register 目标、换目标的 PDMS），"
              "热力图能说明的是 register 学到了什么、从哪里读。", ""]
    lines += ["", "## 注意事项（不要过度解读）", "",
              "- **注意力 ≠ 信息**：热力图显示 register 从哪里读，不等于它编码了什么；05 和 11 是因果的那一面，两种图要一起看。",
              "- **focus heads 是 720 个 head 里挑出来的 6 个**，用来看\"最会看物体的那几个 head 在看什么\"，不代表整个 DiT；"
              "head 平均（07）在大多数 block 里接近位置先验 + 顶部 sink，物体聚焦主要在 26–29 层的少数 head 里。"
              "head 平均后 action token 反而比 register token 更集中在物体上（07 的 `_actions` 拼图）。",
              "- 物体级别的相关（register 注意力 vs 物体）在证据 run 里和\"与场景无关的平均注意力图\"一样高，即主要由位置解释；"
              "10 的比值图就是为此而画——它扣掉了位置先验。",
              "- 教师看的是整帧压到 384×384（24×24 patch），学生是 1152×672（42×72 patch），所以两种热力图的块大小不同。",
              "- 路径投影：地面高度用本场景 30 m 内车辆框底部的中位数估计（默认后轴下 0.32 m），忽略俯仰；远处（> 40 m）可能差几个像素。",
              "- 场景的 PDMS 只是单场景评测数字，不是任何汇总指标。", ""]
    (run / "README.md").write_text("\n".join(lines), encoding="utf-8")


def write_index(run, scenes):
    rel = lambda p: html.escape(str(Path(p).relative_to(run)))
    parts = ["<!doctype html><html><head><meta charset='utf-8'><title>A28 register heat maps</title>",
             "<meta name='viewport' content='width=device-width, initial-scale=1'>",
             "<style>:root{--bg:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--line:#e1e0d9}"
             "@media (prefers-color-scheme: dark){:root:not([data-theme='light']){--bg:#161615;--ink:#f3f2ee;"
             "--ink2:#c3c2b7;--muted:#9a9890;--line:#3a3935}}"
             "body{background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,sans-serif;margin:0 auto;"
             "max-width:1500px;padding:16px}img{max-width:100%;height:auto;border:1px solid var(--line)}"
             "a{color:#2a78d6}table{border-collapse:collapse;width:100%}td{border-top:1px solid var(--line);"
             "padding:8px 6px;vertical-align:top}td.meta{width:260px;color:var(--ink2)}.links a{margin-right:10px;"
             "white-space:nowrap}h2{margin-top:40px}</style></head><body>",
             "<h1>A28 · where the target registers and the Action-DiT's register tokens look</h1>",
             "<p>Scenes chosen by driving situation from annotations only (README.md, in Chinese, has the criteria and how "
             "to read every folder). Click any image for the full-resolution file.</p>"]
    for category in PRIORITY + ["examples"]:
        chosen = [s for s in scenes if s["category"] == category]
        if not chosen:
            continue
        parts.append(f"<h2>{html.escape(CATEGORIES[category][0])} ({len(chosen)} scenes)</h2>")
        for suffix in ("vit_targets", "dit"):
            path = run / FOLDERS["00"] / f"{category}_{suffix}.png"
            if path.exists():
                parts.append(f"<p><a href='{rel(path)}'><img loading='lazy' src='{rel(path)}' alt='{category} {suffix}'></a></p>")
        parts.append("<table>")
        for s in chosen:
            summary = run / FOLDERS["01"] / "montage" / category / f"{s['index']:02d}_{s['token']}.png"
            links = []
            for key in ("02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12"):
                for path in sorted((run / FOLDERS[key] / "montage" / category).glob(f"{s['index']:02d}_{s['token']}*.png")):
                    links.append(f"<a href='{rel(path)}'>{FOLDERS[key][3:]}{path.stem[len(s['token']) + 3:]}</a>")
            pdms = f"<br>PDMS {s['pdms']:.1f}" if s.get("pdms") is not None else ""
            image = f"<a href='{rel(summary)}'><img loading='lazy' src='{rel(summary)}' alt='{s['token']}'></a>" \
                if summary.exists() else ""
            parts.append(f"<tr><td class='meta'><b>{s['index']:02d} · {s['token']}</b><br>{html.escape(s['reason'])}"
                         f"{pdms}<div class='links'>{'<br>'.join(links)}</div></td><td>{image}</td></tr>")
        parts.append("</table>")
    parts.append("</body></html>")
    (run / "index.html").write_text("\n".join(parts), encoding="utf-8")


def main():
    args = parse_args()
    if args.command == "select":
        select(args)
    else:
        figures(args)


if __name__ == "__main__":
    main()
