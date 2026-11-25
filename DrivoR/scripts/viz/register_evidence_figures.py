"""Figures for an A28 register-evidence run (data written by register_evidence_compute.py).

Each visualisation has its own folder <run>/<NN_name>/ with
  panels/   one image per panel: photos and heat maps at the full 1920x1080 camera resolution, charts as 300 dpi PNG
            plus a vector PDF;
  montage/  the stitched overview(s), one image each.
<run>/README.md explains every folder (in Chinese) with the numbers behind it; <run>/index.html links all montages.

Heat maps follow the earlier A28 attention figures: viridis, one block per patch token, colour linear from 0 to the
99.5th percentile of each map, over the photo with a light wash (opacity 0.18 -> 0.9 growing with value**2).
Projected NAVSIM boxes: white outlines; the object a figure is about is outlined in orange-red.
"""

import argparse
import csv
import html
import json
import os
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageDraw

DRIVOR_ROOT = Path(__file__).resolve().parents[2]
GAPFILL = DRIVOR_ROOT / "exp/action_dit_method17_gapfill/ke"
HALF = DRIVOR_ROOT / "exp/navtrain_half_ablations/ke"
# Evaluation CSVs (fixed per-scene seed 2, FP32, navtest), as linked in A28_FAMILY_HISTORY_AND_CURRENT_20261106.md.
CSVS = {
    "a28": GAPFILL / "eval_navtest_drivoR_gapfill_a28_repeat/gapfill_a28_repeat_seed2_20261106_123415/2026.11.07.12.53.11.csv",
    "a28_first": GAPFILL / "eval_navtest_drivoR_gapfill_original_pretrained_rope/gapfill_original_pretrained_rope_seed2_20261102_214942/2026.11.03.22.10.11.csv",
    "current_patch1": GAPFILL / "eval_navtest_drivoR_gapfill_a28_current_patch1/gapfill_a28_current_patch1_seed2_20261112_203549/2026.11.13.20.27.59.csv",
    "current_patch4": GAPFILL / "eval_navtest_drivoR_gapfill_a28_current_patch4/gapfill_a28_current_patch4_seed2_20261112_204423/2026.11.14.10.12.11.csv",
    "current_patch16": GAPFILL / "eval_navtest_drivoR_gapfill_a28_current_patch16/gapfill_a28_current_patch16_seed2_20261112_203549/2026.11.14.18.54.16.csv",
    "current_registers": GAPFILL / "eval_navtest_drivoR_gapfill_a28_current_registers/gapfill_a28_current_registers_seed2_20261112_153105/2026.11.13.13.07.34.csv",
    "future_dino_patch4": GAPFILL / "eval_navtest_drivoR_gapfill_a28_dino_patch4/gapfill_a28_dino_patch4_seed2_20261105_083126/2026.11.06.09.04.01.csv",
    "half_a28": HALF / "eval_navtest_drivoR_half_a28/half_a28_seed2_after_dlcatlogbw4zbpn3_20261024_231341/seed2_20261031_121442/2026.10.31.20.38.39.csv",
    "half_a28_repro": GAPFILL / "eval_navtest_drivoR_gapfill_half_a28/gapfill_half_a28_seed2_20261102_214942/2026.11.03.15.41.13.csv",
    "half_patch16": HALF / "eval_navtest_drivoR_half_a28_patch16/half_a28_patch16_seed2_after_dlc1aut4azaufm8s_20261024_231341/seed2_20261031_121442/2026.10.31.17.25.55.csv",
    "a27_run1": GAPFILL / "eval_navtest_drivoR_gapfill_original_pretrained_a27/gapfill_original_pretrained_a27_seed2_20261104_013857/2026.11.05.01.59.44.csv",
    "a27_run2": GAPFILL / "eval_navtest_drivoR_gapfill_a27_repeat/gapfill_a27_repeat_seed2_20261107_162126/2026.11.08.16.30.41.csv",
    "dinov2_ema": GAPFILL / "eval_navtest_drivoR_gapfill_a28_dinov2_ema/gapfill_a28_dinov2_ema_seed2_20261105_083126/2026.11.06.09.51.13.csv",
    "dinov2_ema_repeat": GAPFILL / "eval_navtest_drivoR_gapfill_a28_dinov2_ema_repeat/gapfill_a28_dinov2_ema_repeat_seed2_20261112_160049/2026.11.13.17.19.03.csv",
    "vjepa21_patch4": GAPFILL / "eval_navtest_drivoR_gapfill_a28_vjepa21_both_ema_patch4/gapfill_a28_vjepa21_both_ema_patch4_seed2_20261107_222940/2026.11.09.03.37.00.csv",
    "vjepa21_patch4_repeat": GAPFILL / "eval_navtest_drivoR_gapfill_a28_vjepa21_both_ema_patch4_repeat/gapfill_a28_vjepa21_both_ema_patch4_repeat_seed2_20261112_160049/2026.11.13.18.04.05.csv",
}

HEAT = matplotlib.colormaps["viridis"]
WASH = (0.18, 0.9)
CLIP = 99.5
# Chart chrome and the validated reference categorical order (blue, orange, aqua first: all-pairs safe).
SURFACE, INK, INK2, MUTED, GRIDLINE, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#104281", "#2a78d6", "#9ec5f4", "#f0efec", "#f2a3a2", "#e34948", "#9c1f1f"])
HIGHLIGHT = (255, 84, 46)
FRAME_TIMES = [f"+{0.5 * (i + 1):.1f} s" for i in range(8)]
CATEGORIES = ("vehicle", "vru", "static", "ground", "above_horizon")
CATEGORY_LABELS = {"vehicle": "Vehicles", "vru": "Pedestrians &\nbicycles", "static": "Static objects\n(cones, barriers…)",
                   "ground": "Other ground\n(below horizon)", "above_horizon": "Above horizon\n(sky, buildings, trees)"}
# Distance of an object (any annotated position, now..+4 s) from the ego's logged path over the same 4 s.
RELEVANCE_BINS = [(0, 1.5, "< 1.5 m\n(on the path)"), (1.5, 3, "1.5–3 m"), (3, 6, "3–6 m"), (6, 15, "6–15 m"),
                  (15, 1e9, "> 15 m")]
RELEVANCE_LABEL = "distance from the ego's logged path (now … +4 s)"
N_STUDENT = 42 * 72  # current-frame patch tokens (1152x672 / 16)
TEACHER_PATCH_PX = 16  # DINOv3 ViT-L/16 on the 384x384 teacher input
MIN_AREA_PATCHES = 0.5  # objects smaller than half a patch on the relevant grid are left out of per-object statistics

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRIDLINE, "grid.linewidth": .6,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "legend.frameon": False, "legend.fontsize": 8.5, "lines.linewidth": 2,
})


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="output directory of register_evidence_compute.py")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--only", nargs="*", help="folders to (re)draw, e.g. 01 08")
    parser.add_argument("--skip-examples", action="store_true", help="statistics only, keep the example images")
    args = parser.parse_args()
    caller = Path(os.environ.get("DRIVOR_CALLER_CWD", os.getcwd()))
    if not args.run.is_absolute():
        args.run = (caller / args.run).resolve()
    return args


# ----------------------------------------------------------------------------- drawing primitives

def cell_index(height, width, rows, cols):
    return (((np.arange(height) + .5) * rows / height).astype(int), ((np.arange(width) + .5) * cols / width).astype(int))


def overlay(image, values, grid, clip=CLIP):
    """Viridis wash over a uint8 photo, one block per grid cell (same pixel->cell rule as the compute stage)."""
    h, w = image.shape[:2]
    values = np.asarray(values, np.float64).reshape(grid)
    level = np.clip(values / max(float(np.percentile(values, clip)), 1e-12), 0, 1)
    r, c = cell_index(h, w, *grid)
    level = level[r][:, c]
    alpha = (WASH[0] + (WASH[1] - WASH[0]) * level ** 2)[..., None]
    out = image.astype(np.float32) / 255 * (1 - alpha) + HEAT(level)[..., :3].astype(np.float32) * alpha
    return (np.clip(out, 0, 1) * 255 + .5).astype(np.uint8)


def draw_polygons(image, polygons, highlight=(), scale=1.0):
    """White outlines for every projected box, the highlighted ones in orange-red on top."""
    canvas = Image.fromarray(image)
    draw = ImageDraw.Draw(canvas, "RGBA")
    width = max(2, round(2.5 * scale))
    for key, poly in sorted(polygons.items(), key=lambda kv: kv[0] in highlight):
        points = [tuple(map(float, p)) for p in poly * scale]
        points.append(points[0])
        if key in highlight:
            draw.line(points, fill=(*HIGHLIGHT, 255), width=width * 2 + 1, joint="curve")
        else:
            draw.line(points, fill=(255, 255, 255, 215), width=width, joint="curve")
    return np.asarray(canvas)


def save_png(array, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path, compress_level=6)


def save_chart(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def thumbnail(array, width):
    image = Image.fromarray(array)
    height = round(image.height * width / image.width)
    return np.asarray(image.resize((width, height), Image.Resampling.LANCZOS))


def save_montage(rows, path, title, subtitle="", row_titles=None, tile_px=640, colorbar_note=None, dpi=200):
    """rows: list of rows of (image, caption) or None. One stitched figure, ~tile_px pixels per tile."""
    n_rows, n_cols = len(rows), max(len(r) for r in rows)
    first = next(t for r in rows for t in r if t is not None)[0]
    tile_w = tile_px / dpi
    tile_h = tile_w * first.shape[0] / first.shape[1]
    gap_x, caption_h = .05, .2
    left = 1.25 if row_titles else .12
    top = .62 + (.2 if subtitle else 0)
    bottom = .55 if colorbar_note else .15
    fig_w = left + n_cols * tile_w + (n_cols - 1) * gap_x + .12
    fig_h = top + n_rows * (tile_h + caption_h) + bottom
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi)
    fig.text(.12 / fig_w, 1 - .3 / fig_h, title, fontsize=13, fontweight="bold", color=INK, va="center")
    if subtitle:
        fig.text(.12 / fig_w, 1 - .58 / fig_h, subtitle, fontsize=8.5, color=INK2, va="center")
    for i, row in enumerate(rows):
        y = fig_h - top - (i + 1) * (tile_h + caption_h) + 0
        if row_titles:
            fig.text(.12 / fig_w, (y + tile_h / 2) / fig_h, row_titles[i], fontsize=8.5, color=INK, va="center",
                     ha="left", wrap=True)
        for j, tile in enumerate(row):
            if tile is None:
                continue
            image, caption = tile
            ax = fig.add_axes([(left + j * (tile_w + gap_x)) / fig_w, y / fig_h, tile_w / fig_w, tile_h / fig_h])
            ax.imshow(thumbnail(image, int(tile_px * 1.5)), interpolation="lanczos")
            ax.set_axis_off()
            if caption:
                ax.text(0, 1.02, caption, transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom", ha="left")
    if colorbar_note:
        cax = fig.add_axes([left / fig_w, .2 / fig_h, min(3.0, n_cols * tile_w * .35) / fig_w, .1 / fig_h])
        gradient = np.linspace(0, 1, 256)[None]
        cax.imshow(gradient, aspect="auto", cmap=HEAT)
        cax.set_yticks([])
        cax.set_xticks([0, 255])
        cax.set_xticklabels(["0", "p99.5"], fontsize=7, color=MUTED)
        cax.tick_params(length=0)
        for spine in cax.spines.values():
            spine.set_visible(False)
        cax.grid(False)
        fig.text((left + min(3.0, n_cols * tile_w * .35) + .15) / fig_w, .25 / fig_h, colorbar_note, fontsize=7.5,
                 color=MUTED, va="center")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def save_colorbar(path, note):
    fig, ax = plt.subplots(figsize=(4.2, .55))
    ax.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap=HEAT)
    ax.set_yticks([])
    ax.set_xticks([0, 255])
    ax.set_xticklabels(["0", "99.5th percentile of the map"], color=INK2)
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(note, fontsize=8.5, fontweight="normal", color=INK2)
    save_chart(fig, path)


# ----------------------------------------------------------------------------- data

class Run:
    def __init__(self, path):
        self.path = path
        self.meta = json.loads((path / "data/scenes.json").read_text())
        self.stats = {}
        for p in sorted((path / "data/stats").glob("*.json")):
            self.stats[p.stem] = json.loads(p.read_text())
        self.examples = [t for t in self.meta["examples"] if (path / "data/examples" / f"{t}.npz").exists()]
        priors = [torch.load(p, weights_only=True) for p in sorted((path / "data").glob("head_prior_shard*.pt"))]
        # Sum over scenes of the per-head group maps [L, H, 9, N]; the scene-agnostic prior of a scene is the mean of
        # the OTHER scenes (leave-one-out), see dit_samples.
        self.prior_count = sum(p["count"] for p in priors)
        self.prior_sum = sum(p["sum"] for p in priors).numpy() if priors else None
        self.prior_tokens = {t for p in priors for t in p["tokens"]}

    def arrays(self, token):
        return np.load(self.path / "data/stats" / f"{token}.npz")

    def heavy(self, token):
        return np.load(self.path / "data/examples" / f"{token}.npz")


def scene_split(token):
    return zlib.crc32(token.encode()) % 2  # 0 = selection half (A), 1 = held-out half (B)


def bootstrap(values_by_scene, statistic, n=2000, seed=0):
    """Percentile 95% CI of statistic(list of per-scene items) under resampling of scenes."""
    rng = np.random.default_rng(seed)
    items = list(values_by_scene)
    estimates = [statistic([items[i] for i in rng.integers(len(items), size=len(items))]) for _ in range(n)]
    return np.percentile(estimates, [2.5, 97.5])


def bin_of(value):
    for lo, hi, label in RELEVANCE_BINS:
        if lo <= value < hi:
            return label
    return RELEVANCE_BINS[-1][2]


def focus_track(stats):
    """The current-frame object that the future target registers attend to most (mean over the future frames where
    it is visible) - the same rule the compute stage used for the patch-removal test."""
    current = {o["track"]: o for o in stats["frames"][0]["objects"]}
    shares = {}
    for frame in stats["frames"][1:]:
        for o in frame["objects"]:
            if o["track"] in current:
                shares.setdefault(o["track"], []).append(o["teacher_attention_mean"])
    candidates = {t: np.mean(v) for t, v in shares.items() if current[t].get("student_patches", 0) >= 2}
    return max(candidates, key=candidates.get) if candidates else None


# ----------------------------------------------------------------------------- 01 ablations

def read_csv_scores(path):
    """Per-scene PDMS x 100 of the valid rows (the CSV's own 'average' row is their mean)."""
    with open(path) as stream:
        return {row["token"]: 100 * float(row["score"]) for row in csv.DictReader(stream)
                if row["token"] != "average" and row["valid"] == "True"}


def dot_rows(ax, rows, comps, title, note=None):
    """Horizontal dot plot: one row per variant, the first row is the reference (dashed line); error bars are the
    paired 95% CI of the difference to the reference, drawn around each variant's mean."""
    reference = comps[rows[0][0]]["reference_mean"]
    for i, (name, text, color) in enumerate(rows):
        c = comps[name]
        err = None if i == 0 else [[c["delta"] - c["lo"]], [c["hi"] - c["delta"]]]
        ax.errorbar([c["mean"]], [i], xerr=err, color=color, marker="o", markersize=8, capsize=3, lw=1.3, zorder=3)
        label = f"{c['mean']:.2f}" if i == 0 else f"{c['mean']:.2f}   Δ {c['delta']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}]"
        ax.annotate(label, (c["mean"], i), textcoords="offset points", xytext=(0, 9), fontsize=7.5, color=INK2,
                    ha="center")
    ax.axvline(reference, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[1] for r in rows], color=INK)
    ax.set_ylim(len(rows) - .4, -.7)
    lows = [comps[n]["mean"] - (comps[n]["delta"] - comps[n]["lo"]) for n, _, _ in rows]
    highs = [comps[n]["mean"] + (comps[n]["hi"] - comps[n]["delta"]) for n, _, _ in rows]
    pad = .25
    ax.set_xlim(min(lows) - pad, max(highs) + pad)
    ax.set_xlabel("navtest PDMS")
    ax.set_title(title, fontsize=10)
    if note:  # a fixed distance below the axes, so it never meets the x label whatever the axes height
        ax.annotate(note, xy=(0, 0), xycoords="axes fraction", xytext=(0, -40), textcoords="offset points",
                    fontsize=7.5, color=MUTED, va="top")
    ax.grid(axis="y", visible=False)


def paired(reference, variant, n=4000, seed=0):
    tokens = sorted(set(reference) & set(variant))
    a = np.array([reference[t] for t in tokens])
    b = np.array([variant[t] for t in tokens])
    d = b - a
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(len(d), size=(n, len(d)))].mean(1)
    return dict(delta=float(d.mean()), lo=float(np.percentile(boots, 2.5)), hi=float(np.percentile(boots, 97.5)),
                n=len(tokens), mean=float(b.mean()), reference_mean=float(a.mean()))


def figure_ablations(out):
    folder = out / "01_ablation_token_budget"
    scores = {name: read_csv_scores(path) for name, path in CSVS.items()}
    means = {name: float(np.mean(list(s.values()))) for name, s in scores.items()}
    numbers = {"means": means}

    # Current-frame readout: what the Action-DiT may cross-attend to in the current frame (future targets fixed).
    current = [("a28", "3024 patch tokens (A28)", SERIES[0]), ("current_patch16", "16 pooled patches", SERIES[0]),
               ("current_patch4", "4 pooled patches", SERIES[0]), ("current_patch1", "1 pooled patch", SERIES[0]),
               ("current_registers", "4 native registers", SERIES[1])]
    comps = {name: paired(scores["a28"], scores[name]) for name, _, _ in current}
    numbers["current"] = comps
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    dot_rows(ax, current, comps, "Current frame: fewer or pooled tokens cost 0.8–1.5 PDMS",
             note=f"future targets fixed (4 EMA registers × 8 frames); bars: paired 95% CI of Δ vs A28 over "
                  f"{comps['current_patch1']['n']} navtest scenes; 64 pooled patches still training")
    save_chart(fig, folder / "panels/current_frame_readout")

    # Future target: registers vs pooled patches of the same EMA encoder (current frame fixed: 3024 patches).
    full = [("a28", "4 registers / frame (A28)", SERIES[0]), ("future_dino_patch4", "4 pooled patches / frame", SERIES[1])]
    half = [("half_a28", "4 registers / frame (run 1)", SERIES[0]),
            ("half_a28_repro", "4 registers / frame (run 2)", SERIES[0]),
            ("half_patch16", "16 pooled patches / frame", SERIES[1])]
    numbers["future_full"] = {n: paired(scores["a28"], scores[n]) for n, _, _ in full}
    numbers["future_half"] = {n: paired(scores["half_a28"], scores[n]) for n, _, _ in half}
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 4.6), gridspec_kw=dict(height_ratios=[2, 3], hspace=.9))
    dot_rows(axes[0], full, numbers["future_full"], "Full navtrain")
    dot_rows(axes[1], half, numbers["future_half"], "Half navtrain",
             note="current frame fixed (3024 patch tokens); bars: paired 95% CI of Δ vs the first row")
    fig.suptitle("Future targets: pooled patches (even 4× as many) do not beat 4 registers per frame", x=.02,
                 ha="left", fontsize=10.5, fontweight="bold", color=INK, y=.99)
    save_chart(fig, folder / "panels/future_target")

    # Same-recipe repeats: how large a gap is noise.
    pairs = [("A28", "a28_first", "a28"), ("A27", "a27_run1", "a27_run2"), ("A28 half data", "half_a28", "half_a28_repro"),
             ("DINOv2 dual EMA", "dinov2_ema", "dinov2_ema_repeat"),
             ("V-JEPA2.1 patch4", "vjepa21_patch4", "vjepa21_patch4_repeat")]
    numbers["repeats"] = {label: paired(scores[a], scores[b]) for label, a, b in pairs}
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    for i, (label, a, b) in enumerate(pairs):
        ax.plot([means[a], means[b]], [i, i], color=AXIS, lw=2, zorder=1)
        ax.scatter([means[a]], [i], s=52, color=SERIES[0], zorder=3, label="first run" if i == 0 else None)
        ax.scatter([means[b]], [i], s=52, color=SERIES[1], zorder=3, label="repeat" if i == 0 else None)
        ax.annotate(f"Δ {means[b] - means[a]:+.2f}", (max(means[a], means[b]), i), textcoords="offset points",
                    xytext=(8, -3), fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(pairs)))
    ax.set_yticklabels([p[0] for p in pairs], color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("navtest PDMS")
    ax.set_title(f"Same recipe, trained twice: gaps up to "
                 f"{max(abs(means[b] - means[a]) for _, a, b in pairs):.2f} PDMS")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, borderaxespad=.3)
    save_chart(fig, folder / "panels/repeat_run_spread")

    save_chart_grid(folder, ["current_frame_readout", "future_target", "repeat_run_spread"],
                    folder / "montage/montage.png",
                    "Token budget: the current frame needs its patch tokens, a future frame does not")
    return numbers


def save_chart_grid(folder, names, path, title, cols=3):
    """Stitch the 300-dpi chart PNGs folder/panels/<name>.png into rows of `cols` at their native size (so every
    chart keeps the same text size), top-aligned."""
    images = [Image.open(folder / "panels" / f"{n}.png").convert("RGB") for n in names]
    rows = [images[i:i + cols] for i in range(0, len(images), cols)]
    gap, margin, title_h = 90, 80, 200
    width = max(sum(i.width for i in row) + gap * (len(row) - 1) for row in rows) + 2 * margin
    height = title_h + sum(max(i.height for i in row) for row in rows) + (len(rows) - 1) * gap + margin
    canvas = Image.new("RGB", (width, height), SURFACE)
    y = title_h
    for row in rows:
        x = margin
        for image in row:
            canvas.paste(image, (x, y))
            x += image.width + gap
        y += max(i.height for i in row) + gap
    fig = plt.figure(figsize=(width / 300, title_h / 300), dpi=300)
    fig.text(margin / width, .5, title, fontsize=15, fontweight="bold", color=INK, va="center")
    fig.canvas.draw()
    banner = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)
    canvas.paste(banner.crop((0, 0, width, title_h)), (0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


# ----------------------------------------------------------------------------- 03 / 04 / 08 / 09 statistics

def category_table(run):
    rows = []
    for token, s in run.stats.items():
        for frame in s["frames"][1:]:
            att = np.array(frame["teacher_category_attention"])  # [CLS, r1..r4] x categories
            rows.append(dict(token=token, frame=frame["frame"], area=np.array(frame["category_area"]),
                             registers=att[1:].mean(0), per_register=att[1:], cls=att[0]))
    return rows


def figure_categories(run, out):
    folder = out / "03_register_attention_by_category"
    rows = category_table(run)
    by_scene = {}
    for r in rows:
        by_scene.setdefault(r["token"], []).append(r)
    scenes = list(by_scene.values())
    area = np.mean([r["area"] for r in rows], 0)
    registers = np.mean([r["registers"] for r in rows], 0)
    cls = np.mean([r["cls"] for r in rows], 0)
    per_register = np.mean([r["per_register"] for r in rows], 0)

    def ratio(items, key, c):
        flat = [r for scene in items for r in scene]
        return np.mean([r[key][c] for r in flat]) / max(np.mean([r["area"][c] for r in flat]), 1e-12)

    ci = {c: bootstrap(scenes, lambda s, c=c: ratio(s, "registers", c), n=1000) for c in range(len(CATEGORIES))}
    numbers = dict(area=area.tolist(), registers=registers.tolist(), cls=cls.tolist(),
                   enrichment=[float(registers[c] / area[c]) for c in range(len(CATEGORIES))],
                   enrichment_ci=[ci[c].tolist() for c in range(len(CATEGORIES))], n_scenes=len(scenes),
                   n_frames=len(rows), per_register=per_register.tolist())

    labels = [CATEGORY_LABELS[c] for c in CATEGORIES]
    x = np.arange(len(CATEGORIES))
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    width = .38
    ax.bar(x - width / 2 - .01, area * 100, width, color=AXIS, label="share of the image (area)")
    ax.bar(x + width / 2 + .01, registers * 100, width, color=SERIES[0], label="share of register attention")
    for i in range(len(CATEGORIES)):
        ax.text(x[i] - width / 2, area[i] * 100 + .8, f"{area[i] * 100:.1f}%", ha="center", fontsize=7, color=INK2)
        ax.text(x[i] + width / 2, registers[i] * 100 + .8, f"{registers[i] * 100:.1f}%", ha="center", fontsize=7,
                color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, color=INK)
    ax.set_ylim(0, max(area.max(), registers.max()) * 100 * 1.12)
    ax.set_ylabel("% (mean over future frames)")
    ax.set_title("Future frames: share of register attention vs share of the image", pad=20)
    ax.text(0, 1.015, f"EMA teacher, last layer, 4 registers averaged; {len(scenes)} navtest scenes × 8 logged future "
            "frames; objects = projected NAVSIM boxes", transform=ax.transAxes, fontsize=7, color=MUTED, va="bottom")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    save_chart(fig, folder / "panels/attention_vs_area")

    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    enrich = np.array(numbers["enrichment"])
    lo = np.array([ci[c][0] for c in range(len(CATEGORIES))])
    hi = np.array([ci[c][1] for c in range(len(CATEGORIES))])
    ax.bar(x, enrich, .55, color=SERIES[0])
    ax.errorbar(x, enrich, yerr=[enrich - lo, hi - enrich], fmt="none", ecolor=INK2, capsize=3, lw=1)
    for i in range(len(CATEGORIES)):
        ax.text(x[i], hi[i] + .03, f"{enrich[i]:.2f}×", ha="center", fontsize=8, color=INK)
    ax.axhline(1, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.text(-.45, 1.01, "= its share of the image", fontsize=7, color=MUTED, ha="left", va="bottom")
    ax.set_ylim(0, hi.max() + .2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, color=INK)
    ax.set_ylabel("attention share ÷ area share")
    ax.set_title(f"Per unit of image area, vehicles get {enrich[0]:.2f}× the register attention, other ground "
                 f"{enrich[3]:.2f}×", pad=20)
    ax.text(0, 1.015, "> 1: looked at more than its size; bars: 95% CI over scenes", transform=ax.transAxes,
            fontsize=7, color=MUTED, va="bottom")
    ax.grid(axis="x", visible=False)
    save_chart(fig, folder / "panels/enrichment_by_category")

    fig, ax = plt.subplots(figsize=(8.4, 3.9))
    series = [("register 1", per_register[0]), ("register 2", per_register[1]), ("register 3", per_register[2]),
              ("register 4", per_register[3]), ("CLS", cls)]
    width = .16
    for i, (name, values) in enumerate(series):
        ax.bar(x + (i - 2) * (width + .01), values / area, width, color=SERIES[i] if i < 4 else AXIS, label=name)
    ax.axhline(1, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, color=INK)
    ax.set_ylabel("attention share ÷ area share")
    per_enrich = per_register / area  # [4, categories]
    vehicle_reg = int(np.argmax(per_enrich[:, 0])) + 1
    ground_reg = int(np.argmax(per_enrich[:, CATEGORIES.index("ground")])) + 1
    ax.set_title(f"Per register: register {vehicle_reg} looks most at vehicles ({per_enrich[vehicle_reg - 1, 0]:.2f}×), "
                 f"register {ground_reg} most at the ground", pad=20)
    ax.text(0, 1.015, "the four slots the DiT predicts, plus CLS for reference; dashed: proportional to area",
            transform=ax.transAxes, fontsize=7, color=MUTED, va="bottom")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(.5, -.2), fontsize=7.5)
    save_chart(fig, folder / "panels/enrichment_by_register")

    # Per object: enrichment vs how close the object comes to the logged ego future.
    objects = []
    for token, s in run.stats.items():
        for frame in s["frames"][1:]:
            for o in frame["objects"]:
                if o["teacher_area"] * 576 < MIN_AREA_PATCHES or o["group"] == "static":
                    continue
                objects.append(dict(token=token, frame=frame["frame"], group=o["group"],
                                    enrich=o["teacher_attention_mean"] / o["teacher_area"],
                                    approach=o.get("closest_approach", np.inf), path=o.get("path_distance", np.inf)))
    numbers["objects"] = len(objects)
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    data, counts = [], []
    for lo_, hi_, label in RELEVANCE_BINS:
        values = [np.log2(o["enrich"]) for o in objects if lo_ <= o["path"] < hi_ and o["enrich"] > 0]
        data.append(values)
        counts.append(len(values))
    parts = ax.boxplot(data, widths=.5, patch_artist=True, showfliers=False, medianprops=dict(color=INK, lw=1.5),
                       whiskerprops=dict(color=AXIS), capprops=dict(color=AXIS))
    for patch in parts["boxes"]:
        patch.set(facecolor=SERIES[0], alpha=.55, edgecolor=SERIES[0])
    numbers["object_enrichment_by_path"] = {RELEVANCE_BINS[i][2]: (float(2 ** np.median(d)) if d else None, len(d))
                                            for i, d in enumerate(data)}
    for i, (d, n) in enumerate(zip(data, counts)):
        if d:
            ax.text(i + 1, np.percentile(d, 75) + .25, f"{2 ** np.median(d):.1f}×\nn={n}", ha="center", fontsize=7,
                    color=INK2)
    ax.axhline(0, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.set_xticks(range(1, len(RELEVANCE_BINS) + 1))
    ax.set_xticklabels([b[2] for b in RELEVANCE_BINS], color=INK)
    ax.set_xlabel(RELEVANCE_LABEL)
    ax.set_ylabel("log2(attention share ÷ area share)")
    on_path = numbers["object_enrichment_by_path"][RELEVANCE_BINS[0][2]][0]
    ax.set_title(f"Objects on the ego's path get {on_path:.1f}× their area share of register attention; "
                 "the rest ≈ 1×", pad=18)
    ax.text(0, 1.01, "one point per object and future frame (objects ≥ half a patch); boxes: quartiles",
            transform=ax.transAxes, fontsize=7.5, color=MUTED, va="bottom")
    ax.grid(axis="x", visible=False)
    save_chart(fig, folder / "panels/object_enrichment_by_relevance")

    fig, ax = plt.subplots(figsize=(7.0, 3.3))
    for i, (name, cond) in enumerate((("on the ego's path (< 1.5 m)", lambda o: o["path"] < 1.5),
                                      ("off the path (≥ 1.5 m)", lambda o: o["path"] >= 1.5))):
        medians, los, his = [], [], []
        for f in range(1, 9):
            values = [np.log2(o["enrich"]) for o in objects if o["frame"] == f and cond(o) and o["enrich"] > 0]
            medians.append(np.median(values) if values else np.nan)
            los.append(np.percentile(values, 25) if values else np.nan)
            his.append(np.percentile(values, 75) if values else np.nan)
        xs = np.arange(1, 9)
        ax.plot(xs, medians, color=SERIES[i], marker="o", markersize=6, label=name)
        ax.fill_between(xs, los, his, color=SERIES[i], alpha=.12, lw=0)
    ax.axhline(0, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.set_xticks(range(1, 9))
    ax.set_xticklabels(FRAME_TIMES, color=INK)
    ax.set_ylabel("log2 enrichment (median, IQR band)")
    ax.set_title("Per future frame: vehicles / pedestrians on vs off the ego's path")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    save_chart(fig, folder / "panels/object_enrichment_over_time")

    save_chart_grid(folder, ["attention_vs_area", "enrichment_by_category", "enrichment_by_register",
                             "object_enrichment_by_relevance", "object_enrichment_over_time"],
                    folder / "montage/montage.png", "What the future-frame registers (the training targets) look at",
                    cols=3)
    return numbers


def figure_occlusion_stats(run, out):
    folder = out / "04_future_occlusion"
    frames, objects = [], []
    for token, s in run.stats.items():
        relevance = {}
        for frame in s["frames"]:
            for o in frame["objects"]:
                relevance[(frame["frame"], o["key"])] = o
        jobs = s["occlusion"]
        by = {}
        for j in jobs:
            by.setdefault((j["frame"], j["kind"], j["key"]), []).append(j)
        for f in range(1, 9):
            a, c = by.get((f, "all", None)), by.get((f, "all_control", None))
            if a and c:
                frames.append(dict(token=token, agents=np.array(a[0]["delta"]), control=np.array(c[0]["delta"]),
                                   area=a[0]["area"], control_area=c[0]["area"]))
        for (f, kind, key), js in by.items():
            if kind != "object" or (f, "object_control", key) not in by:
                continue
            o = relevance.get((f, key), {})
            objects.append(dict(token=token, frame=f, delta=np.array(js[0]["delta"]),
                                control=np.array(by[(f, "object_control", key)][0]["delta"]), area=js[0]["area"],
                                group=o.get("group", "?"), path=o.get("path_distance", np.inf)))
    numbers = dict(frames=len(frames), objects=len(objects))
    agents = np.array([r["agents"].mean() for r in frames])
    control = np.array([r["control"].mean() for r in frames])
    ratio = agents / np.maximum(control, 1e-12)
    numbers.update(agents_median=float(np.median(agents)), control_median=float(np.median(control)),
                   ratio_median=float(np.median(ratio)), agents_greater=float(np.mean(agents > control)),
                   area_median=float(np.median([r["area"] for r in frames])),
                   control_area_ratio_median=float(np.median([r["control_area"] / r["area"] for r in frames])))
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.scatter(control, agents, s=14, color=SERIES[0], alpha=.55, lw=0)
    lim = [min(control.min(), agents.min()) * .7, max(control.max(), agents.max()) * 1.4]
    ax.plot(lim, lim, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel("register change, equal-area background masked\n(1 − cos, mean of 4 registers)")
    ax.set_ylabel("register change, all agents masked")
    ax.set_title(f"Masking all agents: {numbers['ratio_median']:.0f}× the change of equal-area background")
    ax.text(.97, .03, f"median ratio {numbers['ratio_median']:.1f}×\nagents > background in "
            f"{100 * numbers['agents_greater']:.0f}% of {len(frames)} frames", transform=ax.transAxes, fontsize=8,
            color=INK2, va="bottom", ha="right", bbox=dict(boxstyle="round,pad=.3", fc=SURFACE, ec=GRIDLINE))
    save_chart(fig, folder / "panels/all_agents_vs_background")

    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    data, labels = [], []
    for lo_, hi_, label in RELEVANCE_BINS:
        values = [np.log2(o["delta"].mean() / max(o["control"].mean(), 1e-12)) for o in objects
                  if lo_ <= o["path"] < hi_ and o["group"] != "static"]
        data.append(values)
        labels.append(label)
    parts = ax.boxplot(data, widths=.5, patch_artist=True, showfliers=False, medianprops=dict(color=INK, lw=1.5),
                       whiskerprops=dict(color=AXIS), capprops=dict(color=AXIS))
    for patch in parts["boxes"]:
        patch.set(facecolor=SERIES[0], alpha=.55, edgecolor=SERIES[0])
    for i, d in enumerate(data):
        if d:
            ax.text(i + 1, np.percentile(d, 75) + .3, f"{2 ** np.median(d):.1f}×\nn={len(d)}", ha="center",
                    fontsize=7, color=INK2)
    numbers["object_ratio_by_path"] = {labels[i]: (float(2 ** np.median(d)) if d else None,
                                                   len(d), float(np.mean(np.array(d) > 0)) if d else None)
                                       for i, d in enumerate(data)}
    ax.axhline(0, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, color=INK)
    ax.set_xlabel(RELEVANCE_LABEL)
    ax.set_ylabel("log2(change, object masked ÷\nchange, same shape on background)")
    first = numbers["object_ratio_by_path"][labels[0]]
    ax.set_title(f"Masking one vehicle / pedestrian on the ego's path changes the targets {first[0]:.0f}× more "
                 "than the same shape of background", pad=18)
    ax.text(0, 1.01, "one point per object and future frame (vehicles, pedestrians, bicycles); boxes: quartiles; "
            "numbers: median ratio and count", transform=ax.transAxes, fontsize=7.5, color=MUTED, va="bottom")
    ax.grid(axis="x", visible=False)
    save_chart(fig, folder / "panels/single_object_vs_background")

    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    obj_area = np.array([o["area"] for o in objects])
    ax.scatter(obj_area, [o["control"].mean() for o in objects], s=10, color=SERIES[1], alpha=.45, lw=0,
               label="same shape moved onto background")
    ax.scatter(obj_area, [o["delta"].mean() for o in objects], s=10, color=SERIES[0], alpha=.55, lw=0,
               label="object masked")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("masked area (fraction of the teacher input)")
    ax.set_ylabel("register change (1 − cos)")
    ax.set_title("Register change vs masked area (single objects)")
    ax.legend(loc="upper left")
    save_chart(fig, folder / "panels/change_vs_area")

    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    per_register = [np.log2(np.array([r["agents"][i] for r in frames]) /
                            np.maximum(np.array([r["control"][i] for r in frames]), 1e-12)) for i in range(4)]
    medians = [float(np.median(v)) for v in per_register]
    cis = [bootstrap(v, lambda s: np.median(s), n=1000) for v in per_register]
    ax.bar(range(4), [2 ** m for m in medians], .55, color=[SERIES[i] for i in range(4)])
    ax.errorbar(range(4), [2 ** m for m in medians], yerr=[[2 ** m - 2 ** c[0] for m, c in zip(medians, cis)],
                                                          [2 ** c[1] - 2 ** m for m, c in zip(medians, cis)]],
                fmt="none", ecolor=INK2, capsize=3, lw=1)
    for i, m in enumerate(medians):
        ax.text(i, 2 ** cis[i][1] + .15, f"{2 ** m:.1f}×", ha="center", fontsize=8, color=INK)
    ax.set_ylim(0, max(2 ** c[1] for c in cis) + .9)
    ax.axhline(1, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"register {i + 1}" for i in range(4)], color=INK)
    ax.set_ylabel("median ratio agents ÷ background")
    ax.set_title("Per register: agents masked ÷ background masked")
    ax.grid(axis="x", visible=False)
    numbers["per_register_ratio"] = [2 ** m for m in medians]
    save_chart(fig, folder / "panels/per_register_ratio")

    save_chart_grid(folder, ["all_agents_vs_background", "single_object_vs_background", "per_register_ratio",
                             "change_vs_area"], folder / "montage/statistics.png",
                    "Occlusion: the target registers change when the agents are hidden, much less for background",
                    cols=2)
    return numbers


def dit_samples(run):
    """Per (scene, future frame f, object visible in the current frame and in frame f): the target registers'
    attention on it (frame f) and the DiT's attention on its current-frame patches, per block and head, plus the same
    mass under the scene-agnostic prior (mean group map of all OTHER scenes)."""
    samples = []
    for token, s in run.stats.items():
        arrays = run.arrays(token)
        if "object_cov" not in arrays.files or not len(arrays["object_keys"]):
            continue
        mass = arrays["head_object_mass"].astype(np.float32)  # [L, H, 9, n]
        cov = arrays["object_cov"].astype(np.float32)          # [n, N]
        total = run.prior_sum @ cov.T                          # [L, H, 9, n]
        if token in run.prior_tokens:
            prior_mass = (total - mass) / (run.prior_count - 1)
        else:
            prior_mass = total / run.prior_count
        current = {o["track"]: o for o in s["frames"][0]["objects"]}
        for frame in s["frames"][1:]:
            f = frame["frame"]
            linked = [o for o in frame["objects"] if o["track"] in current
                      and current[o["track"]]["student_area"] * cov.shape[1] >= MIN_AREA_PATCHES]
            if not linked:
                continue
            best = max(linked, key=lambda o: o["teacher_attention_mean"])
            for o in linked:
                c = current[o["track"]]
                i = c["dit_object_index"]
                samples.append(dict(
                    token=token, frame=f, focus=o is best, group=o["group"], track=o["track"],
                    example=bool(s.get("example")), target_share=o["teacher_attention_mean"],
                    target_area=o["teacher_area"], area=c["student_area"], registers=mass[:, :, f, i],
                    actions=mass[:, :, 0, i], all_frames=mass[:, :, 1:, i], prior=prior_mass[:, :, f, i],
                    prior_actions=prior_mass[:, :, 0, i], prior_all=prior_mass[:, :, 1:, i]))
    return samples


def pooled(samples, num, den, n_boot=1000, seed=0):
    """log2(sum num / sum den) over samples - a ratio of means, so a map that is concentrated but unrelated to the
    objects is not pushed below 1 the way an average of per-object log ratios is (Jensen) - with a 95% CI from
    resampling scenes. num, den: sample -> array of one common shape."""
    by_scene = {}
    for s in samples:
        n, d = np.asarray(num(s), np.float64), np.asarray(den(s), np.float64)
        d = np.broadcast_to(d, n.shape)
        a, b = by_scene.get(s["token"], (0., 0.))
        by_scene[s["token"]] = (a + n, b + d)
    nums = np.stack([v[0] for v in by_scene.values()])
    dens = np.stack([v[1] for v in by_scene.values()])
    estimate = np.log2(np.maximum(nums.sum(0), 1e-30) / np.maximum(dens.sum(0), 1e-30))
    if not n_boot:
        return estimate, None, None
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(len(nums), size=len(nums))
        boots.append(np.log2(np.maximum(nums[idx].sum(0), 1e-30) / np.maximum(dens[idx].sum(0), 1e-30)))
    lo, hi = np.percentile(np.stack(boots), [2.5, 97.5], axis=0)
    return estimate, lo, hi


def block_ranges(blocks):
    """[4, 5, 6, 12, 26, 27] -> '4–6, 12, 26–27'."""
    parts, start = [], None
    for i, b in enumerate(blocks):
        if start is None:
            start = b
        if i == len(blocks) - 1 or blocks[i + 1] != b + 1:
            parts.append(f"{start}–{b}" if b != start else f"{b}")
            start = None
    return ", ".join(parts)


def log2ratio(a, b):
    return np.log2(np.maximum(a, 1e-12) / np.maximum(b, 1e-12))


def spearman_ci(samples, x, y, n_boot=1000, seed=0):
    """Spearman correlation over samples and its 95% CI from resampling scenes."""
    xs = np.array([x(s) for s in samples])
    ys = np.array([y(s) for s in samples])
    rho = spearman(xs, ys)
    tokens = sorted({s["token"] for s in samples})
    index = {t: np.array([i for i, s in enumerate(samples) if s["token"] == t]) for t in tokens}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = np.concatenate([index[tokens[i]] for i in rng.integers(len(tokens), size=len(tokens))])
        boots.append(spearman(xs[pick], ys[pick]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(rho), float(lo), float(hi)


def figure_dit_enrichment(run, out):
    folder = out / "08_dit_object_enrichment"
    samples = dit_samples(run)
    numbers = dict(samples=len(samples), focus=sum(s["focus"] for s in samples),
                   scenes=len({s["token"] for s in samples}))
    if not samples:
        return numbers, {}
    blocks = samples[0]["registers"].shape[0]
    xs = np.arange(1, blocks + 1)
    focus = [s for s in samples if s["focus"]]
    others = [s for s in samples if not s["focus"]]
    area = lambda s: s["area"]

    # (a) Per block, heads averaged: attention on the focus object's current-frame patches relative to the token
    # group's own scene-agnostic map (its average over the other scenes), i.e. above what position alone predicts.
    lines = [("focus object · register tokens of frame f", focus, lambda s: s["registers"].mean(1),
              lambda s: s["prior"].mean(1), SERIES[0], "-"),
             ("focus object · the 8 action tokens", focus, lambda s: s["actions"].mean(1),
              lambda s: s["prior_actions"].mean(1), SERIES[1], "-"),
             ("other linked objects · register tokens of frame f", others, lambda s: s["registers"].mean(1),
              lambda s: s["prior"].mean(1), SERIES[0], (0, (3, 2)))]
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    curves = {}
    for label, group, getter, reference, color, ls in lines:
        mean, lo, hi = pooled(group, getter, reference)
        ax.plot(xs, mean, color=color, ls=ls, label=label)
        ax.fill_between(xs, lo, hi, color=color, alpha=.12, lw=0)
        curves[label] = dict(mean=mean.tolist(), lo=lo.tolist(), hi=hi.tolist())
    ax.axhline(0, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.text(blocks, .03, "= what position alone predicts ", fontsize=7, color=MUTED, ha="right", va="bottom")
    ax.set_xlim(1, blocks)
    ax.set_xlabel("Action-DiT block")
    ax.set_ylabel("log2(Σ attention on the object's patches\n÷ Σ same, under the scene-agnostic map)")
    above = [b + 1 for b in range(blocks) if curves[lines[0][0]]["lo"][b] > 0]
    ax.set_title("Register tokens on the target's object, relative to what position predicts: above it (95% CI) in "
                 f"blocks {block_ranges(above) or 'none'}", pad=22)
    numbers["blocks_above_prior"] = above
    ax.text(0, 1.015, "focus object = what the target registers of future frame f look at most, found in the current "
            f"frame by its track · {numbers['scenes']} scenes, {len(focus)} (scene, frame) pairs · heads averaged; "
            "band: 95% CI over scenes", transform=ax.transAxes, fontsize=7, color=MUTED, va="bottom")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2, fontsize=7.5)
    save_chart(fig, folder / "panels/enrichment_vs_prior_by_block")
    numbers["curves_vs_prior"] = curves

    lines = [("focus object · register tokens of frame f", focus, lambda s: s["registers"].mean(1), SERIES[0], "-"),
             ("focus object · the 8 action tokens", focus, lambda s: s["actions"].mean(1), SERIES[1], "-"),
             ("focus object · scene-agnostic map of the register tokens", focus, lambda s: s["prior"].mean(1),
              SERIES[2], "-"),
             ("other linked objects · register tokens of frame f", others, lambda s: s["registers"].mean(1),
              SERIES[0], (0, (3, 2)))]
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    curves = {}
    for label, group, getter, color, ls in lines:
        mean, lo, hi = pooled(group, getter, area)
        ax.plot(xs, mean, color=color, ls=ls, label=label)
        ax.fill_between(xs, lo, hi, color=color, alpha=.12, lw=0)
        curves[label] = dict(mean=mean.tolist(), lo=lo.tolist(), hi=hi.tolist())
    ax.axhline(0, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.set_xlim(1, blocks)
    ax.set_xlabel("Action-DiT block")
    ax.set_ylabel("log2(attention share ÷ area share)\non the object's current-frame patches")
    ax.set_title("Same, relative to the object's area instead of the position prior", pad=22)
    ax.text(0, 1.015, "the green line is what a fixed (scene-agnostic) map would give; heads averaged; band: 95% CI over "
            "scenes", transform=ax.transAxes, fontsize=7, color=MUTED, va="bottom")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2, fontsize=7.5)
    save_chart(fig, folder / "panels/enrichment_vs_area_by_block")
    numbers["curves_vs_area"] = curves

    # (b) Per block: which kinds of current-frame content the register / action tokens read (pooled over scenes).
    cat_rows = []
    for token, st in run.stats.items():
        mass = run.arrays(token)["head_category_mass"].astype(np.float64).mean(1)  # [L, 9, 5] heads averaged
        cat_rows.append(dict(token=token, registers=mass[:, 1:].mean(1), actions=mass[:, 0],
                             area=np.array(st["frames"][0]["student_category_area"])))
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), sharey=True)
    category_numbers = {}
    for ax, key, title in ((axes[0], "registers", "32 register tokens"), (axes[1], "actions", "8 action tokens")):
        for c, name in enumerate(CATEGORIES):
            mean, lo, hi = pooled(cat_rows, lambda r: r[key][:, c], lambda r: r["area"][c], n_boot=400)
            ax.plot(xs, mean, color=SERIES[c], label=CATEGORY_LABELS[name].replace("\n", " "))
            ax.fill_between(xs, lo, hi, color=SERIES[c], alpha=.1, lw=0)
            category_numbers[f"{key}/{name}"] = mean.tolist()
        ax.axhline(0, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.set_xlim(1, blocks)
        ax.set_xlabel("Action-DiT block")
        ax.set_title(title, fontsize=9.5)
    axes[0].set_ylabel("log2(attention share ÷ area share)")
    axes[1].legend(loc="upper left", fontsize=7, bbox_to_anchor=(1.01, 1))
    fig.suptitle("What the DiT reads in the current frame, by content (heads averaged, pooled over scenes)", x=.02,
                 ha="left", fontsize=10.5, fontweight="bold", color=INK, y=1.02)
    save_chart(fig, folder / "panels/category_enrichment_by_block")
    numbers["category_curves"] = category_numbers

    # (c) Block x head: register attention on the focus object relative to the prior. Heads are SELECTED on half A
    # of the scenes (example scenes excluded) and REPORTED on half B.
    half_a = [s for s in focus if scene_split(s["token"]) == 0 and not s["example"]]
    half_b = [s for s in focus if scene_split(s["token"]) == 1]
    split_a = pooled(half_a, lambda s: s["registers"], lambda s: s["prior"], n_boot=0)[0]  # [L, H]
    split_b = pooled(half_b, lambda s: s["registers"], lambda s: s["prior"], n_boot=0)[0]
    order = np.dstack(np.unravel_index(np.argsort(-split_a, axis=None), split_a.shape))[0]
    top = [tuple(map(int, p)) for p in order[:6]]
    numbers["half_scenes"] = [len({s["token"] for s in half_a}), len({s["token"] for s in half_b})]
    top_rows = []
    for b, h in top:
        est, lo, hi = pooled(half_b, lambda s: s["registers"][b, h], lambda s: s["prior"][b, h], n_boot=1000)
        act = pooled(half_b, lambda s: s["actions"][b, h], lambda s: s["prior_actions"][b, h], n_boot=0)[0]
        top_rows.append(dict(block=b + 1, head=h, split_a=float(split_a[b, h]), split_b=float(est),
                             split_b_ci=[float(lo), float(hi)], split_b_actions=float(act)))
    numbers["top_heads"] = top_rows
    numbers["split_corr"] = float(np.corrcoef(split_a.ravel(), split_b.ravel())[0, 1])
    vmax = float(np.percentile(np.abs(np.concatenate([split_a.ravel(), split_b.ravel()])), 99.5))
    for name, matrix, note in (("block_head_selection_half", split_a, "selection half A"),
                               ("block_head_heldout_half", split_b, "held-out half B (cells chosen on A)")):
        fig, ax = plt.subplots(figsize=(8.0, 6.6))
        im = ax.imshow(matrix, cmap=DIVERGING, vmin=-vmax, vmax=vmax, aspect="auto", interpolation="nearest")
        for b, h in top:
            ax.add_patch(plt.Rectangle((h - .5, b - .5), 1, 1, fill=False, ec=INK, lw=1.4))
        ax.set_xticks(range(matrix.shape[1]))
        ax.set_xticklabels([str(i) for i in range(matrix.shape[1])], fontsize=7)
        ax.set_yticks(range(blocks))
        ax.set_yticklabels([str(i + 1) for i in range(blocks)], fontsize=7)
        ax.set_xlabel("head")
        ax.set_ylabel("block")
        ax.grid(False)
        cbar = fig.colorbar(im, ax=ax, fraction=.035, pad=.02)
        cbar.set_label("log2(Σ register attention on focus objects ÷ Σ prior)", color=INK2)
        cbar.outline.set_visible(False)
        ax.set_title(f"Per head: register tokens of frame f on its focus object — {note}", pad=22)
        ax.text(0, 1.015, f"scenes split by token hash ({numbers['half_scenes'][0]} / {numbers['half_scenes'][1]}); "
                f"black boxes: top 6 on A; correlation of the two maps r = {numbers['split_corr']:.2f}",
                transform=ax.transAxes, fontsize=7.5, color=MUTED, va="bottom")
        save_chart(fig, folder / f"panels/{name}")

    block_a = pooled(half_a, lambda s: s["registers"].mean(1), lambda s: s["prior"].mean(1), n_boot=0)[0]
    best_block = int(np.argmax(block_a))
    best_head = top[0]
    est, lo, hi = pooled(half_b, lambda s: s["registers"][best_block].mean(), lambda s: s["prior"][best_block].mean())
    numbers["best_block"] = best_block + 1
    numbers["best_block_split_b"] = [float(est), float(lo), float(hi)]
    numbers["best_head"] = dict(block=best_head[0] + 1, head=best_head[1])

    # (d) Held-out half, all linked objects: target enrichment on an object (future frame f) vs the DiT's enrichment
    # on the same object now. Controls: the 8 action tokens and the scene-agnostic prior map, same block / head.
    held = [s for s in samples if scene_split(s["token"]) == 1]
    target_x = lambda s: log2ratio(s["target_share"], s["target_area"])
    readers = {
        f"block {best_block + 1}, heads avg": (lambda s: s["registers"][best_block].mean(),
                                               lambda s: s["actions"][best_block].mean(),
                                               lambda s: s["prior"][best_block].mean()),
        f"block {best_head[0] + 1}, head {best_head[1]}": (lambda s: s["registers"][best_head],
                                                          lambda s: s["actions"][best_head],
                                                          lambda s: s["prior"][best_head]),
        "all 30 blocks, heads avg": (lambda s: s["registers"].mean(), lambda s: s["actions"].mean(),
                                     lambda s: s["prior"].mean()),
    }
    correlations = {}
    for label, (reg, act, pri) in readers.items():
        correlations[label] = {
            "register tokens of frame f": spearman_ci(held, target_x, lambda s, g=reg: log2ratio(g(s), s["area"])),
            "8 action tokens": spearman_ci(held, target_x, lambda s, g=act: log2ratio(g(s), s["area"])),
            "scene-agnostic prior map": spearman_ci(held, target_x, lambda s, g=pri: log2ratio(g(s), s["area"])),
            "object area (current frame)": spearman_ci(held, target_x, lambda s: np.log2(max(s["area"], 1e-12))),
        }
    numbers["correlations_heldout"] = correlations
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.1))
    for ax, (label, (reg, _, _)) in zip(axes, list(readers.items())[:2]):
        x = np.array([target_x(s) for s in held])
        y = np.array([log2ratio(reg(s), s["area"]) for s in held])
        ax.scatter(x, y, s=9, color=SERIES[0], alpha=.35, lw=0)
        ax.axhline(0, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.axvline(0, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.set_xlabel("target registers: log2 enrichment on the object\nin future frame f")
        ax.set_ylabel("DiT register tokens of frame f:\nlog2 enrichment on the object now")
        ax.set_title(label, fontsize=9.5)
        rho = correlations[label]["register tokens of frame f"]
        ax.text(.03, .97, f"Spearman ρ = {rho[0]:.2f} [{rho[1]:.2f}, {rho[2]:.2f}]\nn = {len(held)} (object, frame) "
                "pairs", transform=ax.transAxes, fontsize=8, color=INK2, va="top")
    fig.suptitle("Held-out scenes: target attention on an object vs DiT attention on the same object now",
                 x=.02, ha="left", fontsize=10.5, fontweight="bold", color=INK, y=1.03)
    save_chart(fig, folder / "panels/target_vs_dit_heldout")

    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    kinds = list(next(iter(correlations.values())))
    width = .8 / len(kinds)
    for k, kind in enumerate(kinds):
        values = [correlations[label][kind] for label in readers]
        pos = np.arange(len(readers)) + (k - (len(kinds) - 1) / 2) * width
        ax.bar(pos, [v[0] for v in values], width * .92, color=SERIES[k] if k < 3 else AXIS, label=kind)
        ax.errorbar(pos, [v[0] for v in values], yerr=[[v[0] - v[1] for v in values], [v[2] - v[0] for v in values]],
                    fmt="none", ecolor=INK2, capsize=2.5, lw=1)
        for x_, v in zip(pos, values):
            ax.text(x_, max(v[2], 0) + .02, f"{v[0]:.2f}", ha="center", fontsize=7, color=INK2)
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_xticks(range(len(readers)))
    ax.set_xticklabels(list(readers), color=INK)
    ax.set_ylabel("Spearman ρ with the target's\nenrichment on the object")
    ax.set_title("Held-out scenes: is the correspondence specific to the register tokens?", pad=22)
    ax.text(0, 1.015, "each bar: ρ between the target's enrichment on an object (future frame f) and the reader's "
            "enrichment on the same object in the current frame; 95% CI over scenes", transform=ax.transAxes,
            fontsize=7, color=MUTED, va="bottom")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=4, fontsize=7.5)
    save_chart(fig, folder / "panels/correlation_controls")

    # (f) Size-matched, held-out half: the focus object vs other linked objects of the same size, best block.
    bins = [(1, 6), (6, 15), (15, 40), (40, 100), (100, 100000)]
    bin_labels = ["1–6", "6–15", "15–40", "40–100", "≥ 100"]
    groups = [("focus object · register tokens", True, "registers", "prior", SERIES[0]),
              ("focus object · action tokens", True, "actions", "prior_actions", SERIES[1]),
              ("other objects · register tokens", False, "registers", "prior", SERIES[2])]
    size_numbers = {}
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    width = .26
    for g, (label, is_focus, key, ref, color) in enumerate(groups):
        values = []
        for (lo_p, hi_p) in bins:
            sel = [s for s in held if s["focus"] == is_focus and lo_p <= s["area"] * N_STUDENT < hi_p]
            if len(sel) < 5 or len({s["token"] for s in sel}) < 3:
                values.append((np.nan, np.nan, np.nan, len(sel)))
                continue
            est, lo, hi = pooled(sel, lambda s, k=key: s[k][best_block].mean(),
                                 lambda s, r=ref: s[r][best_block].mean(), n_boot=500)
            values.append((float(est), float(lo), float(hi), len(sel)))
        size_numbers[label] = values
        pos = np.arange(len(bins)) + (g - 1) * width
        est = np.array([v[0] for v in values])
        ax.bar(pos, est, width * .92, color=color, label=label)
        ax.errorbar(pos, est, yerr=[est - np.array([v[1] for v in values]), np.array([v[2] for v in values]) - est],
                    fmt="none", ecolor=INK2, capsize=2.5, lw=1)
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels(bin_labels, color=INK)
    ax.set_xlabel("object size in the current frame (patch tokens covered)")
    ax.set_ylabel(f"block {best_block + 1}: log2(Σ attention ÷ Σ prior)")
    ax.set_title("At equal size, the target's object gets more register attention than other objects", pad=22)
    ax.text(0, 1.015, f"held-out half B; block {best_block + 1} (chosen on half A), heads averaged; "
            "bars: 95% CI over scenes", transform=ax.transAxes, fontsize=7, color=MUTED, va="bottom")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=3, fontsize=7.5)
    save_chart(fig, folder / "panels/size_matched_attention")
    numbers["size_matched_attention"] = dict(bins=bin_labels, groups=size_numbers, block=best_block + 1)

    # (e) Time: focus object of frame f, read by the register tokens of frame f'.
    matrix = np.full((8, 8), np.nan)
    for f in range(1, 9):
        group = [s for s in focus if s["frame"] == f]
        if group:
            matrix[f - 1] = pooled(group, lambda s: s["all_frames"][best_block].mean(0),
                                   lambda s: s["prior_all"][best_block].mean(0), n_boot=0)[0]
    numbers["frame_specificity_diag_minus_off"] = float(np.nanmean(np.diag(matrix))
                                                        - np.nanmean(matrix[~np.eye(8, dtype=bool)]))
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    vmax_f = max(float(np.nanmax(np.abs(matrix))), 1e-3)
    im = ax.imshow(matrix, cmap=DIVERGING, vmin=-vmax_f, vmax=vmax_f, interpolation="nearest")
    for i in range(8):
        for j in range(8):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color=INK if abs(matrix[i, j]) < .6 * vmax_f else "white")
    ax.set_xticks(range(8))
    ax.set_xticklabels(FRAME_TIMES, rotation=45, fontsize=7)
    ax.set_yticks(range(8))
    ax.set_yticklabels(FRAME_TIMES, fontsize=7)
    ax.set_xlabel("DiT register tokens of future frame f′")
    ax.set_ylabel("focus object of future frame f")
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, fraction=.04, pad=.02)
    cbar.outline.set_visible(False)
    cbar.set_label("log2(Σ attention ÷ Σ prior)", color=INK2)
    ax.set_title(f"Frame-specific? block {best_block + 1}, heads averaged", pad=22)
    ax.text(0, 1.015, f"diagonal − off-diagonal = {numbers['frame_specificity_diag_minus_off']:+.3f}",
            transform=ax.transAxes, fontsize=7.5, color=MUTED, va="bottom")
    save_chart(fig, folder / "panels/frame_specificity")

    save_chart_grid(folder, ["enrichment_vs_prior_by_block", "size_matched_attention", "block_head_heldout_half",
                             "correlation_controls", "frame_specificity", "category_enrichment_by_block"],
                    folder / "montage/montage.png", "Action-DiT: what its register tokens read in the current frame",
                    cols=2)
    return numbers, dict(best_block=best_block, top_heads=top)


def spearman(x, y):
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def figure_removal_stats(run, out):
    folder = out / "09_dit_patch_removal"
    rows = []
    for token, s in run.stats.items():
        jobs = {}
        for j in s["removal"]:
            jobs.setdefault(j["kind"], []).append(j)
        rows.append(dict(token=token, jobs=jobs))

    def delta(job):
        return float(np.mean(job["delta_registers"]))

    def by_frame(job):
        return np.mean(job["delta_registers"], 1)

    pairs = {}
    for name in ("focus", "other", "all"):
        pts = []
        for r in rows:
            j, c = r["jobs"].get(name), r["jobs"].get(name + "_control")
            if j and c:
                pts.append(dict(token=r["token"], obj=delta(j[0]), ctrl=float(np.mean([delta(x) for x in c])),
                                obj_frames=by_frame(j[0]), ctrl_frames=np.mean([by_frame(x) for x in c], 0),
                                traj=j[0]["delta_trajectory_m"], ctrl_traj=float(np.mean([x["delta_trajectory_m"] for x in c])),
                                patches=j[0]["patches"], ctrl_patches=float(np.mean([x["patches"] for x in c]))))
        pairs[name] = pts
    numbers = {}
    for name, pts in pairs.items():
        if not pts:
            continue
        ratio = np.array([p["obj"] / max(p["ctrl"], 1e-15) for p in pts])
        numbers[name] = dict(n=len(pts), ratio_median=float(np.median(ratio)), greater=float(np.mean(ratio > 1)),
                             obj_median=float(np.median([p["obj"] for p in pts])),
                             ctrl_median=float(np.median([p["ctrl"] for p in pts])),
                             traj_median=float(np.median([p["traj"] for p in pts])),
                             ctrl_traj_median=float(np.median([p["ctrl_traj"] for p in pts])),
                             patches_median=float(np.median([p["patches"] for p in pts])))
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.6), gridspec_kw=dict(wspace=.42))
    titles = {"focus": "object the target looks at most", "other": "another object in the future frames",
              "all": "all annotated objects"}
    for ax, name in zip(axes, ("focus", "other", "all")):
        pts = pairs.get(name, [])
        if not pts:
            ax.set_axis_off()
            continue
        x = np.array([p["ctrl"] for p in pts])
        y = np.array([p["obj"] for p in pts])
        ax.scatter(x, y, s=14, color=SERIES[0], alpha=.55, lw=0)
        lim = [max(min(x.min(), y.min()) * .7, 1e-9), max(x.max(), y.max()) * 1.4]
        ax.plot(lim, lim, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal")
        ax.set_xlabel("same number of background patches removed")
        ax.set_ylabel("object's patches removed")
        ax.set_title(titles[name], fontsize=9.5)
        n = numbers[name]
        ax.text(.97, .03, f"median ratio {n['ratio_median']:.1f}×\nobject > background in {100 * n['greater']:.0f}%"
                f"\nn = {n['n']} scenes", transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom", ha="right",
                bbox=dict(boxstyle="round,pad=.3", fc=SURFACE, ec=GRIDLINE))
    fig.suptitle("Removing current-frame patch tokens from the DiT: change of the predicted future registers "
                 "(1 − cos, mean over the 32 tokens)", x=.02, ha="left", fontsize=10.5, fontweight="bold", color=INK,
                 y=1.02)
    save_chart(fig, folder / "panels/removal_object_vs_background")

    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    pts = pairs.get("focus", [])
    if pts:
        for i, (label, key) in enumerate((("focus object removed", "obj_frames"),
                                          ("same number of background patches removed", "ctrl_frames"))):
            values = np.stack([p[key] for p in pts])
            ax.plot(range(1, 9), np.median(values, 0), color=SERIES[i], marker="o", markersize=6, label=label)
            ax.fill_between(range(1, 9), np.percentile(values, 25, 0), np.percentile(values, 75, 0), color=SERIES[i],
                            alpha=.12, lw=0)
        ax.set_yscale("log")
    ax.set_xticks(range(1, 9))
    ax.set_xticklabels(FRAME_TIMES, color=INK)
    ax.set_ylabel("change of that frame's predicted\nregisters (median, IQR band)")
    ax.set_title("Removing the focus object changes the registers of every future frame")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    save_chart(fig, folder / "panels/removal_by_future_frame")

    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    data = [[p["traj"] for p in pairs.get("focus", [])], [p["ctrl_traj"] for p in pairs.get("focus", [])]]
    parts = ax.boxplot(data, widths=.5, patch_artist=True, showfliers=False, medianprops=dict(color=INK, lw=1.5),
                       whiskerprops=dict(color=AXIS), capprops=dict(color=AXIS))
    for patch, color in zip(parts["boxes"], SERIES):
        patch.set(facecolor=color, alpha=.55, edgecolor=color)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["focus object removed", "background removed"], color=INK)
    ax.set_ylabel("mean change of the selected\ntrajectory (m)")
    ax.set_title("Effect on the selected trajectory")
    ax.grid(axis="x", visible=False)
    save_chart(fig, folder / "panels/removal_trajectory")

    # Size-matched: the focus object vs another linked object with the same number of removed patches.
    bins = [(2, 6), (6, 15), (15, 40), (40, 100), (100, 100000)]
    bin_labels = ["2–5", "6–14", "15–39", "40–99", "≥ 100"]
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    size_numbers = {}
    for g, (name, label) in enumerate((("focus", "the object the target looks at most"),
                                       ("other", "another object seen in the future frames"))):
        med, med_ctrl, counts = [], [], []
        for lo_p, hi_p in bins:
            sel = [p for p in pairs.get(name, []) if lo_p <= p["patches"] < hi_p]
            counts.append(len(sel))
            med.append(np.median([p["obj"] for p in sel]) if len(sel) >= 5 else np.nan)
            med_ctrl.append(np.median([p["ctrl"] for p in sel]) if len(sel) >= 5 else np.nan)
        size_numbers[name] = dict(median=med, control_median=med_ctrl, n=counts)
        offset = (g - .5) * .18
        xs = np.arange(len(bins)) + offset
        ax.plot(xs, med, color=SERIES[g], marker="o", markersize=8, lw=0, label=f"{label}: removed")
        ax.plot(xs, med_ctrl, color=SERIES[g], marker="o", markersize=8, lw=0, markerfacecolor=SURFACE,
                markeredgewidth=1.6, label=f"{label}: same number of background patches")
        for x_, a, b in zip(xs, med, med_ctrl):
            if np.isfinite(a) and np.isfinite(b):
                ax.plot([x_, x_], [a, b], color=SERIES[g], lw=1, alpha=.5)
    ax.set_yscale("log")
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels([f"{label}\nn = {a} / {b}" for label, a, b in
                        zip(bin_labels, size_numbers["focus"]["n"], size_numbers["other"]["n"])], color=INK)
    ax.set_xlabel("patch tokens removed (the object's patches, ≥ 30% covered); n = scenes (target's object / other)")
    ax.set_ylabel("change of the predicted registers\n(1 − cos, median)")
    ax.set_title("At equal size, removing the target's object matters far more than removing another object", pad=18)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2, fontsize=7.2)
    save_chart(fig, folder / "panels/size_matched_removal")
    numbers["size_matched"] = dict(bins=bin_labels, **size_numbers)

    save_chart_grid(folder, ["removal_object_vs_background", "size_matched_removal", "removal_by_future_frame",
                             "removal_trajectory"], folder / "montage/statistics.png",
                    "Causal check: what the predicted future registers depend on in the current frame", cols=2)
    return numbers


# ----------------------------------------------------------------------------- per example scene

def frame_label(f):
    return "now (t = 0)" if f == 0 else FRAME_TIMES[f - 1]


def frame_stem(f):
    return f"f{f}_t+{0.5 * f:.1f}s"


def polygons_of(heavy, frame):
    out = {}
    for key in heavy["polygon_keys"]:
        f, k = map(int, str(key).split("_"))
        if f == frame:
            out[k] = heavy[f"poly_{key}"].astype(np.float64)
    return out


def object_by_track(stats, frame, track):
    for o in stats["frames"][frame]["objects"]:
        if o["track"] == track:
            return o
    return None


def window_cells(values, rows, cols, window, stride):
    """Mean over the sliding windows covering each cell: values [n_r, n_c] -> [rows, cols]."""
    total = np.zeros((rows, cols))
    count = np.zeros((rows, cols))
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            total[i * stride:i * stride + window, j * stride:j * stride + window] += values[i, j]
            count[i * stride:i * stride + window, j * stride:j * stride + window] += 1
    return total / np.maximum(count, 1)


def render_example(job):
    run_path, out, token, index, info = job
    run = Run.__new__(Run)
    run.path = run_path
    stats = json.loads((run_path / "data/stats" / f"{token}.json").read_text())
    heavy = np.load(run_path / "data/examples" / f"{token}.npz")
    meta = json.loads((run_path / "data/scenes.json").read_text())
    arrays = np.load(run_path / "data/stats" / f"{token}.npz")
    images = heavy["images"]  # [9, H, W, 3]
    name = f"{index:02d}_{token}"
    teacher_grid = tuple(stats["grids"]["teacher"])
    student_grid = tuple(stats["grids"]["student"])
    header = f"A28 (navtest 94.04) · scene {token}"
    focus = focus_track(stats)
    focus_current = object_by_track(stats, 0, focus) if focus else None
    current_polys = polygons_of(heavy, 0)
    current_highlight = {focus_current["key"]} if focus_current else set()
    current_boxes = draw_polygons(images[0], current_polys, current_highlight)
    written = {}

    # ---- 02 register attention of the EMA teacher on the current frame and the 8 logged future frames
    folder = out / "02_future_register_attention"
    rows = [[] for _ in range(5)]
    for f in range(9):
        polys = polygons_of(heavy, f)
        objects = stats["frames"][f]["objects"]
        best = max(objects, key=lambda o: o["teacher_attention_mean"])["key"] if objects else None
        highlight = {best} if best is not None else set()
        maps = [("registers_mean", heavy["teacher_last"][f, 1:].mean(0), "4 registers (mean)")] + \
               [(f"register{r}", heavy["teacher_last"][f, r], f"register {r}") for r in range(1, 5)]
        for row, (stem, values, caption) in enumerate(maps):
            panel = draw_polygons(overlay(images[f], values, teacher_grid), polys, highlight)
            save_png(panel, folder / "panels" / name / f"{frame_stem(f)}_{stem}.png")
            rows[row].append((panel, frame_label(f) + (" (input, not a target)" if f == 0 else " · target")
                              if row == 0 else None))
    save_montage(rows, folder / "montage" / f"{name}.png",
                 f"{header} · EMA-teacher register attention: current frame and the 8 logged future frames",
                 "the registers of frames +0.5…+4.0 s are the training targets; last layer, heads averaged; white = "
                 "projected NAVSIM boxes, orange-red = the object the 4 registers attend to most in that frame",
                 row_titles=["4 registers\n(mean)", "register 1", "register 2", "register 3", "register 4"],
                 tile_px=500, colorbar_note="per map: 0 → its 99.5th percentile")

    # ---- 04 occlusion examples (sliding-window maps on the chosen frames)
    folder = out / "04_future_occlusion"
    window_frames = meta["window_frames"]
    rows = []
    window, stride = meta["teacher_window"]
    for f in window_frames:
        key = f"teacher_window_{f}"
        if key not in heavy.files:
            continue
        polys = polygons_of(heavy, f)
        cells = window_cells(heavy[key].mean(-1), teacher_grid[0], teacher_grid[1], window // TEACHER_PATCH_PX,
                             stride // TEACHER_PATCH_PX)
        sensitivity = draw_polygons(overlay(images[f], cells, teacher_grid), polys)
        attention = draw_polygons(overlay(images[f], heavy["teacher_last"][f, 1:].mean(0), teacher_grid), polys)
        original = draw_polygons(images[f], polys)
        stem = frame_stem(f)
        tiles = [(original, f"{frame_label(f)} · logged future frame + boxes"),
                 (attention, "register attention (mean of 4)"),
                 (sensitivity, "occlusion sensitivity: change of the 4 registers")]
        save_png(original, folder / "panels" / name / f"{stem}_frame_with_boxes.png")
        save_png(attention, folder / "panels" / name / f"{stem}_register_attention.png")
        save_png(sensitivity, folder / "panels" / name / f"{stem}_occlusion_sensitivity.png")
        for kind in ("all", "all_control"):
            mkey = f"occ_mask_{kind}_{f}"
            if mkey in heavy.files:
                mask = np.asarray(Image.fromarray(heavy[mkey].astype(np.uint8) * 255).resize(
                    (images[f].shape[1], images[f].shape[0]), Image.Resampling.NEAREST)) > 127
                masked = images[f].copy()
                masked[mask] = (124, 116, 104)
                label = "agents masked (teacher input)" if kind == "all" else "same area of background masked"
                save_png(masked, folder / "panels" / name / f"{stem}_{'agents_masked' if kind == 'all' else 'background_masked'}.png")
                tiles.append((masked, label))
        rows.append(tiles)
    if rows:
        save_montage(rows, folder / "montage" / f"{name}.png",
                     f"{header} · occluding parts of a future frame: how much do its target registers change?",
                     f"sliding {window}×{window} px grey patch on the 384×384 teacher input (stride {stride}); "
                     "per cell: mean change (1 − cos) over the windows covering it", tile_px=480,
                     colorbar_note="per map: 0 → its 99.5th percentile")

    # ---- 05 current frame: patch tokens vs registers
    folder = out / "05_current_frame_patch_vs_register"
    tokens = heavy["scene_tokens"].astype(np.float32)  # the 3024 tokens the DiT cross-attends to (after the neck)
    centered = tokens - tokens.mean(0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    pca = centered @ vt[:3].T
    lo_, hi_ = np.percentile(pca, 1, 0), np.percentile(pca, 99, 0)
    rgb = np.clip((pca - lo_) / np.maximum(hi_ - lo_, 1e-6), 0, 1).reshape(*student_grid, 3)
    r, c = cell_index(images[0].shape[0], images[0].shape[1], *student_grid)
    pca_image = (rgb[r][:, c] * 255 + .5).astype(np.uint8)
    blend = (pca_image.astype(np.float32) * .7 + images[0].astype(np.float32) * .3).astype(np.uint8)
    tiles = [(current_boxes, "current front camera + boxes"),
             (pca_image, "3024 patch tokens: first 3 PCA components"), (blend, "PCA over the photo")]
    save_png(current_boxes, folder / "panels" / name / "current_frame_with_boxes.png")
    save_png(pca_image, folder / "panels" / name / "patch_tokens_pca.png")
    save_png(blend, folder / "panels" / name / "patch_tokens_pca_over_photo.png")
    if focus_current is not None:
        keys = list(arrays["object_keys"])
        cov = arrays["object_cov"][keys.index(focus_current["key"])].astype(np.float32)
        # Cosine in the centred token space: removes the direction all tokens share (DINO features are anisotropic).
        anchor = (centered * cov[:, None]).sum(0) / max(cov.sum(), 1e-6)
        sim = (centered / np.linalg.norm(centered, axis=1, keepdims=True)) @ (anchor / np.linalg.norm(anchor))
        sim_image = draw_polygons(overlay(images[0], np.clip(sim, 0, None), student_grid), current_polys,
                                  current_highlight)
        save_png(sim_image, folder / "panels" / name / "patch_similarity_to_focus_object.png")
        tiles.append((sim_image, f"patch similarity to the {focus_current['name'].replace('_', ' ')} (orange-red)"))
    second = []
    for i, label in enumerate(["CLS", "register 1", "register 2", "register 3", "register 4"]):
        panel = draw_polygons(overlay(images[0], heavy["student_last"][i], student_grid), current_polys,
                              current_highlight)
        save_png(panel, folder / "panels" / name / f"{'cls' if i == 0 else f'register{i}'}_attention.png")
        second.append((panel, f"{label}: attention over the 3024 patches"))
    save_montage([tiles + [None] * (5 - len(tiles)), second], folder / "montage" / f"{name}.png",
                 f"{header} · current frame (A28 encoder, DINOv3-L + LoRA, last layer)",
                 "top: 3024 patch tokens keep a dense, located description (PCA colours; similarity to one object "
                 "lights up that object); bottom: CLS and the 4 registers are global summaries",
                 tile_px=560, colorbar_note="heat maps: 0 → 99.5th percentile of each map")

    # ---- 06 DiT attention by block (heads averaged) + top heads
    folder = out / "06_dit_register_attention_by_block"
    cross = heavy["cross"].astype(np.float32)  # [L, 40, N]
    actions = 8
    reg_rows, act_rows = [], []
    for b in range(cross.shape[0]):
        reg = draw_polygons(overlay(images[0], cross[b, actions:].mean(0), student_grid), current_polys, current_highlight)
        act = draw_polygons(overlay(images[0], cross[b, :actions].mean(0), student_grid), current_polys, current_highlight)
        save_png(reg, folder / "panels" / name / f"registers_block{b + 1:02d}.png")
        save_png(act, folder / "panels" / name / f"actions_block{b + 1:02d}.png")
        reg_rows.append((reg, f"block {b + 1}"))
        act_rows.append((act, f"block {b + 1}"))
    mean_reg = draw_polygons(overlay(images[0], cross[:, actions:].mean((0, 1)), student_grid), current_polys, current_highlight)
    mean_act = draw_polygons(overlay(images[0], cross[:, :actions].mean((0, 1)), student_grid), current_polys, current_highlight)
    save_png(mean_reg, folder / "panels" / name / "registers_30block_mean.png")
    save_png(mean_act, folder / "panels" / name / "actions_30block_mean.png")
    grid6 = lambda tiles: [tiles[i:i + 6] for i in range(0, len(tiles), 6)]
    save_montage(grid6(reg_rows), folder / "montage" / f"{name}_registers.png",
                 f"{header} · Action-DiT: the 32 future register tokens' cross-attention to the current frame, per block",
                 "selected proposal, last of 10 Euler steps, 24 heads averaged; orange-red = the object the future "
                 "targets attend to most", tile_px=480, colorbar_note="per map: 0 → its 99.5th percentile")
    save_montage(grid6(act_rows), folder / "montage" / f"{name}_actions.png",
                 f"{header} · Action-DiT: the 8 action tokens' cross-attention to the current frame, per block",
                 "selected proposal, last of 10 Euler steps, 24 heads averaged", tile_px=480,
                 colorbar_note="per map: 0 → its 99.5th percentile")
    head_maps = heavy["head_group_maps"].astype(np.float32)  # [L, H, 9, N]
    head_tiles = []
    for b, h in info.get("top_heads", [])[:6]:
        panel = draw_polygons(overlay(images[0], head_maps[b, h, 1:].mean(0), student_grid), current_polys,
                              current_highlight)
        save_png(panel, folder / "panels" / name / f"top_head_block{b + 1:02d}_head{h:02d}.png")
        head_tiles.append((panel, f"block {b + 1}, head {h}"))
    if head_tiles:
        save_montage([head_tiles[:3], head_tiles[3:]], folder / "montage" / f"{name}_top_heads.png",
                     f"{header} · the 6 heads whose register tokens look most at the target's object",
                     "heads chosen on other scenes (selection half A, examples excluded); 32 register tokens "
                     "averaged per head", tile_px=560,
                     colorbar_note="per map: 0 → its 99.5th percentile")

    # ---- 07 object correspondence: future target vs DiT attention on the same object now
    folder = out / "07_dit_object_correspondence"
    best_block = info.get("best_block")
    best_head = info.get("top_heads", [None])[0]
    if focus is not None and best_block is not None:
        cols = []
        for f in range(1, 9):
            fobj = object_by_track(stats, f, focus)
            if fobj is None:
                continue
            stem = frame_stem(f)
            future = draw_polygons(overlay(images[f], heavy["teacher_last"][f, 1:].mean(0), teacher_grid),
                                   polygons_of(heavy, f), {fobj["key"]})
            block_map = head_maps[best_block, :, f].mean(0)
            dit_block = draw_polygons(overlay(images[0], block_map, student_grid), current_polys, current_highlight)
            dit_head = draw_polygons(overlay(images[0], head_maps[best_head[0], best_head[1], f], student_grid),
                                     current_polys, current_highlight)
            dit_mean = draw_polygons(overlay(images[0], cross[:, actions + (f - 1) * 4:actions + f * 4].mean((0, 1)),
                                             student_grid), current_polys, current_highlight)
            save_png(future, folder / "panels" / name / f"{stem}_target_future_frame.png")
            save_png(dit_block, folder / "panels" / name / f"{stem}_dit_block{best_block + 1:02d}.png")
            save_png(dit_head, folder / "panels" / name / f"{stem}_dit_block{best_head[0] + 1:02d}_head{best_head[1]:02d}.png")
            save_png(dit_mean, folder / "panels" / name / f"{stem}_dit_30block_mean.png")
            share = fobj["teacher_attention_mean"] / max(fobj["teacher_area"], 1e-9)
            cols.append([(future, f"{FRAME_TIMES[f - 1]} · target: {share:.1f}× its area"), (dit_block, None),
                         (dit_head, None), (dit_mean, None)])
        if cols:
            rows = [[c[i] for c in cols] for i in range(4)]
            save_montage(rows, folder / "montage" / f"{name}.png",
                         f"{header} · the {focus_current['name'] if focus_current else 'object'} the targets look at "
                         "(orange-red) — future frames vs where the DiT's registers of that frame look now",
                         "row 1: target register attention on the logged future frame; rows 2–4: DiT register tokens "
                         "of the same future frame over the current frame", tile_px=440,
                         row_titles=["target\n(future frame)", f"DiT block {best_block + 1}\n(heads avg)",
                                     f"DiT block {best_head[0] + 1}\nhead {best_head[1]}", "DiT\n30-block mean"],
                         colorbar_note="per map: 0 → its 99.5th percentile")

    # ---- 09 DiT sensitivity: remove a 4x4 patch window from the cross-attention
    folder = out / "09_dit_patch_removal"
    window, stride = meta["dit_window"]
    reg_window = heavy["dit_window_registers"].astype(np.float64)  # [nr, nc, 8, 4]
    traj_window = heavy["dit_window_trajectory"].astype(np.float64)
    tiles = []
    for f in range(8):
        cells = window_cells(reg_window[:, :, f].mean(-1), *student_grid, window, stride)
        panel = draw_polygons(overlay(images[0], cells, student_grid), current_polys, current_highlight)
        save_png(panel, folder / "panels" / name / f"registers_{frame_stem(f + 1)}_sensitivity.png")
        tiles.append((panel, f"registers of {FRAME_TIMES[f]}"))
    mean_cells = window_cells(reg_window.mean((-1, -2)), *student_grid, window, stride)
    mean_panel = draw_polygons(overlay(images[0], mean_cells, student_grid), current_polys, current_highlight)
    traj_cells = window_cells(traj_window, *student_grid, window, stride)
    traj_panel = draw_polygons(overlay(images[0], traj_cells, student_grid), current_polys, current_highlight)
    save_png(mean_panel, folder / "panels" / name / "registers_all_frames_sensitivity.png")
    save_png(traj_panel, folder / "panels" / name / "trajectory_sensitivity.png")
    tiles += [(mean_panel, "all 32 register tokens"), (traj_panel, "selected trajectory (m)")]
    save_montage([tiles[:5], tiles[5:]], folder / "montage" / f"{name}.png",
                 f"{header} · which current-frame patches the DiT's predictions depend on",
                 f"each {window}×{window}-patch window (stride {stride}) removed from the DiT cross-attention in turn; "
                 "colour = change of the predicted registers (1 − cos) / of the trajectory, mean over covering windows",
                 tile_px=520, colorbar_note="per map: 0 → its 99.5th percentile")
    written["token"] = token
    return written


# ----------------------------------------------------------------------------- README / index

def fmt_ci(v, digits=2):
    return f"{v['delta']:+.{digits}f}（95% CI {v['lo']:+.{digits}f} ~ {v['hi']:+.{digits}f}）"


def write_readme(out, run, numbers):
    """Chinese README with the numbers behind every folder. Interpretive sentences only state what the numbers show."""
    a, c, o = numbers.get("ablation"), numbers.get("categories"), numbers.get("occlusion")
    d, r = numbers.get("dit"), numbers.get("removal")
    n_examples = len(run.examples)
    lines = ["# A28 register 证据可视化", "",
             f"模型：A28（navtrain 再次复现，navtest 94.04），用评测保存的 hydra 配置与 checkpoint 重建，按评测协议"
             f"（逐场景 seed，base 2，FP32）重跑。统计用 {len(run.stats)} 个 navtest 场景：{n_examples} 个示例场景 + "
             f"{len(run.stats) - n_examples} 个随机场景（seed 1）。每个示例场景另有逐张高清图。", "",
             "**每个子文件夹的结构**：`panels/` 放单张图——照片和热力图都是相机原分辨率 1920×1080 的 PNG，"
             "统计图是 300 dpi PNG + 矢量 PDF；示例场景的单图在 `panels/<序号>_<场景token>/` 下。`montage/` 放拼图，"
             "每个示例场景一张（或每组统计图一张）。`index.html` 汇总所有拼图。", "",
             "**热力图约定**：viridis，一个 patch 一个方块，颜色从 0 到该图自己的 99.5 分位（每张图单独归一化，"
             "图与图之间只比形状、不比绝对值）；白框 = NAVSIM 3D 框投影到图像；橙红框 = 这张图讨论的那个物体。", "",
             "**口径**：除 01 外，所有数字都是在这批 navtest 场景上的分析量，不是 NAVSIM 指标。注意力图只说明「从哪里读」，"
             "04 和 09 的遮挡/删除才说明「结果依赖哪里」。", ""]

    lines += ["## 结论速览", "",
              "**问题 1：为什么当前帧用 patch token、未来帧用 register token？**", ""]
    if a:
        cur, ff, fh = a["current"], a["future_full"], a["future_half"]
        worst_repeat = max(abs(v["delta"]) for v in a["repeats"].values())
        lines += [f"- 当前帧砍 token 就掉分：池化到 16 / 4 / 1 个 patch 分别 {cur['current_patch16']['delta']:+.2f} / "
                  f"{cur['current_patch4']['delta']:+.2f} / {cur['current_patch1']['delta']:+.2f}，换成 4 个原生 register "
                  f"{cur['current_registers']['delta']:+.2f}；都超过同配方重复训练的最大差 {worst_repeat:.2f}。",
                  f"- 未来帧换成池化 patch 不涨分：4 个池化 patch {ff['future_dino_patch4']['delta']:+.2f}，"
                  f"半量数据下 16 个池化 patch {fh['half_patch16']['delta']:+.2f}，都在噪声内。能说的是「register 够用」，"
                  "不是「register 比 patch 好」。"]
    if c and o:
        on = c["object_enrichment_by_path"][RELEVANCE_BINS[0][2]]
        on_occ = o["object_ratio_by_path"][RELEVANCE_BINS[0][2]]
        background = 100 * (c["registers"][CATEGORIES.index("ground")] + c["registers"][CATEGORIES.index("above_horizon")])
        lines += [f"- 未来帧的 register（训练目标）对自车路径上的交通参与者格外敏感：离自车未来路径 1.5 m 以内的车/人，"
                  f"拿到的注意力是其面积占比的 {on[0]:.1f} 倍（中位数，n={on[1]}），其余物体约 1 倍；"
                  f"单独遮住一个路径上的物体，register 的变化是遮住同形状背景的 {on_occ[0]:.0f} 倍"
                  f"（{100 * on_occ[2]:.0f}% 的情况更大）；遮住全部物体是等面积背景的 {o['ratio_median']:.1f} 倍。"
                  f"但按总量算，{background:.0f}% 的 register 注意力仍落在背景（地面、地平线以上）上——"
                  "register 对路径上的物体最敏感，并不是只看它们。"]
    lines += ["", "**问题 2：DiT 预测未来 register 时，是否在看当前帧里对应的东西？**", ""]
    if r and d:
        sm = r.get("size_matched", {})
        lines += [f"- 因果上是的：把「目标最关注的物体」在当前帧的 patch 从 DiT 的 cross-attention 里删掉，预测的 register "
                  f"变化是删掉同样多背景 patch 的 {r['focus']['ratio_median']:.0f} 倍（中位数，{100 * r['focus']['greater']:.0f}% "
                  f"的场景更大，n={r['focus']['n']}）；同样大小的其他物体只有约 1–3 倍（见 `size_matched_removal`）。",
                  f"- 注意力上只有一部分：只有第 {block_ranges(d.get('blocks_above_prior', []))} 层的 register token "
                  "对这个物体的注意力显著高于「位置先验」（所有场景平均的注意力图）；少数 head（如 "
                  + "、".join(f"{t['block']}/{t['head']}" for t in d["top_heads"][:4])
                  + f"）在留出场景上给它 {2 ** min(t['split_b'] for t in d['top_heads'][:4]):.1f}–"
                  f"{2 ** max(t['split_b'] for t in d['top_heads'][:4]):.1f} 倍于先验的注意力。"
                  "按 head 平均、跨所有层看，action token 反而比 register token 更集中在这个物体上。",
                  f"- 不分时间：预测 +0.5 s 和 +4.0 s 的 register token 看的是同一批位置"
                  f"（时间特异性 = {d['frame_specificity_diag_minus_off']:+.3f}，0 表示完全没有）。",
                  "- 物体层面的「目标越关注、DiT 越关注」相关（ρ≈0.55）用固定的位置先验图也能得到同样大小，"
                  "说明这部分主要来自位置（路径上的物体在画面中间），不能单独当作对应关系的证据。"]
    lines += ["", "下面按文件夹给出每张图的含义和完整数字。", ""]

    if a:
        lines += ["## 01_ablation_token_budget：token 预算消融", "",
                  "数字全部由评测 CSV（逐场景 PDMS）重算；误差线是对参照组的逐场景配对 bootstrap 95% CI。"
                  "这个 CI 只反映测试场景的抽样误差，不含训练随机性——训练随机性看 `repeat_run_spread`。", "",
                  "- `current_frame_readout`：未来目标固定（每帧 4 个 EMA register），只改 DiT 能读的当前帧 token。"]
        for name, label in (("current_patch16", "16 个池化 patch"), ("current_patch4", "4 个池化 patch"),
                            ("current_patch1", "1 个池化 patch"), ("current_registers", "4 个原生 register")):
            v = a["current"][name]
            lines.append(f"  - {label}：{v['mean']:.2f}，Δ {fmt_ci(v)}")
        lines += ["  - 64 个池化 patch 那组还在训练，图里没有。",
                  "- `future_target`：当前帧固定（3024 个 patch），只改未来目标。"]
        for group, ref in (("future_full", "a28"), ("future_half", "half_a28")):
            for name, v in a[group].items():
                if name != ref:
                    lines.append(f"  - {name}：{v['mean']:.2f}，Δ {fmt_ci(v)}（参照 {a['means'][ref]:.2f}）")
        lines += ["- `repeat_run_spread`：同一配方训两次的差距：" +
                  "；".join(f"{k} {v['reference_mean']:.2f} → {v['mean']:.2f}（{v['delta']:+.2f}）"
                           for k, v in a["repeats"].items()) + "。", ""]

    lines += ["## 02_future_register_attention：EMA 教师在当前帧和 8 个未来帧上的 register 注意力（示例场景）", "",
              "教师就是产生训练目标的编码器（DINOv3-L EMA，输入压到 384×384），最后一层、head 平均。"
              "每个场景 9 列（当前帧 + 0.5…4.0 s）× 5 行（4 个 register 平均、register 1–4）。"
              "当前帧那一列不是训练目标，只作对照。橙红框 = 该帧 4 个 register 注意力占比最高的物体。"
              "文件名：`f<帧>_t+<秒>_<registers_mean|registerN>.png`。", ""]
    if c:
        cats = ["车辆", "行人/自行车", "静态物体（锥桶、护栏等）", "地平线以下的其他地面", "地平线以上（天空、建筑、树）"]
        lines += ["## 03_register_attention_by_category：未来帧 register 注意力按内容统计", "",
                  f"{c['n_scenes']} 个场景 × 8 个未来帧（{c['n_frames']} 帧）。富集 = 注意力占比 ÷ 面积占比（1 = 和面积成正比）。", "",
                  "| 类别 | 面积占比 | register 注意力占比 | 富集（95% CI） |", "|---|---:|---:|---:|"]
        for i, name in enumerate(cats):
            lo, hi = c["enrichment_ci"][i]
            lines.append(f"| {name} | {100 * c['area'][i]:.1f}% | {100 * c['registers'][i]:.1f}% | "
                         f"{c['enrichment'][i]:.2f}×（{lo:.2f}–{hi:.2f}） |")
        per = np.array(c["per_register"]) / np.array(c["area"])
        lines += ["", "- `enrichment_by_register`：逐个 register 的富集（车辆 / 地面）：" +
                  "；".join(f"register {i + 1} {per[i, 0]:.2f}× / {per[i, 3]:.2f}×" for i in range(4)) + "。",
                  "- `object_enrichment_by_relevance`：单个车/人按「离自车未来 4 s 路径的距离」分组的富集（中位数）：" +
                  "；".join(f"{k.split(chr(10))[0]} {v[0]:.2f}×（n={v[1]}）" for k, v in c["object_enrichment_by_path"].items()
                           if v[0]) + "。路径距离 = 物体在当前…+4 s 任一时刻的框中心到自车这 4 s 轨迹折线的最小距离。"
                  "按「与自车同时刻的最近距离」分组时各组都在 0.9× 左右，没有区别——跟着自车往前走的前车在这个度量下从不靠近。",
                  "- `object_enrichment_over_time`：路径上 vs 路径外的物体在 8 个未来帧上的富集，整个 4 s 都稳定。", ""]
    if o:
        lines += ["## 04_future_occlusion：遮挡未来帧的一部分，看目标 register 变多少（因果）", "",
                  "在教师的 384×384 输入上把区域填成 ImageNet 均值灰（归一化后为 0），看 4 个 register 的 1 − cos。"
                  "对照 = 同样形状、同一行、横向挪到不与任何物体重叠的位置。",
                  f"- `all_agents_vs_background`：遮住全部物体 vs 等面积背景：中位 {o['agents_median']:.2e} vs "
                  f"{o['control_median']:.2e}，中位比值 {o['ratio_median']:.1f}×，{100 * o['agents_greater']:.0f}% 的帧前者更大"
                  f"（{o['frames']} 帧；背景对照面积中位为物体面积的 {100 * o['control_area_ratio_median']:.0f}%）。",
                  "- `single_object_vs_background`：单个车/人 vs 同形状背景，按离自车路径的距离："
                  + "；".join(f"{k.split(chr(10))[0]} {v[0]:.1f}×（n={v[1]}，{100 * v[2]:.0f}% 更大）"
                             for k, v in o["object_ratio_by_path"].items() if v[0]) + "。",
                  "- `per_register_ratio`：每个 register 的「全部物体 ÷ 背景」中位比值：" +
                  "，".join(f"register {i + 1} {v:.1f}×" for i, v in enumerate(o["per_register_ratio"])) + "。",
                  "- 示例场景（`panels/<场景>/`）：每个选定帧有原图+框、register 注意力、滑窗遮挡敏感度"
                  "（48×48 px 灰块、步长 16，每个格子取覆盖它的窗口的平均变化），以及「遮住全部物体」和「遮住等面积背景」时"
                  "教师实际看到的输入。", ""]
    lines += ["## 05_current_frame_patch_vs_register：当前帧 patch 与 register 各保留了什么（示例场景）", "",
              "A28 当前帧编码器（DINOv3-L + LoRA）。上排：DiT 实际读的 3024 个 token（neck 之后）的前 3 个主成分着色，"
              "以及每个 token 与橙红框物体的余弦相似度（先减去全图平均 token）——patch 保留了逐位置的描述，"
              "一个物体的 token 能把它自己在图上「点亮」。下排：最后一层 CLS 和 4 个 register 对 patch 的注意力——"
              "它们一共只有 5 个向量，每个都汇总整张图。A28 只把 patch 交给 DiT。", "",
              "## 06_dit_register_attention_by_block：DiT 逐层 cross-attention（示例场景）", "",
              "选中的候选、10 步去噪的最后一步：`registers_blockNN.png` = 32 个未来 register token 平均，"
              "`actions_blockNN.png` = 8 个 action token 平均，24 个 head 平均；`*_30block_mean.png` 是 30 层平均；"
              "`top_head_*` 是在其他场景上选出的、register token 最集中在目标物体上的 6 个 head。"
              "很多层主要看路面或画面最上沿一条（与场景无关，像 attention sink）；第 26–29 层会锁到前车上。", ""]
    if d:
        top = d.get("top_heads", [])
        lines += ["## 07_dit_object_correspondence：同一个物体——未来帧上的目标 vs DiT 现在看哪里（示例场景）", "",
                  "用 NAVSIM track token 把未来帧里的物体和当前帧里的同一物体对上（橙红框）。每列一个未来帧；"
                  "第 1 行：目标 register 在该未来帧上的注意力；第 2–4 行：DiT 里预测这一帧的 4 个 register token 在当前帧上的注意力"
                  f"（第 {d['best_block']} 层 head 平均 / 第 {d['best_head']['block']} 层第 {d['best_head']['head']} 个 head / "
                  "30 层平均）。第 2–4 行在各列几乎一样，就是上面说的「不分时间」。", "",
                  "## 08_dit_object_enrichment：DiT 是否读了目标所关注物体的当前帧 patch（统计）", "",
                  f"{d['scenes']} 个场景、{d['samples']} 个（场景, 未来帧, 物体）样本，物体须在当前帧和该未来帧都可见；"
                  "「焦点物体」= 该未来帧上目标 register 注意力最多的物体。所有比值都是先对物体求和再相除"
                  "（Σ注意力 ÷ Σ参照），避免对数平均的 Jensen 偏差；「先验」= 同一组 token 在其他所有场景上的平均注意力图"
                  "落在这个框里的量，即「只靠位置能预测多少」。层和 head 都在一半场景（A，按 token 哈希，不含示例）上选，"
                  f"在另一半（B）上报告（{d['half_scenes'][0]} / {d['half_scenes'][1]} 个场景）。",
                  f"- `enrichment_vs_prior_by_block`：register token 只在第 {block_ranges(d.get('blocks_above_prior', []))} 层"
                  "显著高于先验；action token 几乎每层都高于自己的先验；其他物体（虚线）在先验附近或以下。"
                  "`enrichment_vs_area_by_block` 是同样的曲线换成相对面积。",
                  f"- 第 {d['best_block']} 层（A 上选出）在 B 上：log2 {d['best_block_split_b'][0]:+.2f}"
                  f"（95% CI {d['best_block_split_b'][1]:+.2f} ~ {d['best_block_split_b'][2]:+.2f}），即先验的 "
                  f"{2 ** d['best_block_split_b'][0]:.2f} 倍。",
                  f"- `block_head_*`：A 上前 6 个 (层, head) 在 B 上（log2 ÷ 先验，括号内为同一 head 的 action token）："
                  + "；".join(f"({t['block']}, {t['head']}) {t['split_b']:+.2f} [{t['split_b_ci'][0]:+.2f}, "
                              f"{t['split_b_ci'][1]:+.2f}]（{t['split_b_actions']:+.2f}）" for t in top)
                  + f"。两半 30×24 矩阵相关 r = {d['split_corr']:.2f}，head 的分工是稳定的。"]
        sz = d.get("size_matched_attention")
        if sz:
            lines.append(f"- `size_matched_attention`（第 {sz['block']} 层，B）：按当前帧面积分组，log2 ÷ 先验：" + "；".join(
                f"{label} " + " / ".join(f"{v[0]:+.2f}" if np.isfinite(v[0]) else "–" for v in vals)
                for label, vals in sz["groups"].items()) + f"（面积组 {' / '.join(sz['bins'])} 个 patch）。")
        lines += ["- `correlation_controls` / `target_vs_dit_heldout`：B 上「目标对物体的富集（未来帧）」与「读者对同一物体的富集"
                  "（当前帧）」的 Spearman ρ："]
        for reader, values in d.get("correlations_heldout", {}).items():
            lines.append(f"  - {reader}：" + "；".join(f"{k} {v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]" for k, v in values.items()))
        lines += ["  register token 的相关并不高于固定先验图，说明这层相关主要是位置带来的。",
                  f"- `frame_specificity`：行 = 第 f 帧的焦点物体，列 = 预测第 f′ 帧的 register token；对角线减非对角线 = "
                  f"{d['frame_specificity_diag_minus_off']:+.3f}。同一行里各列几乎相同（读它的是哪一帧的 token 没有影响）；"
                  "行与行的差别只取决于焦点物体本身。",
                  "- `category_enrichment_by_block`：按内容（车辆、行人、静态物体、地面、地平线以上）的逐层富集。", ""]
    if r:
        lines += ["## 09_dit_patch_removal：把当前帧的 patch 从 DiT 的 cross-attention 里删掉（因果）", "",
                  "只跑选中的候选、用评测时同一组噪声；被删的 patch 在每层 cross-attention 里不可见（等价于删掉这些 token）。"
                  "物体的 patch = 被它的投影框覆盖 ≥ 30% 的 patch。对照 = 同样数量、同一行、横向挪到不与任何物体重叠处的 patch。"
                  "变化 = 预测的 32 个未来 register 的 1 − cos（平均）。"]
        for key, label in (("focus", "目标最关注的物体（同 08 的焦点物体，但按 8 帧平均选一个）"),
                           ("other", "另一个也出现在未来帧里的物体（随机选）"), ("all", "所有物体")):
            if key in r:
                v = r[key]
                lines.append(f"- {label}：中位比值 {v['ratio_median']:.1f}×，{100 * v['greater']:.0f}% 的场景大于对照"
                             f"（n={v['n']}，中位删掉 {v['patches_median']:.0f} 个 patch）；选中轨迹的平均位移中位 "
                             f"{v['traj_median']:.3f} m vs 对照 {v['ctrl_traj_median']:.3f} m。")
        sm = r.get("size_matched")
        if sm:
            lines.append("- `size_matched_removal`：按删掉的 patch 数分组，register 变化中位数（目标物体 / 其他物体）：" + "；".join(
                f"{b} 个 patch：{fa:.1e} / {fo:.1e}" for b, fa, fo in zip(sm["bins"], sm["focus"]["median"], sm["other"]["median"])
                if np.isfinite(fa) and np.isfinite(fo)) + "。")
        lines += ["- `removal_by_future_frame`：删掉焦点物体后，8 个未来帧的 register 变化几乎一样大（同样不分时间）。",
                  "- 示例场景：每次删掉一个 4×4 patch 的窗口（步长 2），颜色 = 预测 register / 选中轨迹的变化，"
                  "每格取覆盖它的窗口的平均。", ""]
    lines += ["## 注意事项", "",
              "- 焦点物体多数是自车车道上的前车。这些分析分不开「目标关注的那个物体」和「前方那辆车」——"
              "两者在这批数据里基本是同一个东西。",
              "- 03/04 讲的是**训练目标**（教师在真实未来帧上的 register）包含什么；06–09 讲的是 **DiT 预测时**读当前帧的哪里。"
              "两件事要分开写。",
              "- 数字可由 `data/figure_numbers.json` 复核；原始逐场景数据在 `data/stats/`（每场景一个 JSON + npz），"
              "示例场景的大数组在 `data/examples/`。重画：`bash scripts/viz/run_register_evidence.sh figures --run <本目录>`。", ""]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_index(out):
    sections = []
    for folder in sorted(p for p in out.iterdir() if p.is_dir() and p.name[:2].isdigit()):
        montages = sorted((folder / "montage").glob("*.png")) if (folder / "montage").exists() else []
        if not montages:
            continue
        sections.append(f"<h2>{html.escape(folder.name)}</h2>")
        for m in montages:
            rel = m.relative_to(out).as_posix()
            sections.append(f'<section><p>{html.escape(rel)}</p><a href="{html.escape(rel)}">'
                            f'<img src="{html.escape(rel)}" style="max-width:100%"></a></section>')
    (out / "index.html").write_text("<!doctype html><meta charset=utf-8><title>A28 register evidence</title>"
                                    "<h1>A28 register 证据可视化</h1><p><a href='README.md'>README.md</a></p>\n"
                                    + "\n".join(sections) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    run = Run(args.run)
    out = args.run
    only = set(args.only or [])
    want = lambda key: not only or key in only
    numbers_path = out / "data/figure_numbers.json"
    numbers = json.loads(numbers_path.read_text()) if numbers_path.exists() else {}
    if want("01"):
        numbers["ablation"] = figure_ablations(out)
    if want("03"):
        numbers["categories"] = figure_categories(run, out)
    if want("04"):
        numbers["occlusion"] = figure_occlusion_stats(run, out)
    info = {}
    examples = not args.skip_examples and (not only or bool(only & {"02", "04", "05", "06", "07", "09"}))
    if want("08") or examples:
        numbers["dit"], info = figure_dit_enrichment(run, out)
    if want("09"):
        numbers["removal"] = figure_removal_stats(run, out)
    numbers_path.write_text(json.dumps(numbers, indent=2, default=float), encoding="utf-8")
    if examples:
        for folder in ("02_future_register_attention", "04_future_occlusion", "05_current_frame_patch_vs_register",
                       "06_dit_register_attention_by_block", "07_dit_object_correspondence", "09_dit_patch_removal"):
            save_colorbar(out / folder / "panels/colorbar", "heat-map colour scale (each map scaled on its own)")
        jobs = [(run.path, out, token, i, info) for i, token in enumerate(run.examples)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(render_example, jobs):
                print(f"rendered {result['token']}", flush=True)
    write_readme(out, run, numbers)
    write_index(out)
    print("done", flush=True)


if __name__ == "__main__":
    main()
