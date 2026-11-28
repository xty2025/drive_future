"""The eight models of sub-table 1 ("future prediction and supervision") of A28_FAMILY_HISTORY_AND_CURRENT_20261106.md
on a plain white BEV: each model's 64 proposals, the proposal its scorer selects and the human GT, on left-turn,
right-turn and straight navtest scenes.

All eight are full-navtrain runs of the same recipe (pretrained Action-DiT + original RoPE, DINOv3-L Q/V LoRA,
64 proposals, 10 Euler steps) evaluated on navtest with the per-scene seed protocol (base seed 2, FP32, one scene per
forward). They differ in trajectory supervision, future prediction and whether the scorer reads the future:

  human_only  single GT: human trajectory only, no future branch                               navtest 92.73
  A23         multi-GT trajectories (human + 0.5 x diverse8), no future branch                  93.83
  A29         multi-GT trajectories, future registers supervised on the human future only,      93.90
              future not read by the scorer
  A30         as A29, predicted future registers read by the scorer                             93.86
  A27         multi-GT trajectories, future registers for human + diverse8, not in the scorer   94.12
  A27_repeat  A27, second independent training run                                              93.69
  A28         multi-GT trajectories, future registers for human + diverse8, read by the scorer  94.04
  A28_d8w1    A28 with diverse8 trajectory loss weight 1.0 instead of 0.5                       93.92

The BEV is deliberately bare: white background, no map, no agents. Ego frame in metres, forward up, left on the left;
the eight panels of a scene (2 x 4 grid, GRID) share one scale.

Stages (run_subtable1_proposals_bev.sh runs them in order; each one resumes):
  select  CPU. Scenes from the mined navtest features of the A28 official-BEV run (exp/viz/a28_trajectory_bev_*):
          its left_turn / right_turn / straight_low_speed / straight_high_speed picks plus new seeded picks (more
          turns, medium-speed straights) -> data/selection.json.
  infer   GPU, one model per process (--model). The agent of the model's saved evaluation config, one scene per
          forward inside scene_randomness(base seed, token), FP32 -> data/infer/<model>/<token>.npz (64 proposals,
          ranking score, selected index, the evaluation's dumped trajectory for comparison, human GT).
  score   CPU. Official pairwise PDMS (navsim.evaluate.pairwise_pdm_score) of every model's 64 proposals and the
          human GT -> data/scores/<token>.json. Checks: each re-run trajectory equals the evaluation's dump bit for
          bit, and the selected proposal's PDMS row equals the evaluation CSV; stops otherwise. Per-scene numbers ->
          data/per_scene.csv, data/summary.json.
  render  CPU. rows/<group>/<NN>_<token>.png (the eight models, 2 x 4), panels/<group>/<NN>_<token>/<model>.png
          (single panels), montage/<group>_pN.png (pages of scenes), index.html.
"""

import argparse
import html
import json
import lzma
import multiprocessing
import os
import pickle
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from matplotlib.ticker import MaxNLocator
from PIL import Image, ImageDraw, ImageFont

from a28_trajectory_bev import MIN_GAP_S, POSES, category_masks
from visualize_proposals_bev import DRIVOR_ROOT, PROJECT_ROOT, resolve_caller_paths

GAPFILL = DRIVOR_ROOT / "exp/action_dit_method17_gapfill"
BEV_RUN = DRIVOR_ROOT / "exp/viz/a28_trajectory_bev_20261115_121540"
METRIC_CACHE = PROJECT_ROOT / "data/metric_cache_navtest"
PDM_FIELDS = ("no_at_fault_collisions", "drivable_area_compliance", "ego_progress", "time_to_collision_within_bound",
              "comfort", "driving_direction_compliance", "score")
# the sub-scores of NAVSIM v1 PDMS = NC x DAC x (5 TTC + 2 C + 5 EP) / 12 (driving_direction_compliance has weight 0)
SHORT = {"no_at_fault_collisions": "NC", "drivable_area_compliance": "DAC", "time_to_collision_within_bound": "TTC",
         "comfort": "C", "ego_progress": "EP"}

# run = <name> in exp/action_dit_method17_gapfill/ke/{training,eval_navtest}_drivoR_gapfill_<name>/<run_id>;
# dump = run_pdm_score_multi_gpu.py's trajectory dump of that same evaluation
# (navsim1_pdm_scores/eval_navtest_drivoR_gapfill_<name>/<evaluation start>.pkl).
# table = the row of sub-table 1 the run is linked from. Order = GRID order (top row, then bottom row).
MODELS = (
    dict(key="human_only", name="Single GT", desc="human GT only, no future", table="仅human、无未来baseline",
         run="a28_human_only_no_future", run_id="gapfill_a28_human_only_no_future_seed2_20261108_205240",
         csv="2026.11.09.13.29.07.csv", dump="2026.11.09.13.07.39.pkl"),
    dict(key="A23", name="A23", desc="multi-GT, no future", table="A23：无未来",
         run="original_pretrained_a23", run_id="gapfill_original_pretrained_a23_seed2_20261104_013857",
         csv="2026.11.04.18.38.18.csv", dump="2026.11.04.18.16.52.pkl"),
    dict(key="A29", name="A29", desc="multi-GT, single (human) future, not in scorer", table="A29：仅H未来辅助",
         run="original_pretrained_a29", run_id="gapfill_original_pretrained_a29_seed2_20261104_013857",
         csv="2026.11.04.23.42.06.csv", dump="2026.11.04.22.43.58.pkl"),
    dict(key="A30", name="A30", desc="multi-GT, single (human) future, into scorer", table="A30：仅H未来并输入Scorer",
         run="original_pretrained_a30", run_id="gapfill_original_pretrained_a30_seed2_20261104_013857",
         csv="2026.11.04.23.35.30.csv", dump="2026.11.04.22.37.26.pkl"),
    dict(key="A27", name="A27", desc="multi-GT, multi-future, not in scorer", table="A27：未来仅辅助",
         run="original_pretrained_a27", run_id="gapfill_original_pretrained_a27_seed2_20261104_013857",
         csv="2026.11.05.01.59.44.csv", dump="2026.11.05.01.01.34.pkl"),
    dict(key="A27_repeat", name="A27, 2nd run", desc="A27 re-trained, same config", table="A27：第二次独立重跑",
         run="a27_repeat", run_id="gapfill_a27_repeat_seed2_20261107_162126",
         csv="2026.11.08.16.30.41.csv", dump="2026.11.08.15.32.28.pkl"),
    dict(key="A28", name="A28 (main)", desc="multi-GT, multi-future, into scorer", table="A28：主实验",
         run="a28_repeat", run_id="gapfill_a28_repeat_seed2_20261106_123415",
         csv="2026.11.07.12.53.11.csv", dump="2026.11.07.11.54.56.pkl"),
    dict(key="A28_d8w1", name="A28, D8 ×1.0", desc="A28 with D8 trajectory loss x1.0 (not 0.5)",
         table="A28：D8轨迹权重1.0",
         run="a28_d8_weight1", run_id="gapfill_a28_d8_weight1_seed2_20261107_162126",
         csv="2026.11.08.16.44.59.csv", dump="2026.11.08.15.46.45.pkl"),
)
MODEL_BY_KEY = {model["key"]: model for model in MODELS}
# one scene = a 2 x 4 grid: top = no future / future on the human GT only, bottom = future on human + diverse8 GTs
GRID = (("human_only", "A23", "A29", "A30"), ("A27", "A27_repeat", "A28", "A28_d8w1"))
GRID_LABELS = ("No future (Single GT, A23)  |  future supervised on the human GT only (A29, A30)",
               "Future supervised on the human + diverse8 GTs (A27 twice, A28, A28 with D8 weight 1.0)")
assert [key for row in GRID for key in row] == [model["key"] for model in MODELS]

# (group, title in figures, A28 official-BEV categories reused as they are, new seeded picks: (subset, count))
GROUPS = (
    ("left_turn", "Left turn", ("left_turn",), (("left_turn", 16),)),
    ("right_turn", "Right turn", ("right_turn",), (("right_turn", 16),)),
    ("straight", "Straight", ("straight_low_speed", "straight_high_speed"), (("straight_medium_speed", 8),)),
)
GROUP_TITLE = {name: title for name, title, _, _ in GROUPS}
SUBSET_TITLE = {"left_turn": "left turn", "right_turn": "right turn", "straight_low_speed": "low speed",
                "straight_medium_speed": "medium speed", "straight_high_speed": "high speed"}
SUBSET_RULE = {
    "left_turn": "30 deg <= heading change at 4 s < 120 deg, GT path >= 8 m, path in an intersection or on a LEFT "
                 "lane connector",
    "right_turn": "-120 deg < heading change at 4 s <= -30 deg, GT path >= 8 m, path in an intersection or on a "
                  "RIGHT lane connector",
    "straight_low_speed": "|heading change| < 5 deg, |lateral offset at 4 s| < 1 m, max |lateral| < 1.2 m, mean "
                          "speed 1.5-7 m/s, speed >= 1 m/s at 0 s and 4 s, no lane change",
    "straight_medium_speed": "as low speed, but mean speed 7-10 m/s",
    "straight_high_speed": "|heading change| < 5 deg, |lateral offset at 4 s| < 1.5 m, speed >= 11 m/s at 0 s and "
                           ">= 10 m/s at 4 s, no lane change",
}
# straight group order on the page: by speed
STRAIGHT_ORDER = ("straight_low_speed", "straight_medium_speed", "straight_high_speed")

# colours (validated with the dataviz palette checker: CVD and normal-vision separation pass) + secondary encoding:
# proposals thin, selected thick solid with dots, human GT dashed with hollow squares
PROPOSAL, SELECTED, GT = "#4A86D4", "#D55E00", "#009E73"
EGO_FACE, EGO_EDGE = "#E4E4E4", "#5A5A5A"
INK, MUTED, FRAME = "#1F1F1F", "#666666", "#C9C9C9"

PANEL_W = 3.0                     # inches, one model panel in a scene figure
ROW_GAP, ROW_LEFT, ROW_RIGHT = 0.42, 0.5, 0.25
ROW_HEADER, ROW_TITLE, ROW_BELOW, ROW_LEGEND = 0.84, 0.5, 0.84, 0.4
GRID_LABEL = 0.36                 # label line above each grid row
ROW_DPI = 160
SINGLE_W, SINGLE_DPI = 3.6, 250
ASPECT_MIN, ASPECT_MAX = 0.8, 2.2  # panel height / width (forward / lateral extent)
ROWS_PER_PAGE = 4


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("select", "infer", "score", "render"))
    parser.add_argument("--output-dir", type=Path,
                        default=DRIVOR_ROOT / f"exp/viz/subtable1_proposals_bev_{datetime.now():%Y%m%d_%H%M%S}")
    parser.add_argument("--model", choices=tuple(MODEL_BY_KEY), help="infer: the model of this process")
    parser.add_argument("--metric-cache", type=Path, default=METRIC_CACHE)
    parser.add_argument("--bev-run", type=Path, default=BEV_RUN, help="select: mined scene features + selection")
    parser.add_argument("--seed", type=int, default=0, help="select: seed of the new picks")
    parser.add_argument("--workers", type=int, default=24, help="CPU processes (score / render)")
    parser.add_argument("--limit", type=int, default=0, help="debug: only the first N scenes (infer / score / render)")
    parser.add_argument("--tolerance", type=float, default=1e-6,
                        help="score: max |recomputed - CSV| per sub-score before the stage fails")
    return resolve_caller_paths(parser.parse_args())


def eval_dir(model):
    return GAPFILL / "ke" / f"eval_navtest_drivoR_gapfill_{model['run']}" / model["run_id"]


def checkpoint_path(model):
    return (GAPFILL / "ke" / f"training_drivoR_gapfill_{model['run']}" / model["run_id"]
            / "lightning_logs/version_0/checkpoints/last.ckpt")


def dump_path(model):
    return GAPFILL / "navsim1_pdm_scores" / f"eval_navtest_drivoR_gapfill_{model['run']}" / model["dump"]


def read_csv(model):
    frame = pd.read_csv(eval_dir(model) / model["csv"], index_col=0)
    frame = frame[frame["token"] != "average"].copy()
    for field in PDM_FIELDS:
        frame[field] = frame[field].astype(float)
    return frame.set_index("token")


def load_selection(output_dir):
    selection = json.loads((output_dir / "data/selection.json").read_text())
    return [dict(scene, group=group["name"]) for group in selection["groups"] for scene in group["scenes"]]


def stem(scene):
    return f"{scene['nn']:02d}_{scene['token']}"


# ============================================================================ stage 1: select

def select(args):
    features = pd.read_csv(args.bev_run / "data/scene_features.csv")
    a28_scores = read_csv(MODEL_BY_KEY["A28"])
    df = features.merge(a28_scores[list(PDM_FIELDS)], left_on="token", right_index=True, how="left")
    masks, _ = category_masks(df)  # the official-BEV run's rules, unchanged
    turn, moving = df["heading_change_4s_deg"], df["path_length_m"]
    no_change = df["lane_change"].fillna("") == ""
    masks["straight_medium_speed"] = ((turn.abs() < 5) & (df["y_4s"].abs() < 1.0) & (df["max_abs_y"] < 1.2)
                                      & (moving / 4.0 >= 7.0) & (moving / 4.0 < 10.0) & (df["speed_0s"] >= 1.0)
                                      & (df["speed_4s"] >= 1.0) & no_change).fillna(False).to_numpy()

    previous = json.loads((args.bev_run / "data/selection.json").read_text())
    previous_picks = {category["name"]: category["selected"] for category in previous["categories"]}
    previous_ref = {token: f"{name}/{index:02d}" for name, tokens in previous_picks.items()
                    for index, token in enumerate(tokens, start=1)}
    tokens, logs, stamps = df["token"].to_numpy(), df["log_name"].to_numpy(), df["timestamp"].to_numpy()
    row_of = {token: i for i, token in enumerate(tokens)}
    # new picks: not one of the official-BEV run's 208 scenes, >= MIN_GAP_S from every chosen scene of the same log
    taken, by_log = set(previous_ref), defaultdict(list)
    for token in previous_ref:
        by_log[logs[row_of[token]]].append(stamps[row_of[token]])

    def new_picks(subset, count):
        pool = sorted(np.flatnonzero(masks[subset]), key=lambda i: tokens[i])
        # the salt keeps its first name so that the 72 scenes of the 2026-11-16 run stay reproducible
        random.Random(f"{args.seed}:{subset}:five_model").shuffle(pool)
        picks = []
        for i in pool:
            if len(picks) == count:
                break
            if tokens[i] in taken or any(abs(stamps[i] - other) < MIN_GAP_S * 1e6 for other in by_log[logs[i]]):
                continue
            picks.append(str(tokens[i]))
            taken.add(tokens[i])
            by_log[logs[i]].append(stamps[i])
        if len(picks) < count:
            raise RuntimeError(f"{subset}: only {len(picks)} new scenes, wanted {count}")
        return picks

    def scene_record(token, subset, origin):
        row = df.iloc[row_of[token]]
        return dict(token=token, subset=subset, origin=origin, log_name=str(row["log_name"]),
                    map_name=str(row["map_name"]), command=str(row["command"]),
                    speed_0s=round(float(row["speed_0s"]), 3), speed_4s=round(float(row["speed_4s"]), 3),
                    path_length_m=round(float(row["path_length_m"]), 3),
                    heading_change_4s_deg=round(float(row["heading_change_4s_deg"]), 2),
                    y_4s=round(float(row["y_4s"]), 3))

    groups = []
    for name, title, reused, extra in GROUPS:
        records = [scene_record(token, subset, f"a28_trajectory_bev:{previous_ref[token]}")
                   for subset in reused for token in previous_picks[subset]]
        records += [scene_record(token, subset, "new") for subset, count in extra
                    for token in new_picks(subset, count)]
        if name == "straight":
            records.sort(key=lambda record: STRAIGHT_ORDER.index(record["subset"]))  # stable: low, medium, high
        for nn, record in enumerate(records, start=1):
            record["nn"] = nn
        subsets = sorted({record["subset"] for record in records}, key=list(SUBSET_TITLE).index)
        groups.append(dict(name=name, title=title, scenes=records,
                           rules={subset: SUBSET_RULE[subset] for subset in subsets},
                           eligible={subset: int(masks[subset].sum()) for subset in subsets}))
    selection = dict(created=datetime.now().isoformat(timespec="seconds"), source_run=str(args.bev_run),
                     seed=args.seed, min_gap_same_log_s=MIN_GAP_S, navtest_scenes=int(len(df)), groups=groups,
                     models=[dict(key=m["key"], name=m["name"], desc=m["desc"], eval_dir=str(eval_dir(m)),
                                  checkpoint=str(checkpoint_path(m)), csv=m["csv"], dump=str(dump_path(m)))
                             for m in MODELS])
    (args.output_dir / "data").mkdir(parents=True, exist_ok=True)
    (args.output_dir / "data/selection.json").write_text(json.dumps(selection, indent=1), encoding="utf-8")
    for group in groups:
        counts = defaultdict(int)
        for record in group["scenes"]:
            counts[(record["subset"], record["origin"] == "new")] += 1
        print(f"[select] {group['name']}: {len(group['scenes'])} scenes "
              + ", ".join(f"{subset} {'new' if new else 'reused'} {n}" for (subset, new), n in counts.items()),
              flush=True)


# ============================================================================ stage 2: infer (GPU, one model)

def infer(args):
    """The model on the selected scenes exactly as run_pdm_score_multi_gpu.py ran it: the agent of the saved
    evaluation config (instantiate + initialize), features from scene.get_agent_input() with the agent's own sensor
    config, batch of one, AgentLightningModule.predict_step_drivor's scene_randomness(base seed, token), no
    autocast."""
    import torch
    from omegaconf import OmegaConf

    from navsim.agents.drivoR.proposal_analysis import HEADS, load_agent_from_config, log_of, make_scene_loader
    from navsim.common.dataloader import MetricCacheLoader
    from navsim.planning.training.inference_seed import SEED_PROTOCOL, scene_randomness, scene_seed

    if args.model is None:
        raise SystemExit("infer needs --model")
    model = MODEL_BY_KEY[args.model]
    # The evaluation ran with precision 32-true and sets no TF32 flag: PyTorch's defaults (matmul TF32 off).
    torch.backends.cuda.matmul.allow_tf32 = False
    protocol = json.loads((eval_dir(model) / "seed_protocol.json").read_text())
    if (protocol["protocol"] != SEED_PROTOCOL or not protocol.get("one_scene_per_forward")
            or protocol.get("precision") != "32-true"):
        raise ValueError(f"{model['key']}: unexpected seed protocol {protocol}")
    config_path = eval_dir(model) / "code/hydra/config.yaml"
    configured = str(OmegaConf.load(config_path).agent.checkpoint_path)
    if not (configured == protocol["checkpoint"] == str(checkpoint_path(model))):
        raise ValueError(f"{model['key']}: checkpoint mismatch {configured} / {protocol['checkpoint']}")
    base_seed = int(protocol["base_seed"])
    out = args.output_dir / "data/infer" / model["key"]
    out.mkdir(parents=True, exist_ok=True)
    tokens = [scene["token"] for scene in load_selection(args.output_dir)]
    if args.limit:
        tokens = tokens[:args.limit]
    todo = [token for token in tokens if not (out / f"{token}.npz").exists()]
    print(f"[infer {model['key']}] {len(tokens)} scenes, {len(todo)} to do, base seed {base_seed}, "
          f"device {os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
    if not todo:
        return
    with open(dump_path(model), "rb") as stream:
        dumped = pickle.load(stream)  # {token: {"trajectory": Trajectory}}, written by the evaluation itself
    device = torch.device("cuda")
    start = time.time()
    agent = load_agent_from_config(config_path, device)
    print(f"[infer {model['key']}] agent {type(agent).__name__} loaded in {time.time() - start:.0f}s", flush=True)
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
            raise RuntimeError(f"{model['key']} {token}: output trajectory is not the argmax proposal")
        reference = np.asarray(dumped[token]["trajectory"].poses, np.float32)
        head_probs = np.stack([torch.sigmoid(output["pred_logit"][name][0].float()).cpu().numpy()
                               for name in HEADS], -1)
        np.savez(out / f"{token}.npz", proposals=proposals, ranking_score=ranking, head_probs=head_probs,
                 selected=np.int64(selected), trajectory=trajectory, eval_trajectory=reference,
                 human=scene.get_future_trajectory(POSES).poses.astype(np.float32),
                 scene_seed=np.uint64(seed), seed_check=np.uint64(scene_seed(base_seed, token)))
        print(f"[infer {model['key']} {index}/{len(todo)}] {token} selected #{selected} "
              f"max|traj - evaluation dump| {np.abs(trajectory - reference).max():.2e} {time.time() - start:.1f}s",
              flush=True)


# ============================================================================ stage 3: score (official PDMS)

_SIMULATOR = None
_SCORER = None


def _score_task(task):
    from navsim.evaluate.pairwise_pdm_score import pairwise_pdm_scores

    token, cache_path, stacked = task
    with lzma.open(cache_path, "rb") as stream:
        metric_cache = pickle.load(stream)
    # rows are independent per trajectory (pairwise_pdm_scores: row k == pdm_score of trajectory k alone), so all
    # five models' proposals and the human GT go through one call
    return token, pairwise_pdm_scores(metric_cache, stacked, _SIMULATOR, _SCORER)


def scene_numbers(data, rows, csv_row):
    proposals, human, selected = data["proposals"], data["human"], int(data["selected"])
    pdms = rows[:, PDM_FIELDS.index("score")]
    ends = proposals[:, -1, :2]
    ades = np.linalg.norm(proposals[..., :2] - human[None, :, :2], axis=-1).mean(-1)   # [64], xy over 8 poses
    return dict(
        selected=selected,
        pdms_selected=float(csv_row["score"]),
        **{f"selected_{SHORT[field]}": float(csv_row[field]) for field in SHORT},
        pdms_best64=float(pdms.max()),
        pdms_mean64=float(pdms.mean()),
        share_pdms_ge_0p9=float((pdms >= 0.9).mean()),
        selected_is_best=bool(pdms[selected] >= pdms.max() - 1e-12),
        selected_rank_by_pdms=int((pdms > pdms[selected]).sum()) + 1,
        endpoint_spread_m=float(np.linalg.norm(ends - ends.mean(0), axis=-1).mean()),
        endpoint_std_x_m=float(ends[:, 0].std()),
        endpoint_std_y_m=float(ends[:, 1].std()),
        min_ade_m=float(ades.min()),
        selected_ade_m=float(ades[selected]),
        selected_fde_m=float(np.linalg.norm(proposals[selected, -1, :2] - human[-1, :2])),
        mean_ade_m=float(ades.mean()),
    )


def score(args):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from navsim.common.dataloader import MetricCacheLoader
    from navsim.evaluate.pairwise_pdm_score import PDM_FIELDS as PAIRWISE_FIELDS

    if tuple(PAIRWISE_FIELDS) != PDM_FIELDS:
        raise ValueError(f"pairwise row layout {PAIRWISE_FIELDS} != {PDM_FIELDS}")
    global _SIMULATOR, _SCORER
    configs = {m["key"]: OmegaConf.load(eval_dir(m) / "code/hydra/config.yaml") for m in MODELS}
    reference = configs["A28"]
    for key, cfg in configs.items():
        for section in ("simulator", "scorer"):
            if OmegaConf.to_container(cfg[section]) != OmegaConf.to_container(reference[section]):
                raise ValueError(f"{key}: evaluation {section} differs from A28's; cannot score them together")
    _SIMULATOR, _SCORER = instantiate(reference.simulator), instantiate(reference.scorer)
    out = args.output_dir / "data/scores"
    out.mkdir(parents=True, exist_ok=True)
    scenes = load_selection(args.output_dir)
    if args.limit:
        scenes = scenes[:args.limit]
    cache_paths = MetricCacheLoader(args.metric_cache).metric_cache_paths
    tasks = []
    for scene in scenes:
        token = scene["token"]
        done = out / f"{token}.json"
        if done.exists() and set(json.loads(done.read_text())["models"]) == set(MODEL_BY_KEY):
            continue
        stacked, human = [], None
        for model in MODELS:
            with np.load(args.output_dir / "data/infer" / model["key"] / f"{token}.npz") as data:
                stacked.append(data["proposals"])
                if human is None:
                    human = data["human"]
                elif not np.array_equal(human, data["human"]):
                    raise RuntimeError(f"{token}: human GT differs between models")
        tasks.append((token, cache_paths[token], np.concatenate(stacked + [human[None]]).astype(np.float32)))
    print(f"[score] {len(scenes)} scenes, {len(tasks)} to score ({len(MODELS)} x 64 proposals + human each)",
          flush=True)
    start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for index, (token, rows) in enumerate(pool.map(_score_task, tasks), start=1):
            result = dict(token=token, fields=PDM_FIELDS, human_row=rows[-1].tolist(),
                          models={m["key"]: rows[i * 64:(i + 1) * 64].tolist() for i, m in enumerate(MODELS)})
            (out / f"{token}.json").write_text(json.dumps(result), encoding="utf-8")
            if index % 10 == 0 or index == len(tasks):
                print(f"[score] {index}/{len(tasks)} {time.time() - start:.0f}s", flush=True)

    csv_rows = {m["key"]: read_csv(m) for m in MODELS}
    records, checks = [], []
    for scene in scenes:
        token = scene["token"]
        result = json.loads((out / f"{token}.json").read_text())
        human_pdms = result["human_row"][PDM_FIELDS.index("score")]
        for model in MODELS:
            with np.load(args.output_dir / "data/infer" / model["key"] / f"{token}.npz") as data:
                data = {key: data[key] for key in data.files}
            rows = np.asarray(result["models"][model["key"]])
            csv_row = csv_rows[model["key"]].loc[token]
            selected = int(data["selected"])
            check = dict(model=model["key"], token=token,
                         max_abs_trajectory_diff_vs_eval_dump=float(np.abs(data["trajectory"]
                                                                           - data["eval_trajectory"]).max()))
            for i, field in enumerate(PDM_FIELDS):
                check[f"abs_diff_{field}"] = abs(rows[selected, i] - float(csv_row[field]))
            check["max_abs_diff_vs_csv"] = max(check[f"abs_diff_{field}"] for field in PDM_FIELDS)
            checks.append(check)
            records.append(dict(group=scene["group"], nn=scene["nn"], token=token, subset=scene["subset"],
                                model=model["key"], pdms_human=human_pdms, **scene_numbers(data, rows, csv_row)))
    checks = pd.DataFrame(checks)
    checks.to_csv(args.output_dir / "data/verification.csv", index=False)
    verification = dict(
        scenes=len(scenes), models=[m["key"] for m in MODELS], tolerance=args.tolerance,
        trajectories_bitwise_equal_to_eval_dump=int((checks["max_abs_trajectory_diff_vs_eval_dump"] == 0).sum()),
        trajectories_checked=int(len(checks)),
        max_abs_trajectory_diff_vs_eval_dump=float(checks["max_abs_trajectory_diff_vs_eval_dump"].max()),
        max_abs_pdms_diff_vs_csv=float(checks["max_abs_diff_vs_csv"].max()),
        per_model_max_abs_pdms_diff_vs_csv={key: float(part["max_abs_diff_vs_csv"].max())
                                            for key, part in checks.groupby("model")},
    )
    verification["passed"] = bool(verification["trajectories_bitwise_equal_to_eval_dump"]
                                  == verification["trajectories_checked"]
                                  and verification["max_abs_pdms_diff_vs_csv"] <= args.tolerance)
    (args.output_dir / "data/verification.json").write_text(json.dumps(verification, indent=1), encoding="utf-8")
    print(f"[score] {json.dumps(verification)}", flush=True)
    if not verification["passed"]:
        raise SystemExit("[score] re-run trajectories or their PDMS differ from the evaluation; see "
                         "data/verification.csv (not rendering unverified trajectories)")

    table = pd.DataFrame(records)
    table.to_csv(args.output_dir / "data/per_scene.csv", index=False, float_format="%.6g")
    numeric = [c for c in table.columns if c not in ("group", "nn", "token", "subset", "model", "selected")]
    summary = {}
    for scope, part in [("all", table)] + [(g, table[table["group"] == g]) for g, *_ in GROUPS]:
        summary[scope] = {key: {c: float(part[part["model"] == key][c].astype(float).mean()) for c in numeric}
                          | dict(scenes=int((part["model"] == key).sum())) for key in MODEL_BY_KEY}
    (args.output_dir / "data/summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"[score] per-scene numbers -> data/per_scene.csv, means -> data/summary.json", flush=True)


# ============================================================================ stage 4: render

_EGO = None


def ego_outline():
    """Ego footprint in the ego frame (origin = rear axle, x forward, y left), nuPlan Pacifica dimensions."""
    global _EGO
    if _EGO is None:
        from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters

        p = get_pacifica_parameters()
        _EGO = np.array([[p.front_length, p.half_width], [p.front_length, -p.half_width],
                         [-p.rear_length, -p.half_width], [-p.rear_length, p.half_width]])
    return _EGO


def scene_limits(points):
    """(xmin, xmax, ymin, ymax) covering every point, padded, with height/width (forward/lateral) clamped to
    [ASPECT_MIN, ASPECT_MAX] by widening the shorter side around its centre."""
    xmin, xmax = min(points[:, 0].min(), -3.0), max(points[:, 0].max(), 6.0)
    ymin, ymax = min(points[:, 1].min(), -3.0), max(points[:, 1].max(), 3.0)
    pad = 0.05 * max(xmax - xmin, ymax - ymin) + 1.0
    xmin, xmax, ymin, ymax = xmin - pad, xmax + pad, ymin - pad, ymax + pad
    height, width = xmax - xmin, ymax - ymin
    aspect = float(np.clip(height / width, ASPECT_MIN, ASPECT_MAX))
    if height / width > aspect:
        width = height / aspect
    else:
        height = width * aspect
    xc, yc = (xmin + xmax) / 2, (ymin + ymax) / 2
    return xc - height / 2, xc + height / 2, yc - width / 2, yc + width / 2


def draw_bev(ax, proposals, selected, human, limits):
    """Plain white BEV: x (forward) up, y (left) to the left, metres."""
    xmin, xmax, ymin, ymax = limits
    origin = np.zeros((1, 2))
    lines = [np.vstack([origin, p[:, :2]])[:, ::-1] for p in proposals]   # plot (y, x)
    ax.add_collection(LineCollection(lines, colors=PROPOSAL, linewidths=0.75, alpha=0.42, zorder=2,
                                     capstyle="round", joinstyle="round"))
    ends = proposals[:, -1, :2]
    ax.scatter(ends[:, 1], ends[:, 0], s=5, color=PROPOSAL, alpha=0.85, linewidths=0, zorder=2.5)
    ax.add_patch(Polygon(ego_outline()[:, ::-1], closed=True, facecolor=EGO_FACE, edgecolor=EGO_EDGE, lw=0.8,
                         zorder=3))
    chosen = np.vstack([origin, proposals[selected, :, :2]])
    ax.plot(chosen[:, 1], chosen[:, 0], color=SELECTED, lw=2.4, zorder=4, solid_capstyle="round",
            solid_joinstyle="round")
    ax.scatter(chosen[1:, 1], chosen[1:, 0], s=13, color=SELECTED, edgecolors="white", linewidths=0.5, zorder=4.5)
    gt = np.vstack([origin, human[:, :2]])
    ax.plot(gt[:, 1], gt[:, 0], color=GT, lw=2.0, ls=(0, (3.4, 2.2)), zorder=5)
    ax.scatter(gt[1:, 1], gt[1:, 0], s=15, marker="s", facecolors="white", edgecolors=GT, linewidths=1.1,
               zorder=5.5)
    ax.set_xlim(ymax, ymin)          # inverted: positive y (left) on the left
    ax.set_ylim(xmin, xmax)
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_color(FRAME)
        spine.set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelsize=6.5, length=2.5, width=0.5, pad=1.5)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 5, 10]))


def legend_handles():
    return [
        Line2D([], [], color=PROPOSAL, lw=1.0, alpha=0.8, marker="o", ms=2.6, mew=0),
        Line2D([], [], color=SELECTED, lw=2.4, marker="o", ms=4.2, mec="white", mew=0.5),
        Line2D([], [], color=GT, lw=2.0, ls=(0, (3.4, 2.2)), marker="s", ms=4.2, mfc="white", mec=GT, mew=1.1),
        Patch(facecolor=EGO_FACE, edgecolor=EGO_EDGE, lw=0.8),
    ], ["64 proposals (dot = 4 s end point)", "proposal selected by the scorer", "human GT (8 poses, 0.5 s apart)",
        "ego vehicle now (rear axle at 0, 0)"]


def scene_header(scene):
    turn = scene["heading_change_4s_deg"]
    return (f"{GROUP_TITLE[scene['group']]}  #{scene['nn']:02d}  ·  {scene['token']}",
            f"{SUBSET_TITLE[scene['subset']]}  ·  heading change {turn:+.0f}° in 4 s  ·  speed {scene['speed_0s']:.1f}"
            f" → {scene['speed_4s']:.1f} m/s  ·  GT path {scene['path_length_m']:.1f} m  ·  command "
            f"{scene['command']}  ·  {scene['map_name']}")


def sub_score(value):
    return f"{value:g}" if value in (0.0, 0.5, 1.0) else f"{value:.2f}"


def caption(numbers):
    return (f"selected PDMS {numbers['pdms_selected']:.3f}  ·  best of 64 {numbers['pdms_best64']:.3f}",
            "selected: " + "  ".join(f"{name} {sub_score(numbers[f'selected_{name}'])}" for name in SHORT.values()),
            f"4 s end-point spread {numbers['endpoint_spread_m']:.1f} m")


def _render_scene(task):
    output_dir, scene, numbers = task
    data = {}
    for model in MODELS:
        with np.load(output_dir / "data/infer" / model["key"] / f"{scene['token']}.npz") as stream:
            data[model["key"]] = {key: stream[key] for key in ("proposals", "selected", "human")}
    human = data["A28"]["human"]
    points = np.concatenate([d["proposals"][:, :, :2].reshape(-1, 2) for d in data.values()]
                            + [human[:, :2], ego_outline(), np.zeros((1, 2))])
    limits = scene_limits(points)
    aspect = (limits[1] - limits[0]) / (limits[3] - limits[2])
    handles, labels = legend_handles()
    title, subtitle = scene_header(scene)

    # ---- the eight models in a 2 x 4 grid (GRID), one scale
    panel_h = PANEL_W * aspect
    columns = len(GRID[0])
    block = GRID_LABEL + ROW_TITLE + panel_h + ROW_BELOW
    width = ROW_LEFT + columns * PANEL_W + (columns - 1) * ROW_GAP + ROW_RIGHT
    height = ROW_LEGEND + len(GRID) * block + ROW_HEADER
    fig = plt.figure(figsize=(width, height), facecolor="white")
    fig.text(ROW_LEFT / width, 1 - 0.12 / height, title, ha="left", va="top", fontsize=11.5, fontweight="bold",
             color=INK)
    fig.text(ROW_LEFT / width, 1 - 0.42 / height, subtitle, ha="left", va="top", fontsize=8.3, color=MUTED)
    fig.text(ROW_LEFT / width, 1 - 0.62 / height, f"Ego frame in metres: up = forward, left = left. All "
             f"{len(MODELS)} panels share one scale. White background only (no map, no other agents).", ha="left",
             va="top", fontsize=7.6, color=MUTED)
    for r, (keys, label) in enumerate(zip(GRID, GRID_LABELS)):
        base = ROW_LEGEND + (len(GRID) - 1 - r) * block   # bottom of this grid row
        top = base + block
        fig.add_artist(Line2D([ROW_LEFT / width, 1 - ROW_RIGHT / width], [top / height] * 2, color=FRAME, lw=0.8))
        fig.text(ROW_LEFT / width, (top - 0.07) / height, label, ha="left", va="top", fontsize=9.0,
                 fontweight="bold", color=INK)
        bottom = base + ROW_BELOW
        for c, key in enumerate(keys):
            model = MODEL_BY_KEY[key]
            left = ROW_LEFT + c * (PANEL_W + ROW_GAP)
            ax = fig.add_axes((left / width, bottom / height, PANEL_W / width, panel_h / height))
            d = data[key]
            draw_bev(ax, d["proposals"], int(d["selected"]), human, limits)
            centre = (left + PANEL_W / 2) / width
            fig.text(centre, (bottom + panel_h + 0.27) / height, f"{model['name']}  ·  navtest PDMS "
                     f"{model['navtest_pdms']:.2f}", ha="center", va="bottom", fontsize=9.6, fontweight="bold",
                     color=INK)
            fig.text(centre, (bottom + panel_h + 0.08) / height, model["desc"], ha="center", va="bottom",
                     fontsize=7.6, color=MUTED)
            first, second, third = caption(numbers[key])
            fig.text(centre, (bottom - 0.27) / height, first, ha="center", va="top", fontsize=8.0, color=INK)
            fig.text(centre, (bottom - 0.45) / height, second, ha="center", va="top", fontsize=7.4, color=MUTED)
            fig.text(centre, (bottom - 0.61) / height, third, ha="center", va="top", fontsize=7.4, color=MUTED)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.04 / height), ncol=4, frameon=False,
               fontsize=8.2, handlelength=2.6, columnspacing=2.2, labelcolor=INK)
    row_path = output_dir / "rows" / scene["group"] / f"{stem(scene)}.png"
    row_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(row_path, dpi=ROW_DPI, facecolor="white")
    plt.close(fig)

    # ---- single panels, same scale as the row
    panel_paths = {}
    panel_h = SINGLE_W * aspect
    left, right, header, below, legend = 0.55, 0.25, 0.95, 0.82, 0.62
    width, height = left + SINGLE_W + right, legend + below + panel_h + header
    for model in MODELS:
        fig = plt.figure(figsize=(width, height), facecolor="white")
        fig.text(left / width, 1 - 0.1 / height, f"{model['name']}  ·  navtest PDMS {model['navtest_pdms']:.2f}",
                 ha="left", va="top", fontsize=10.5, fontweight="bold", color=INK)
        fig.text(left / width, 1 - 0.38 / height, model["desc"], ha="left", va="top", fontsize=8.0, color=MUTED)
        fig.text(left / width, 1 - 0.6 / height, title, ha="left", va="top", fontsize=7.6, color=MUTED)
        ax = fig.add_axes((left / width, (legend + below) / height, SINGLE_W / width, panel_h / height))
        d = data[model["key"]]
        draw_bev(ax, d["proposals"], int(d["selected"]), human, limits)
        first, second, third = caption(numbers[model["key"]])
        centre = (left + SINGLE_W / 2) / width
        fig.text(centre, (legend + below - 0.27) / height, first, ha="center", va="top", fontsize=8.2, color=INK)
        fig.text(centre, (legend + below - 0.45) / height, second, ha="center", va="top", fontsize=7.6,
                 color=MUTED)
        fig.text(centre, (legend + below - 0.62) / height, third, ha="center", va="top", fontsize=7.6,
                 color=MUTED)
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.03 / height), ncol=2, frameon=False,
                   fontsize=6.6, handlelength=2.4, columnspacing=1.2, labelcolor=INK)
        path = output_dir / "panels" / scene["group"] / stem(scene) / f"{model['key']}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=SINGLE_DPI, facecolor="white")
        plt.close(fig)
        panel_paths[model["key"]] = str(path.relative_to(output_dir))
    return dict(group=scene["group"], nn=scene["nn"], token=scene["token"], row=str(row_path.relative_to(output_dir)),
                panels=panel_paths, limits=[round(v, 2) for v in limits])


def font(bold=False, size=30):
    path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans",
                                                             weight="bold" if bold else "normal"))
    return ImageFont.truetype(path, size)


def montage_pages(output_dir, records):
    """montage/<group>_pN.png: ROWS_PER_PAGE row figures stacked, a title band on top."""
    pages = []
    for group, title, *_ in GROUPS:
        rows = [record for record in records if record["group"] == group]
        count = (len(rows) + ROWS_PER_PAGE - 1) // ROWS_PER_PAGE
        for page in range(count):
            chunk = rows[page * ROWS_PER_PAGE:(page + 1) * ROWS_PER_PAGE]
            images = [Image.open(output_dir / record["row"]).convert("RGB") for record in chunk]
            width = max(image.width for image in images)
            band, gap = 150, 26
            canvas = Image.new("RGB", (width, band + sum(image.height for image in images) + gap * len(images)),
                               "white")
            draw = ImageDraw.Draw(canvas)
            draw.text((80, 22), f"{title}: scenes {chunk[0]['nn']:02d}-{chunk[-1]['nn']:02d} of {len(rows)} "
                      f"(page {page + 1}/{count})", fill=INK, font=font(True, 40))
            for line, (keys, label) in enumerate(zip(GRID, ("Top row", "Bottom row"))):
                draw.text((80, 74 + 32 * line), f"{label}: " + "  |  ".join(MODEL_BY_KEY[key]["name"]
                                                                             for key in keys),
                          fill=MUTED, font=font(False, 24))
            y = band
            for image in images:
                draw.line([(40, y + gap // 2), (width - 40, y + gap // 2)], fill="#D9D9D9", width=3)
                canvas.paste(image, (0, y + gap))
                y += gap + image.height
            path = output_dir / "montage" / f"{group}_p{page + 1}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            canvas.save(path, optimize=True)
            pages.append(dict(group=group, page=page + 1, path=str(path.relative_to(output_dir)),
                              scenes=[record["nn"] for record in chunk]))
    return pages


def write_index(output_dir, scenes, records, pages, summary, verification):
    by_token = {record["token"]: record for record in records}
    css = """
    :root { --ink:#1f1f1f; --muted:#666; --line:#e2e2e2; --bg:#ffffff; --soft:#f6f7f8; }
    body { font-family: -apple-system, "Segoe UI", "Helvetica Neue", Arial, "PingFang SC", "Microsoft YaHei",
           sans-serif; color: var(--ink); background: var(--bg); margin: 0 auto; max-width: 1500px;
           padding: 16px; line-height: 1.5; }
    h1 { font-size: 22px; margin: 8px 0 4px; } h2 { font-size: 19px; margin: 34px 0 8px; border-bottom: 1px solid
    var(--line); padding-bottom: 4px; } h3 { font-size: 15px; margin: 22px 0 6px; }
    .muted { color: var(--muted); font-size: 13px; }
    table { border-collapse: collapse; font-size: 13px; margin: 8px 0 16px; }
    th, td { border: 1px solid var(--line); padding: 4px 8px; text-align: right; }
    th:first-child, td:first-child { text-align: left; } th { background: var(--soft); }
    img { max-width: 100%; height: auto; border: 1px solid var(--line); }
    .links a { margin-right: 10px; font-size: 13px; }
    .legend span { display: inline-block; margin-right: 18px; font-size: 13px; }
    .swatch { display: inline-block; width: 26px; height: 0; vertical-align: middle; margin-right: 6px; }
    nav a { margin-right: 14px; }
    """
    keys = [m["key"] for m in MODELS]

    def table(scope):
        part = summary[scope]
        head = "".join(f"<th>{html.escape(MODEL_BY_KEY[k]['name'])}</th>" for k in keys)
        lines = [("navtest PDMS (whole test set)", lambda k: f"{MODEL_BY_KEY[k]['navtest_pdms']:.2f}"),
                 ("selected PDMS (these scenes)", lambda k: f"{part[k]['pdms_selected']:.3f}"),
                 ("best of 64 PDMS", lambda k: f"{part[k]['pdms_best64']:.3f}"),
                 ("mean PDMS of the 64", lambda k: f"{part[k]['pdms_mean64']:.3f}"),
                 ("share of the 64 with PDMS ≥ 0.9", lambda k: f"{part[k]['share_pdms_ge_0p9']:.2f}"),
                 ("selected = a best proposal", lambda k: f"{part[k]['selected_is_best']:.2f}"),
                 ("4 s end-point spread (m)", lambda k: f"{part[k]['endpoint_spread_m']:.2f}"),
                 ("4 s end-point std x / y (m)",
                  lambda k: f"{part[k]['endpoint_std_x_m']:.2f} / {part[k]['endpoint_std_y_m']:.2f}"),
                 ("min ADE of the 64 to GT (m)", lambda k: f"{part[k]['min_ade_m']:.2f}"),
                 ("ADE of the selected to GT (m)", lambda k: f"{part[k]['selected_ade_m']:.2f}")]
        body = "".join(f"<tr><td>{name}</td>" + "".join(f"<td>{fn(k)}</td>" for k in keys) + "</tr>"
                       for name, fn in lines)
        return f"<table><tr><th>{html.escape(scope)} ({part[keys[0]]['scenes']} scenes)</th>{head}</tr>{body}</table>"

    parts = [f"<!doctype html><html lang='zh'><head><meta charset='utf-8'><meta name='viewport' "
             f"content='width=device-width, initial-scale=1'><title>Sub-table 1 proposals BEV</title>"
             f"<style>{css}</style></head><body>",
             "<h1>子表 1 八个模型的 64 条候选轨迹、打分器选择与 human GT（白底 BEV）</h1>",
             "<p class='muted'>模型即 A28_FAMILY_HISTORY_AND_CURRENT_20261106.md 子表 1（未来预测与监督）的 8 行。"
             "每个场景一张 2×4 图：上排是无未来与只监督 human 未来（Single GT、A23、A29、A30），"
             "下排是监督 human + D8 未来（A27、A27 第二次重跑、A28 主实验、A28 D8 权重 1.0）；"
             "同一场景 8 格比例尺相同。自车坐标系，单位米，上为前、左为左。详见 README.md。</p>",
             "<p class='legend'>"
             f"<span><i class='swatch' style='border-top:2px solid {PROPOSAL}'></i>64 条候选（点 = 4 s 终点）</span>"
             f"<span><i class='swatch' style='border-top:4px solid {SELECTED}'></i>打分器选中的候选</span>"
             f"<span><i class='swatch' style='border-top:3px dashed {GT}'></i>human GT</span></p>",
             "<nav>" + "".join(f"<a href='#{g}'>{html.escape(t)}</a>" for g, t, *_ in GROUPS)
             + "<a href='#montage'>montage pages</a></nav>",
             "<h2>汇总（这批场景上的均值，不代表整个 navtest）</h2>",
             table("all")] + [table(g) for g, *_ in GROUPS]
    parts.append(f"<p class='muted'>核对：{verification['trajectories_bitwise_equal_to_eval_dump']}/"
                 f"{verification['trajectories_checked']} 条选中轨迹与各模型评测时导出的轨迹逐位相同；选中轨迹的官方 PDMS "
                 f"与评测 CSV 的最大差 {verification['max_abs_pdms_diff_vs_csv']:.1e}。</p>")
    for group, title, *_ in GROUPS:
        parts.append(f"<h2 id='{group}'>{html.escape(title)}</h2>")
        for scene in [s for s in scenes if s["group"] == group]:
            record = by_token[scene["token"]]
            head, sub = scene_header(scene)
            origin = "" if scene["origin"] == "new" else f" · also in the A28 official-BEV run as " \
                                                         f"{scene['origin'].split(':', 1)[1]}"
            links = " ".join(f"<a href='{html.escape(path)}'>{html.escape(MODEL_BY_KEY[key]['name'])}</a>"
                             for key, path in record["panels"].items())
            parts.append(f"<h3>{html.escape(head)}</h3><p class='muted'>{html.escape(sub)}{html.escape(origin)}</p>"
                         f"<a href='{html.escape(record['row'])}'><img loading='lazy' src='{html.escape(record['row'])}'"
                         f" alt='{html.escape(head)}'></a><p class='links'>single panels: {links}</p>")
    parts.append("<h2 id='montage'>Montage pages</h2><ul>" + "".join(
        f"<li><a href='{html.escape(page['path'])}'>{html.escape(page['path'])}</a> (scenes "
        f"{page['scenes'][0]:02d}-{page['scenes'][-1]:02d})</li>" for page in pages) + "</ul></body></html>")
    (output_dir / "index.html").write_text("\n".join(parts), encoding="utf-8")


def render(args):
    scenes = load_selection(args.output_dir)
    if args.limit:
        scenes = scenes[:args.limit]
    per_scene = pd.read_csv(args.output_dir / "data/per_scene.csv", dtype={"token": str})
    summary = json.loads((args.output_dir / "data/summary.json").read_text())
    verification = json.loads((args.output_dir / "data/verification.json").read_text())
    if not verification["passed"]:
        raise SystemExit("verification failed; not rendering")
    for model in MODELS:
        csv = pd.read_csv(eval_dir(model) / model["csv"], index_col=0)
        model["navtest_pdms"] = 100 * float(csv.loc[csv["token"] == "average", "score"].iloc[0])
    numbers = {(row.token, row.model): row._asdict() for row in per_scene.itertuples(index=False)}
    tasks = [(args.output_dir, scene, {m["key"]: numbers[(scene["token"], m["key"])] for m in MODELS})
             for scene in scenes]
    start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        records = []
        for index, record in enumerate(pool.map(_render_scene, tasks), start=1):
            records.append(record)
            if index % 12 == 0 or index == len(tasks):
                print(f"[render] {index}/{len(tasks)} scenes {time.time() - start:.0f}s", flush=True)
    pages = montage_pages(args.output_dir, records)
    (args.output_dir / "data/render_records.json").write_text(json.dumps(dict(rows=records, pages=pages), indent=1),
                                                              encoding="utf-8")
    write_index(args.output_dir, scenes, records, pages, summary, verification)
    print(f"[render] {len(records)} rows, {len(records) * len(MODELS)} single panels, {len(pages)} montage pages, "
          f"index.html -> {args.output_dir}", flush=True)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    {"select": select, "infer": infer, "score": score, "render": render}[args.stage](args)


if __name__ == "__main__":
    main()
