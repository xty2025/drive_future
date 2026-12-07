#!/usr/bin/env bash
# Loop Evolution（plan v2）本机单卡冒烟：run_training.py + loop_evolution_training。
# 官方 global batch 64：16 卡 × batch4。单卡等效 batch4 × 累积16，agent.num_gpus=16
# 保持调度器 global=64、lr=2e-4、T_max 与官方一致（官方调度器只算 batch×num_gpus）。
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${DRIVOR_PYTHON:-/mnt/zhaozc_workspace/envs/drivor/bin/python}"

export NAVSIM_DEVKIT_ROOT="$ROOT"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-$ROOT/exp}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-$ROOT/dataset}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$OPENSCENE_DATA_ROOT/maps}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export PYTHONPATH="$ROOT:$ROOT/nuplan-devkit${PYTHONPATH:+:$PYTHONPATH}"
export HYDRA_FULL_ERROR=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export HF_HUB_OFFLINE=1
cd "$ROOT"

exec "$PY" navsim/planning/script/run_training.py \
    --config-name loop_evolution_training \
    "experiment_name=${EXPERIMENT_NAME:-drivor_loop_evolution_smoke}" \
    ++trainer.params.devices=1 trainer.params.num_nodes=1 \
    "trainer.params.accumulate_grad_batches=${DRIVOR_SMOKE_ACCUM:-16}" \
    "dataloader.params.batch_size=${DRIVOR_SMOKE_BATCH:-4}" \
    "dataloader.params.num_workers=${DRIVOR_NUM_WORKERS:-2}" \
    "train_test_split.scene_filter.max_scenes=${DRIVOR_SMOKE_SCENES:-128}" \
    "trainer.params.limit_train_batches=${DRIVOR_SMOKE_TRAIN_BATCHES:-32}" \
    "trainer.params.limit_val_batches=${DRIVOR_SMOKE_VAL_BATCHES:-2}" \
    "trainer.params.max_epochs=${DRIVOR_SMOKE_EPOCHS:-1}" \
    "$@"