#!/usr/bin/env bash
# 公平对照：官方 DrivoR 源码（agent=drivoR，64 提案、4 独立块 scorer）在与 loop 完全
# 相同的数据/预算/warm-start/冻结条件下过拟合。用于 loop vs baseline 同数据公平比较。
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
    agent=drivoR \
    "experiment_name=${EXPERIMENT_NAME:-drivor_baseline_overfit}" \
    ++trainer.params.devices=1 trainer.params.num_nodes=1 \
    "trainer.params.accumulate_grad_batches=${DRIVOR_SMOKE_ACCUM:-4}" \
    "dataloader.params.batch_size=${DRIVOR_SMOKE_BATCH:-4}" \
    "dataloader.params.num_workers=${DRIVOR_NUM_WORKERS:-2}" \
    "train_test_split.scene_filter.max_scenes=${DRIVOR_SMOKE_SCENES:-256}" \
    "trainer.params.limit_train_batches=${DRIVOR_SMOKE_TRAIN_BATCHES:-1.0}" \
    "trainer.params.limit_val_batches=${DRIVOR_SMOKE_VAL_BATCHES:-0}" \
    "trainer.params.max_epochs=${DRIVOR_SMOKE_EPOCHS:-25}" \
    "agent.num_gpus=${DRIVOR_NUM_GPUS:-4}" \
    "agent.scheduler_args.dataset_size=${DRIVOR_DATASET_SIZE:-256}" \
    ++agent.config.freeze_generator=true \
    "++agent.warmstart_path=${WARMSTART:-/mnt/zhaozc_workspace/official_DrivoR_clean/data_runtime/drivor_clean_16gpu_50epoch_20261008/lightning_logs/version_0/checkpoints/last.ckpt}" \
    "$@"