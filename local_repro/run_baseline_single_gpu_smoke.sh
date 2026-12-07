#!/usr/bin/env bash
# 官方 DrivoR (valeoai@fc6e5aa) NAVSIM-v1 基线：本机单卡冒烟。
# 官方配置 = 4×A100 × batch16 × 累积1 = global 64，lr 2e-4（sqrt 缩放），seed2，25 epochs。
# 官方调度器只算 batch_size × num_gpus（不含累积），故单卡等效：
#   batch16 × 累积4 × devices1，agent.num_gpus=4 → 调度器 global=64、T_max 与官方逐式一致。
# 显存不足时改 DRIVOR_SMOKE_BATCH=8 并自动配 num_gpus=8/累积8（global 仍 64）。
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${DRIVOR_PYTHON:-/mnt/zhaozc_workspace/envs/drivor/bin/python}"
BATCH="${DRIVOR_SMOKE_BATCH:-16}"
case "$BATCH" in
    16) NGPU=4; ACCUM=4 ;;
    8)  NGPU=8; ACCUM=8 ;;
    4)  NGPU=16; ACCUM=16 ;;
    *) echo 'DRIVOR_SMOKE_BATCH 只能是 16/8/4' >&2; exit 2 ;;
esac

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

exec "$PY" navsim/planning/script/run_training_full.py \
    agent=drivoR \
    "experiment_name=${EXPERIMENT_NAME:-drivor_official_baseline_smoke}" \
    train_test_split=navtrain \
    cache_path=null use_cache_without_dataset=false \
    trainer.params.max_epochs=25 \
    dataloader.params.prefetch_factor=1 \
    "dataloader.params.batch_size=${BATCH}" \
    "dataloader.params.num_workers=${DRIVOR_NUM_WORKERS:-2}" \
    agent.lr_args.name=AdamW \
    agent.lr_args.base_lr=0.0002 \
    "agent.num_gpus=${NGPU}" \
    agent.progress_bar=false \
    agent.config.refiner_ls_values=0.0 \
    agent.config.image_backbone.focus_front_cam=false \
    agent.config.one_token_per_traj=true \
    agent.config.refiner_num_heads=1 \
    agent.config.tf_d_model=256 \
    agent.config.tf_d_ffn=1024 \
    agent.config.area_pred=false \
    agent.config.agent_pred=false \
    agent.config.ref_num=4 \
    agent.loss.prev_weight=0.0 \
    agent.config.long_trajectory_additional_poses=2 \
    seed=2 \
    ++trainer.params.devices=1 trainer.params.num_nodes=1 \
    "trainer.params.accumulate_grad_batches=${ACCUM}" \
    "train_test_split.scene_filter.max_scenes=${DRIVOR_SMOKE_SCENES:-256}" \
    "trainer.params.limit_train_batches=${DRIVOR_SMOKE_TRAIN_BATCHES:-8}" \
    "trainer.params.limit_val_batches=${DRIVOR_SMOKE_VAL_BATCHES:-2}" \
    "$@"