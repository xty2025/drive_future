#!/usr/bin/env bash
# 官方 DrivoR NAVSIM-v1 基线：单节点 16 卡 DLC。
# 官方配置 4×A100×batch16 = global 64 → 16 卡 × batch4 × 累积1 = 64，
# lr=2e-4（sqrt(64/64)=1）、seed2、25 epochs、16-mixed，其余超参与官方 README 逐字一致。
# Lightning DDP 自行 spawn 16 进程，不要在外面再套 torchrun。
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${DRIVOR_PYTHON:-/mnt/zhaozc_workspace/envs/drivor/bin/python}"
GPUS="${NPROC_PER_NODE:-16}"
BATCH="${DRIVOR_BATCH_SIZE:-4}"
ACCUM="${DRIVOR_ACCUM_GRAD:-1}"
if (( GPUS * BATCH * ACCUM != 64 )); then
    printf 'global batch 必须保持 64：%s*%s*%s != 64\n' "$GPUS" "$BATCH" "$ACCUM" >&2
    exit 2
fi

export NAVSIM_DEVKIT_ROOT="$ROOT"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-$ROOT/exp}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-$ROOT/dataset}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$OPENSCENE_DATA_ROOT/maps}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export PYTHONPATH="$ROOT:$ROOT/nuplan-devkit${PYTHONPATH:+:$PYTHONPATH}"
export HYDRA_FULL_ERROR=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
cd "$ROOT"

exec "$PY" navsim/planning/script/run_training_full.py \
    agent=drivoR \
    "experiment_name=${EXPERIMENT_NAME:-training_drivoR_Nav1_official_16gpu_b64_25epochs}" \
    train_test_split=navtrain \
    cache_path=null use_cache_without_dataset=false \
    trainer.params.max_epochs=25 \
    dataloader.params.prefetch_factor=1 \
    "dataloader.params.batch_size=${BATCH}" \
    "dataloader.params.num_workers=${DRIVOR_NUM_WORKERS:-4}" \
    agent.lr_args.name=AdamW \
    agent.lr_args.base_lr=0.0002 \
    "agent.num_gpus=${GPUS}" \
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
    "++trainer.params.devices=${GPUS}" \
    trainer.params.num_nodes=1 \
    "trainer.params.accumulate_grad_batches=${ACCUM}" \
    "$@"