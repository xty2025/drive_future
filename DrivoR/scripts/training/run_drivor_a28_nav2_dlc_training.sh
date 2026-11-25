#!/usr/bin/env bash
set -euo pipefail

# DLC PyTorch task: 8 nodes, 8 GPUs per node, one shell launch per node.
# Batch 1 per GPU, no gradient accumulation: effective global batch 64.
DRIVOR_NAV2_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DRIVOR_NAV2_ROOT="$(cd -- "${DRIVOR_NAV2_SCRIPT_DIR}/../.." && pwd)"
DRIVOR_NAV2_PROJECT="$(cd -- "${DRIVOR_NAV2_ROOT}/.." && pwd)"

export NNODES=8
export NPROC_PER_NODE=8
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export DRIVOR_PYTHON="${DRIVOR_PYTHON:-/cpfs29jb/data/zhaozc/miniconda3/envs/drive_future/bin/python}"
export DRIVOR_TRAINING_ENTRY=run_training.py
export DRIVOR_TRAINING_CONFIG=a28_nav2_official
export DRIVOR_EXPERIMENT=training_drivoR_a28_nav2_official_10epochs
# All nodes must share the same run ID; use DLC's job ID instead of a timestamp.
export DRIVOR_RUN_ID="${DRIVOR_RUN_ID:-${PAI_JOB_ID:-a28_nav2_seed2_64gpu_run1}}"
export NAVSIM_EXP_ROOT="${DRIVOR_A28_NAV2_OUTPUT_ROOT:-${DRIVOR_NAV2_ROOT}/exp/a28_navsim_v2}"
export SUBSCORE_PATH="${NAVSIM_EXP_ROOT}"
export OPENSCENE_DATA_ROOT="${DRIVOR_NAV2_PROJECT}/data/navsim"
export NAVSIM_METRIC_CACHE_PATH="${DRIVOR_NAV2_PROJECT}/data/metric_cache_navtrain"
export NAVSIM_TEST_METRIC_CACHE_PATH="${DRIVOR_NAV2_PROJECT}/data/metric_cache_navtest"
export DRIVOR_DINOV3_VITL_WEIGHTS="${DRIVOR_NAV2_ROOT}/weights/dinov3/vitl16/model.safetensors"
export DRIVOR_DIVERSE8_FRAMES_ROOT="${DRIVOR_NAV2_ROOT}/exp/world4scorer_data/frames_diverse8"
export NAVSIM_OSS_IMAGE_CACHE_DIR="${DRIVOR_NAV2_ROOT}/exp/oss_image_cache"
export DRIVOR_AUTO_RESUME=false
export DRIVOR_NUM_WORKERS=2
export DRIVOR_PREFETCH_FACTOR=1
export DRIVOR_CPU_THREADS=1
export NAVSIM_ORACLE_WORKERS=1
export DRIVOR_PRECISION=bf16-mixed
export DRIVOR_VAL_FP32=true
export DRIVOR_CONSOLE_LOG_INTERVAL=8

exec bash "${DRIVOR_NAV2_SCRIPT_DIR}/run_drivor_training.sh" \
    agent=drivoR_a28_nav2_official \
    train_test_split=navtrain \
    trainer.params.max_epochs=10 \
    trainer.params.accumulate_grad_batches=1 \
    trainer.params.num_nodes=8 \
    trainer.params.devices=8 \
    dataloader.params.batch_size=1 \
    agent.num_gpus=64 \
    agent.accumulate_grad_batches=1 \
    agent.config.long_trajectory_additional_poses=0 \
    agent.config.future_register.init_checkpoint=null \
    agent.checkpoint_path= \
    auto_resume=false train_ckpt_path=null runtime.require_resume=false \
    runtime.training_data_scope=navtrain \
    runtime.validation_is_training_subset=false \
    ++runtime.scheduler_dataset_size_from_data=true \
    "$@"
