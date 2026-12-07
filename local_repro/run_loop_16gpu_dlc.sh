#!/usr/bin/env bash
# Loop Evolution（plan v2）：单节点 16 卡 DLC 训练。
# global batch 64 = 16 卡 × batch4 × 累积1（与官方 DrivoR 总 batch 一致）；
# lr=2e-4、seed2、25 epochs、16-mixed、fit/val 冻结清单、auto_resume=false。
# 每 epoch 自带官方 FP32 val（真实 oracle PDMS）。Lightning DDP 自行 spawn，勿套 torchrun。
# 用法：bash run_loop_16gpu_dlc.sh [额外 Hydra 覆盖，如 agent.warmstart_path=/path/official.ckpt]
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

exec "$PY" navsim/planning/script/run_training.py \
    --config-name loop_evolution_training \
    "experiment_name=${EXPERIMENT_NAME:-drivor_loop_evolution_16gpu_b64_25epochs}" \
    "++trainer.params.devices=${GPUS}" \
    trainer.params.num_nodes=1 \
    "dataloader.params.batch_size=${BATCH}" \
    "dataloader.params.num_workers=${DRIVOR_NUM_WORKERS:-4}" \
    "agent.num_gpus=${GPUS}" \
    "trainer.params.accumulate_grad_batches=${ACCUM}" \
    agent.config.loop_evolution.freeze_generator=false \
    "$@"