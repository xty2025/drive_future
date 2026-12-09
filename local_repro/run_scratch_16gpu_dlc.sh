#!/usr/bin/env bash
# From-scratch scaling comparison on single-node 16 GPUs (DLC). DrivoR vs DrivoR+Loop,
# identical full data / epochs / budget, NO warm-start, NO freeze. Run twice (once per
# agent) to measure whether the Loop gain grows with data scale (scaling validity).
# Usage: bash run_scratch_16gpu_dlc.sh <drivoR|drivoR_loop_evolution> [overrides...]
# Env: SCENES (empty=full navtrain), EPOCHS (25), EXPERIMENT_NAME (required).
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${DRIVOR_PYTHON:-/mnt/zhaozc_workspace/envs/drivor/bin/python}"
AGENT="${1:?agent: drivoR or drivoR_loop_evolution}"
shift
GPUS="${NPROC_PER_NODE:-16}"
BATCH="${DRIVOR_BATCH_SIZE:-4}"
ACCUM="${DRIVOR_ACCUM_GRAD:-1}"
if (( GPUS * BATCH * ACCUM != 64 )); then
    printf 'global batch must stay 64: %s*%s*%s != 64\n' "$GPUS" "$BATCH" "$ACCUM" >&2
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
SCENE_OVERRIDE=()
if [[ -n "${SCENES:-}" ]]; then
    SCENE_OVERRIDE=("train_test_split.scene_filter.max_scenes=${SCENES}" "agent.scheduler_args.dataset_size=${SCENES}")
fi
exec "$PY" navsim/planning/script/run_training.py \
    --config-name loop_evolution_training \
    "agent=${AGENT}" \
    "experiment_name=${EXPERIMENT_NAME:?set EXPERIMENT_NAME}" \
    "++trainer.params.devices=${GPUS}" trainer.params.num_nodes=1 \
    "dataloader.params.batch_size=${BATCH}" \
    "dataloader.params.num_workers=${DRIVOR_NUM_WORKERS:-4}" \
    "agent.num_gpus=${GPUS}" \
    "trainer.params.accumulate_grad_batches=${ACCUM}" \
    "trainer.params.max_epochs=${EPOCHS:-25}" \
    trainer.params.limit_val_batches=0 \
    ++agent.config.freeze_generator=false \
    trainer.params.strategy=ddp_find_unused_parameters_true \
    "${SCENE_OVERRIDE[@]}" \
    "$@"