#!/usr/bin/env bash
# From-scratch fair comparison: DrivoR vs DrivoR+Loop, identical data/epochs/budget,
# NO warm-start, NO freeze (everything trains from random init). If Loop > DrivoR on
# unseen navtest, the Loop method itself is effective. Usage:
#   bash run_scratch.sh <drivoR|drivoR_loop_evolution> [Hydra overrides...]
# Env: SCENES (768), EPOCHS (25), LR (0.0002), BATCH (4), ACCUM (4), NUM_GPUS (4),
#      EXPERIMENT_NAME (required).
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${DRIVOR_PYTHON:-/mnt/zhaozc_workspace/envs/drivor/bin/python}"
AGENT="${1:?agent: drivoR or drivoR_loop_evolution}"
shift
SCENES="${SCENES:-768}"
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
    "agent=${AGENT}" \
    "experiment_name=${EXPERIMENT_NAME:?set EXPERIMENT_NAME}" \
    ++trainer.params.devices=1 trainer.params.num_nodes=1 \
    "trainer.params.accumulate_grad_batches=${ACCUM:-4}" \
    "dataloader.params.batch_size=${BATCH:-4}" \
    "dataloader.params.num_workers=${DRIVOR_NUM_WORKERS:-3}" \
    "train_test_split.scene_filter.max_scenes=${SCENES}" \
    trainer.params.limit_train_batches=1.0 trainer.params.limit_val_batches=0 \
    "trainer.params.max_epochs=${EPOCHS:-25}" \
    "agent.num_gpus=${NUM_GPUS:-4}" \
    "agent.scheduler_args.dataset_size=${SCENES}" \
    "agent.lr_args.base_lr=${LR:-0.0002}" \
    ++agent.config.freeze_generator=false \
    trainer.params.strategy=ddp_find_unused_parameters_true \
    "$@"