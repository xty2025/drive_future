#!/usr/bin/env bash
# 官方协议 navtest 评测（FP32、seed2、逐场景 batch1），基线与 Loop 版通用。
# 用法：bash run_navtest_eval.sh <drivoR|drivoR_loop_evolution> <checkpoint.ckpt> [Hydra覆盖...]
# navtest metric cache：NAVSIM_EXP_ROOT/metric_cache（软链到 official 全量缓存）。
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${DRIVOR_PYTHON:-/mnt/zhaozc_workspace/envs/drivor/bin/python}"
AGENT="${1:?agent: drivoR 或 drivoR_loop_evolution}"
CKPT="$(realpath -m -- "${2:?checkpoint path}")"
shift 2
[[ -f "$CKPT" ]] || { printf '找不到权重：%s\n' "$CKPT" >&2; exit 2; }
GPUS="${NPROC_PER_NODE:-16}"

export NAVSIM_DEVKIT_ROOT="$ROOT"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-$ROOT/exp}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-$ROOT/dataset}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$OPENSCENE_DATA_ROOT/maps}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export SUBSCORE_PATH="${SUBSCORE_PATH:-$NAVSIM_EXP_ROOT}"
export PYTHONPATH="$ROOT:$ROOT/nuplan-devkit${PYTHONPATH:+:$PYTHONPATH}"
export HYDRA_FULL_ERROR=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export HF_HUB_OFFLINE=1
# Fully offline: local weights/data/metric_cache, no network. Survives disconnect.
export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export TIMM_USE_OLD_CACHE=1 no_proxy="*" NO_PROXY="*"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"

# navtest 官方缓存（含 trajectory 的 official MetricCache，136 log / 12146 场景）
if [[ ! -e "$NAVSIM_EXP_ROOT/metric_cache" ]]; then
    ln -s /mnt/zhaozc_workspace/official_DrivoR_clean/data_runtime/drivor_official_navtest_full_cache_20261007/metric_cache \
        "$NAVSIM_EXP_ROOT/metric_cache"
fi
cd "$ROOT"

exec "$PY" navsim/planning/script/run_pdm_score_multi_gpu.py \
    "agent=${AGENT}" \
    train_test_split=navtest \
    "agent.checkpoint_path='${CKPT}'" \
    "experiment_name=${EXPERIMENT_NAME:-drivor_${AGENT}_navtest}" \
    "metric_cache_path=${NAVSIM_EXP_ROOT}/metric_cache" \
    ++seed=2 \
    dataloader.params.batch_size=1 \
    dataloader.params.num_workers="${DRIVOR_NUM_WORKERS:-4}" \
    "++trainer.params.devices=${GPUS}" \
    trainer.params.num_nodes=1 \
    trainer.params.precision=32-true \
    "$@"