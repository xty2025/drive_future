#!/usr/bin/env bash
# Shared by Method17's two full-data presets; existing half entries are separate.
case "${DRIVOR_METHOD17_SCOPE}" in
    navtrain)
        export DRIVOR_TRAINING_ENTRY=run_training.py
        DRIVOR_METHOD17_DATASET_SIZE=85109 ;;
    trainval)
        export DRIVOR_TRAINING_ENTRY=run_training_full.py
        DRIVOR_METHOD17_DATASET_SIZE=103288 ;;
    *) printf 'Expected navtrain or trainval, got %s\n' "${DRIVOR_METHOD17_SCOPE}" >&2; exit 2 ;;
esac
DRIVOR_METHOD17_COMMON_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DRIVOR_METHOD17_ROOT="$(cd -- "${DRIVOR_METHOD17_COMMON_DIR}/../.." && pwd)"
DRIVOR_METHOD17_PROJECT="$(cd -- "${DRIVOR_METHOD17_ROOT}/.." && pwd)"
export DRIVOR_TRAINING_CONFIG="method17_${DRIVOR_METHOD17_SCOPE}"
export DRIVOR_PYTHON="${DRIVOR_PYTHON:-/cpfs29jb/data/zhaozc/miniconda3/envs/drive_future/bin/python}"
export NAVSIM_EXP_ROOT="${DRIVOR_METHOD17_OUTPUT_ROOT:-${DRIVOR_METHOD17_ROOT}/exp/method17_full_data}"
export SUBSCORE_PATH="${NAVSIM_EXP_ROOT}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-${DRIVOR_METHOD17_PROJECT}/data/navsim}"
export NAVSIM_METRIC_CACHE_PATH="${NAVSIM_METRIC_CACHE_PATH:-${DRIVOR_METHOD17_PROJECT}/data/metric_cache_navtrain}"
export NAVSIM_TEST_METRIC_CACHE_PATH="${NAVSIM_TEST_METRIC_CACHE_PATH:-${DRIVOR_METHOD17_PROJECT}/data/metric_cache_navtest}"
export DRIVOR_DIVERSE8_FRAMES_ROOT="${DRIVOR_DIVERSE8_FRAMES_ROOT:-${DRIVOR_METHOD17_ROOT}/exp/world4scorer_data/frames_diverse8}"
export NAVSIM_OSS_IMAGE_CACHE_DIR="${NAVSIM_OSS_IMAGE_CACHE_DIR-${DRIVOR_METHOD17_ROOT}/exp/oss_image_cache}"
export DRIVOR_RUN_ID="${DRIVOR_RUN_ID:-${PAI_JOB_ID:-method17_${DRIVOR_METHOD17_SCOPE}_seed2_run1}}"
DRIVOR_METHOD17_TRAIN_EXP="${DRIVOR_TRAIN_EXPERIMENT:-training_drivoR_method17_${DRIVOR_METHOD17_SCOPE}}"
DRIVOR_METHOD17_EVAL_EXP="${DRIVOR_EVAL_EXPERIMENT:-eval_navtest_drivoR_method17_${DRIVOR_METHOD17_SCOPE}}"
export DRIVOR_AUTO_RESUME="${DRIVOR_AUTO_RESUME:-false}"
export DRIVOR_PRECISION="${DRIVOR_PRECISION:-bf16-mixed}"
export DRIVOR_VAL_FP32=true
export DRIVOR_EVAL_PRECISION=32-true
