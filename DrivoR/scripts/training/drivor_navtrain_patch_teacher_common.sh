#!/usr/bin/env bash
# Seven pretrained future-patch teachers on full train-only navtrain.
case "${DRIVOR_PATCH_TEACHER_VARIANT}" in
    1|dinov2_ema) DRIVOR_PATCH_TEACHER_VARIANT=dinov2_ema ;;
    2|dinov2_frozen) DRIVOR_PATCH_TEACHER_VARIANT=dinov2_frozen ;;
    3|sam3_frozen) DRIVOR_PATCH_TEACHER_VARIANT=sam3_frozen ;;
    4|sam1_frozen) DRIVOR_PATCH_TEACHER_VARIANT=sam1_frozen ;;
    5|vjepa2_frozen) DRIVOR_PATCH_TEACHER_VARIANT=vjepa2_frozen ;;
    6|vjepa21_frozen) DRIVOR_PATCH_TEACHER_VARIANT=vjepa21_frozen ;;
    7|dinov3_frozen) DRIVOR_PATCH_TEACHER_VARIANT=dinov3_frozen ;;
    *) printf 'Expected 1..7 or a documented patch-teacher variant, got %s\n' "${DRIVOR_PATCH_TEACHER_VARIANT}" >&2; exit 2 ;;
esac
DRIVOR_PATCH_TEACHER_COMMON_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DRIVOR_PATCH_TEACHER_ROOT="$(cd -- "${DRIVOR_PATCH_TEACHER_COMMON_DIR}/../.." && pwd)"
DRIVOR_PATCH_TEACHER_PROJECT="$(cd -- "${DRIVOR_PATCH_TEACHER_ROOT}/.." && pwd)"
DRIVOR_PATCH_TEACHER_AGENT="drivoR_navtrain_patch_teacher_${DRIVOR_PATCH_TEACHER_VARIANT}"
export DRIVOR_TRAINING_ENTRY=run_training.py
export DRIVOR_TRAINING_CONFIG="navtrain_patch_teacher_${DRIVOR_PATCH_TEACHER_VARIANT}"
export DRIVOR_PYTHON="${DRIVOR_PYTHON:-/cpfs29jb/data/zhaozc/miniconda3/envs/drive_future/bin/python}"
export NAVSIM_EXP_ROOT="${DRIVOR_NAVTRAIN_PATCH_TEACHER_OUTPUT_ROOT:-${DRIVOR_PATCH_TEACHER_ROOT}/exp/navtrain_patch_teacher}"
export SUBSCORE_PATH="${NAVSIM_EXP_ROOT}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-${DRIVOR_PATCH_TEACHER_PROJECT}/data/navsim}"
export NAVSIM_METRIC_CACHE_PATH="${NAVSIM_METRIC_CACHE_PATH:-${DRIVOR_PATCH_TEACHER_PROJECT}/data/metric_cache_navtrain}"
export NAVSIM_TEST_METRIC_CACHE_PATH="${NAVSIM_TEST_METRIC_CACHE_PATH:-${DRIVOR_PATCH_TEACHER_PROJECT}/data/metric_cache_navtest}"
export DRIVOR_DIVERSE8_FRAMES_ROOT="${DRIVOR_DIVERSE8_FRAMES_ROOT:-${DRIVOR_PATCH_TEACHER_ROOT}/exp/world4scorer_data/frames_diverse8}"
export NAVSIM_OSS_IMAGE_CACHE_DIR="${NAVSIM_OSS_IMAGE_CACHE_DIR-${DRIVOR_PATCH_TEACHER_ROOT}/exp/oss_image_cache}"
export DRIVOR_RUN_ID="${DRIVOR_RUN_ID:-${PAI_JOB_ID:-navtrain_patch_teacher_${DRIVOR_PATCH_TEACHER_VARIANT}_seed2_run1}}"
DRIVOR_PATCH_TEACHER_TRAIN_EXP="${DRIVOR_TRAIN_EXPERIMENT:-training_drivoR_navtrain_patch_teacher_${DRIVOR_PATCH_TEACHER_VARIANT}}"
DRIVOR_PATCH_TEACHER_EVAL_EXP="${DRIVOR_EVAL_EXPERIMENT:-eval_navtest_drivoR_navtrain_patch_teacher_${DRIVOR_PATCH_TEACHER_VARIANT}}"
export DRIVOR_AUTO_RESUME="${DRIVOR_AUTO_RESUME:-false}"
export DRIVOR_PRECISION="${DRIVOR_PRECISION:-bf16-mixed}"
export DRIVOR_VAL_FP32=true
export DRIVOR_EVAL_PRECISION=32-true
