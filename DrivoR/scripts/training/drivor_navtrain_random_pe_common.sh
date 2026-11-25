#!/usr/bin/env bash
# Five original-width random Action-DiT presets on train-only navtrain.
case "${DRIVOR_RANDOM_PE_VARIANT}" in
    1|register) DRIVOR_RANDOM_PE_VARIANT=register ;;
    2|dino_patch4) DRIVOR_RANDOM_PE_VARIANT=dino_patch4 ;;
    3|vae_patch4) DRIVOR_RANDOM_PE_VARIANT=vae_patch4 ;;
    4|human_only) DRIVOR_RANDOM_PE_VARIANT=human_only ;;
    5|human_diverse8) DRIVOR_RANDOM_PE_VARIANT=human_diverse8 ;;
    *) printf 'Expected 1..5 or register/dino_patch4/vae_patch4/human_only/human_diverse8, got %s\n' "${DRIVOR_RANDOM_PE_VARIANT}" >&2; exit 2 ;;
esac
DRIVOR_RANDOM_PE_COMMON_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DRIVOR_RANDOM_PE_ROOT="$(cd -- "${DRIVOR_RANDOM_PE_COMMON_DIR}/../.." && pwd)"
DRIVOR_RANDOM_PE_PROJECT="$(cd -- "${DRIVOR_RANDOM_PE_ROOT}/.." && pwd)"
DRIVOR_RANDOM_PE_AGENT="drivoR_navtrain_random_pe_${DRIVOR_RANDOM_PE_VARIANT}"
export DRIVOR_TRAINING_ENTRY=run_training.py
export DRIVOR_TRAINING_CONFIG="navtrain_random_pe_${DRIVOR_RANDOM_PE_VARIANT}"
export DRIVOR_PYTHON="${DRIVOR_PYTHON:-/cpfs29jb/data/zhaozc/miniconda3/envs/drive_future/bin/python}"
export NAVSIM_EXP_ROOT="${DRIVOR_NAVTRAIN_RANDOM_PE_OUTPUT_ROOT:-${DRIVOR_RANDOM_PE_ROOT}/exp/navtrain_random_pe}"
export SUBSCORE_PATH="${NAVSIM_EXP_ROOT}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-${DRIVOR_RANDOM_PE_PROJECT}/data/navsim}"
export NAVSIM_METRIC_CACHE_PATH="${NAVSIM_METRIC_CACHE_PATH:-${DRIVOR_RANDOM_PE_PROJECT}/data/metric_cache_navtrain}"
export NAVSIM_TEST_METRIC_CACHE_PATH="${NAVSIM_TEST_METRIC_CACHE_PATH:-${DRIVOR_RANDOM_PE_PROJECT}/data/metric_cache_navtest}"
export DRIVOR_DIVERSE8_FRAMES_ROOT="${DRIVOR_DIVERSE8_FRAMES_ROOT:-${DRIVOR_RANDOM_PE_ROOT}/exp/world4scorer_data/frames_diverse8}"
export NAVSIM_OSS_IMAGE_CACHE_DIR="${NAVSIM_OSS_IMAGE_CACHE_DIR-${DRIVOR_RANDOM_PE_ROOT}/exp/oss_image_cache}"
export DRIVOR_RUN_ID="${DRIVOR_RUN_ID:-${PAI_JOB_ID:-navtrain_random_pe_${DRIVOR_RANDOM_PE_VARIANT}_seed2_run1}}"
DRIVOR_RANDOM_PE_TRAIN_EXP="${DRIVOR_TRAIN_EXPERIMENT:-training_drivoR_navtrain_random_pe_${DRIVOR_RANDOM_PE_VARIANT}}"
DRIVOR_RANDOM_PE_EVAL_EXP="${DRIVOR_EVAL_EXPERIMENT:-eval_navtest_drivoR_navtrain_random_pe_${DRIVOR_RANDOM_PE_VARIANT}}"
export DRIVOR_AUTO_RESUME="${DRIVOR_AUTO_RESUME:-false}"
export DRIVOR_PRECISION="${DRIVOR_PRECISION:-bf16-mixed}"
export DRIVOR_VAL_FP32=true
export DRIVOR_EVAL_PRECISION=32-true
