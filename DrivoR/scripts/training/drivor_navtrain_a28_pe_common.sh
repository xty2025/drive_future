#!/usr/bin/env bash
# Full-navtrain pretrained A28 with learned Action PE and no DiT RoPE.
DRIVOR_A28_PE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DRIVOR_A28_PE_ROOT="$(cd -- "${DRIVOR_A28_PE_DIR}/../.." && pwd)"
DRIVOR_A28_PE_PROJECT="$(cd -- "${DRIVOR_A28_PE_ROOT}/.." && pwd)"
DRIVOR_A28_PE_AGENT=drivoR_navtrain_a28_learned_pe_no_rope
DRIVOR_A28_PE_PRETRAINED=/cpfs29jb/data/zhaozc/project/FastWam_re/checkpoints/ActionDiT_linear_interp_Wan22_alphascale_256hdim_1024ffn_3outdim.pt
export DRIVOR_TRAINING_ENTRY=run_training.py
export DRIVOR_TRAINING_CONFIG=navtrain_a28_learned_pe_no_rope
export DRIVOR_PYTHON="${DRIVOR_PYTHON:-/cpfs29jb/data/zhaozc/miniconda3/envs/drive_future/bin/python}"
export NAVSIM_EXP_ROOT="${DRIVOR_A28_PE_OUTPUT_ROOT:-${DRIVOR_A28_PE_ROOT}/exp/navtrain_a28_position}"
export SUBSCORE_PATH="${NAVSIM_EXP_ROOT}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-${DRIVOR_A28_PE_PROJECT}/data/navsim}"
export NAVSIM_METRIC_CACHE_PATH="${NAVSIM_METRIC_CACHE_PATH:-${DRIVOR_A28_PE_PROJECT}/data/metric_cache_navtrain}"
export NAVSIM_TEST_METRIC_CACHE_PATH="${NAVSIM_TEST_METRIC_CACHE_PATH:-${DRIVOR_A28_PE_PROJECT}/data/metric_cache_navtest}"
export DRIVOR_DIVERSE8_FRAMES_ROOT="${DRIVOR_DIVERSE8_FRAMES_ROOT:-${DRIVOR_A28_PE_ROOT}/exp/world4scorer_data/frames_diverse8}"
export NAVSIM_OSS_IMAGE_CACHE_DIR="${NAVSIM_OSS_IMAGE_CACHE_DIR-${DRIVOR_A28_PE_ROOT}/exp/oss_image_cache}"
export DRIVOR_RUN_ID="${DRIVOR_RUN_ID:-${PAI_JOB_ID:-navtrain_a28_learned_pe_no_rope_seed2_run1}}"
DRIVOR_A28_PE_TRAIN_EXP="${DRIVOR_TRAIN_EXPERIMENT:-training_drivoR_navtrain_a28_learned_pe_no_rope}"
DRIVOR_A28_PE_EVAL_EXP="${DRIVOR_EVAL_EXPERIMENT:-eval_navtest_drivoR_navtrain_a28_learned_pe_no_rope}"
export DRIVOR_AUTO_RESUME="${DRIVOR_AUTO_RESUME:-false}"
export DRIVOR_PRECISION="${DRIVOR_PRECISION:-bf16-mixed}"
export DRIVOR_VAL_FP32=true
export DRIVOR_EVAL_PRECISION=32-true
