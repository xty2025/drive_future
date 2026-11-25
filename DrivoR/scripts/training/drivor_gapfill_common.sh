#!/usr/bin/env bash
# Preserve the original proposal numbers and accept the two original-width
# random-DiT future controls by their explicit variant names.
case "${DRIVOR_GAPFILL_VARIANT}" in
    1|original_random_rope) DRIVOR_GAPFILL_VARIANT=original_random_rope ;;
    2|original_pretrained_rope) DRIVOR_GAPFILL_VARIANT=original_pretrained_rope ;;
    4|method17_no_register) DRIVOR_GAPFILL_VARIANT=method17_no_register ;;
    5|method17_register_aux) DRIVOR_GAPFILL_VARIANT=method17_register_aux ;;
    half|half_a28) DRIVOR_GAPFILL_VARIANT=half_a28 ;;
    quarter|quarter_a28) DRIVOR_GAPFILL_VARIANT=quarter_a28 ;;
    original_random_no_register|original_random_register_aux) ;;
    original_pretrained_a23|original_pretrained_a27|original_pretrained_a29|original_pretrained_a30|wan21_1p3b|wan21_1p3b_repeat) ;;
    a28_frozen_future|a28_frozen_both|a28_dino_patch4|a28_dino_patch576|a28_vae_patch4|a28_dinov2_ema|a28_dinov2_frozen|a28_trainval) ;;
    a28_dinov2_frozen_patch4) ;;
    a28_vae_both_frozen_patch4) ;;
    a28_human_only_no_future) ;;
    a28_single_human_future_aux) ;;
    a28_full_vit_ema|a28_full_vit_frozen_future) ;;
    a28_no_dit_pretrain|a28_dit1024_pretrained) ;;
    a28_wan21_1p3b_vae_both_frozen_patch4) ;;
    a28_ltx_2b_vae_both_frozen_patch4|a28_cogvideox_2b_vae_both_frozen_patch4) ;;
    a28_block_diagonal) ;;
    a28_register_query_l1|a28_action_query_l1|a28_both_query_l1) ;;
    a28_register_avg1|a28_register_avg2) ;;
    a28_current_registers) ;;
    a28_current_patch1|a28_current_patch4|a28_current_patch16|a28_current_patch64) ;;
    a28_dinov2_ema_repeat|a28_vjepa21_both_ema_patch4_repeat) ;;
    a28_dinov3_vits_ema|a28_dinov3_vitb_ema|a28_dinov3_vithplus_ema) ;;
    a28_proposals16|a28_proposals32|a28_proposals128|a28_future_4s1hz|a28_future_2s2hz|a28_diverse2|a28_diverse4|a28_diverse16|a28_diverse32) ;;
    a28_proposals256|a28_proposals128_repeat|a28_proposals128_trainval) ;;
    a28_shared_vit|a28_repeat|a28_register_first|a28_bidirectional|a28_sam1_patch4|a28_sam3_patch4|a28_vjepa2_patch4|a28_vjepa21_patch4) ;;
    a28_d8_weight1|a28_dinov2_ema_patch4|a28_sam1_both_ema_patch4|a28_sam3_both_ema_patch4|a28_vjepa2_both_ema_patch4|a28_vjepa21_both_ema_patch4|a27_repeat) ;;
    *) printf 'Expected 1, 2, 4, 5, half_a28 or a documented variant; got %s\n' "${DRIVOR_GAPFILL_VARIANT}" >&2; exit 2 ;;
esac
# Candidate-count ablations pin the same value in training, val and final evaluation.
DRIVOR_GAPFILL_PROPOSAL_COUNT=
case "${DRIVOR_GAPFILL_VARIANT}" in
    a28_proposals16) DRIVOR_GAPFILL_PROPOSAL_COUNT=16 ;;
    a28_proposals32) DRIVOR_GAPFILL_PROPOSAL_COUNT=32 ;;
    a28_proposals128|a28_proposals128_repeat|a28_proposals128_trainval) DRIVOR_GAPFILL_PROPOSAL_COUNT=128 ;;
    a28_proposals256) DRIVOR_GAPFILL_PROPOSAL_COUNT=256 ;;
esac
DRIVOR_GAPFILL_VISUAL_FEATURE_MODE=native_patches
if [[ "${DRIVOR_GAPFILL_VARIANT}" == a28_current_registers ]]; then
    DRIVOR_GAPFILL_VISUAL_FEATURE_MODE=native_registers
fi
DRIVOR_GAPFILL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DRIVOR_GAPFILL_ROOT="$(cd -- "${DRIVOR_GAPFILL_DIR}/../.." && pwd)"
DRIVOR_GAPFILL_PROJECT="$(cd -- "${DRIVOR_GAPFILL_ROOT}/.." && pwd)"
DRIVOR_GAPFILL_AGENT="drivoR_gapfill_${DRIVOR_GAPFILL_VARIANT}"
DRIVOR_GAPFILL_SPLIT=navtrain
DRIVOR_GAPFILL_SAMPLES=85109
DRIVOR_GAPFILL_PRETRAINED=null
DRIVOR_GAPFILL_STRATEGY=ddp
DRIVOR_GAPFILL_DEFAULT_PRECISION=bf16-mixed
DRIVOR_GAPFILL_ENTRY=run_training.py
DRIVOR_GAPFILL_VALIDATION_SUBSET=false
case "${DRIVOR_GAPFILL_VARIANT}" in
    a28_no_dit_pretrain)
        DRIVOR_GAPFILL_PRETRAINED=null ;;
    a28_dit1024_pretrained)
        DRIVOR_GAPFILL_PRETRAINED=/cpfs29jb/data/zhaozc/project/FastWam_re/checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim_3outdim.pt ;;
    a28_ltx_2b_vae_both_frozen_patch4)
        DRIVOR_GAPFILL_PRETRAINED=/cpfs29jb/data/zhaozc/weight/Lightricks/LTX-Video/ltx-video-2b-v0.9.5.safetensors
        DRIVOR_GAPFILL_STRATEGY=deepspeed_stage_2
        DRIVOR_GAPFILL_DEFAULT_PRECISION=32-true ;;
    a28_cogvideox_2b_vae_both_frozen_patch4)
        DRIVOR_GAPFILL_PRETRAINED=/cpfs29jb/data/zhaozc/weight/zai-org/CogVideoX-2b
        DRIVOR_GAPFILL_STRATEGY=deepspeed_stage_2
        DRIVOR_GAPFILL_DEFAULT_PRECISION=32-true ;;
    wan21_1p3b|wan21_1p3b_repeat|a28_wan21_1p3b_vae_both_frozen_patch4)
        DRIVOR_GAPFILL_PRETRAINED=/cpfs29jb/data/zhaozc/project/FastWam_re/checkpoints/Wan-AI/Wan2.1-T2V-1.3B
        DRIVOR_GAPFILL_STRATEGY=deepspeed_stage_2
        DRIVOR_GAPFILL_DEFAULT_PRECISION=32-true ;;
    original_pretrained_rope|original_pretrained_a23|original_pretrained_a27|original_pretrained_a29|original_pretrained_a30|half_a28|quarter_a28|a27_repeat|a28_*)
        DRIVOR_GAPFILL_PRETRAINED=/cpfs29jb/data/zhaozc/project/FastWam_re/checkpoints/ActionDiT_linear_interp_Wan22_alphascale_256hdim_1024ffn_3outdim.pt ;;
esac
if [[ "${DRIVOR_GAPFILL_VARIANT}" == half_a28 ]]; then
    DRIVOR_GAPFILL_AGENT=drivoR_gapfill_original_pretrained_rope
    DRIVOR_GAPFILL_SPLIT=navtrain_half
    DRIVOR_GAPFILL_SAMPLES=42555
fi
if [[ "${DRIVOR_GAPFILL_VARIANT}" == quarter_a28 ]]; then
    DRIVOR_GAPFILL_AGENT=drivoR_gapfill_original_pretrained_rope
    DRIVOR_GAPFILL_SPLIT=navtrain_quarter
    DRIVOR_GAPFILL_SAMPLES=21278
fi
if [[ "${DRIVOR_GAPFILL_VARIANT}" == a28_trainval || "${DRIVOR_GAPFILL_VARIANT}" == a28_proposals128_trainval ]]; then
    DRIVOR_GAPFILL_ENTRY=run_training_full.py
    DRIVOR_GAPFILL_DATA_SCOPE=trainval
    DRIVOR_GAPFILL_SAMPLES=103288
    DRIVOR_GAPFILL_VALIDATION_SUBSET=true
else
    DRIVOR_GAPFILL_DATA_SCOPE="${DRIVOR_GAPFILL_SPLIT}"
fi
export DRIVOR_TRAINING_ENTRY="${DRIVOR_GAPFILL_ENTRY}"
export DRIVOR_TRAINING_CONFIG="gapfill_${DRIVOR_GAPFILL_VARIANT}"
export DRIVOR_PYTHON="${DRIVOR_PYTHON:-/cpfs29jb/data/zhaozc/miniconda3/envs/drive_future/bin/python}"
export NAVSIM_EXP_ROOT="${DRIVOR_GAPFILL_OUTPUT_ROOT:-${DRIVOR_GAPFILL_ROOT}/exp/action_dit_method17_gapfill}"
export SUBSCORE_PATH="${NAVSIM_EXP_ROOT}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-${DRIVOR_GAPFILL_PROJECT}/data/navsim}"
export NAVSIM_METRIC_CACHE_PATH="${NAVSIM_METRIC_CACHE_PATH:-${DRIVOR_GAPFILL_PROJECT}/data/metric_cache_navtrain}"
export NAVSIM_TEST_METRIC_CACHE_PATH="${NAVSIM_TEST_METRIC_CACHE_PATH:-${DRIVOR_GAPFILL_PROJECT}/data/metric_cache_navtest}"
export DRIVOR_DIVERSE8_FRAMES_ROOT="${DRIVOR_DIVERSE8_FRAMES_ROOT:-${DRIVOR_GAPFILL_ROOT}/exp/world4scorer_data/frames_diverse8}"
export NAVSIM_OSS_IMAGE_CACHE_DIR="${NAVSIM_OSS_IMAGE_CACHE_DIR-${DRIVOR_GAPFILL_ROOT}/exp/oss_image_cache}"
export DRIVOR_RUN_ID="${DRIVOR_RUN_ID:-${PAI_JOB_ID:-gapfill_${DRIVOR_GAPFILL_VARIANT}_seed2_run1}}"
DRIVOR_GAPFILL_TRAIN_EXP="training_drivoR_gapfill_${DRIVOR_GAPFILL_VARIANT}"
DRIVOR_GAPFILL_EVAL_EXP="eval_navtest_drivoR_gapfill_${DRIVOR_GAPFILL_VARIANT}"
export DRIVOR_AUTO_RESUME="${DRIVOR_AUTO_RESUME:-false}"
export DRIVOR_PRECISION="${DRIVOR_PRECISION:-${DRIVOR_GAPFILL_DEFAULT_PRECISION}}"
export DRIVOR_VAL_FP32=true
export DRIVOR_EVAL_PRECISION=32-true
