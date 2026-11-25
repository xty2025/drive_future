#!/usr/bin/env bash
# Full-navtrain A28: current native DINOv3 Q/V LoRA32 and same-size future EMA.
set -euo pipefail
DRIVOR_SCALE_CASE="${1:?Specify 1/s, 2/b, or 3/h (official H+)}"
shift
case "${DRIVOR_SCALE_CASE}" in
    1|s|S|a28_dinov3_vits_ema)
        DRIVOR_SCALE_VARIANT=a28_dinov3_vits_ema
        DRIVOR_SCALE_MODEL=dinov3_vits16
        DRIVOR_SCALE_WEIGHTS="${DRIVOR_DINOV3_VITS_WEIGHTS:-weights/dinov3/vits16/model.safetensors}" ;;
    2|b|B|a28_dinov3_vitb_ema)
        DRIVOR_SCALE_VARIANT=a28_dinov3_vitb_ema
        DRIVOR_SCALE_MODEL=dinov3_vitb16
        DRIVOR_SCALE_WEIGHTS="${DRIVOR_DINOV3_VITB_WEIGHTS:-weights/dinov3/vitb16/model.safetensors}" ;;
    3|h|H|hplus|H+|a28_dinov3_vithplus_ema)
        DRIVOR_SCALE_VARIANT=a28_dinov3_vithplus_ema
        DRIVOR_SCALE_MODEL=dinov3_vith16plus
        DRIVOR_SCALE_WEIGHTS="${DRIVOR_DINOV3_VITHPLUS_WEIGHTS:-weights/dinov3/vith16plus/model.safetensors}" ;;
    *) printf 'Expected s, b or h (official H+); got %s\n' "${DRIVOR_SCALE_CASE}" >&2; exit 2 ;;
esac
export NNODES="${NNODES:-8}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
if [[ "${NNODES}" != 8 || "${NPROC_PER_NODE}" != 8 ]]; then
    printf '%s\n' 'These A28 experiments use 8 nodes with 8 GPUs per node.' >&2
    exit 2
fi
export DRIVOR_RUN_ID="${DRIVOR_RUN_ID:-gapfill_${DRIVOR_SCALE_VARIANT}_seed2_${PAI_JOB_ID:-run1}}"
export DRIVOR_AUTO_RESUME=false
export DRIVOR_REQUIRE_RESUME=false
DRIVOR_SCALE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DRIVOR_SCALE_ARGS=()
for DRIVOR_SCALE_ARG in "$@"; do
    DRIVOR_SCALE_KEY="${DRIVOR_SCALE_ARG%%=*}"
    DRIVOR_SCALE_KEY="${DRIVOR_SCALE_KEY#+}"
    DRIVOR_SCALE_KEY="${DRIVOR_SCALE_KEY#+}"
    case "${DRIVOR_SCALE_KEY}" in
        seed|auto_resume|train_ckpt_path|runtime.require_resume|agent.config.image_backbone.*|agent.config.future_register.*|agent.config.visual_feature_mode|agent.config.num_scene_tokens|agent.config.proposal_num)
            continue ;;
    esac
    DRIVOR_SCALE_ARGS+=("${DRIVOR_SCALE_ARG}")
done
exec bash "${DRIVOR_SCALE_DIR}/run_drivor_gapfill_train_eval.sh" \
    "${DRIVOR_SCALE_VARIANT}" seed=2 auto_resume=false train_ckpt_path=null runtime.require_resume=false \
    "agent.config.image_backbone.model_name=${DRIVOR_SCALE_MODEL}" \
    "agent.config.image_backbone.model_weights=${DRIVOR_SCALE_WEIGHTS}" \
    agent.config.image_backbone.use_lora=true agent.config.image_backbone.lora_rank=32 \
    agent.config.image_backbone.finetune=false agent.config.visual_feature_mode=native_patches \
    agent.config.num_scene_tokens=0 agent.config.proposal_num=64 \
    "${DRIVOR_SCALE_ARGS[@]}"
