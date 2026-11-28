#!/usr/bin/env bash
# Full-navtrain A28: independently frozen current/future Wan2.2 VAE encoders.
set -euo pipefail
export NNODES="${NNODES:-8}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
if [[ "${NNODES}" != 8 || "${NPROC_PER_NODE}" != 8 ]]; then
    printf '%s\n' 'This A28 experiment uses 8 nodes with 8 GPUs per node.' >&2
    exit 2
fi
export DRIVOR_AUTO_RESUME=false
export DRIVOR_REQUIRE_RESUME=false
export DRIVOR_RUN_ID="${DRIVOR_RUN_ID:-gapfill_a28_vae_both_frozen_patch4_seed2_${PAI_JOB_ID:-run1}}"
DRIVOR_DUAL_VAE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DRIVOR_DUAL_VAE_ARGS=()
for DRIVOR_DUAL_VAE_ARG in "$@"; do
    if [[ "${DRIVOR_DUAL_VAE_ARG}" == *=* ]]; then
        DRIVOR_DUAL_VAE_KEY="${DRIVOR_DUAL_VAE_ARG%%=*}"
        DRIVOR_DUAL_VAE_KEY="${DRIVOR_DUAL_VAE_KEY#+}"
        DRIVOR_DUAL_VAE_KEY="${DRIVOR_DUAL_VAE_KEY#+}"
        case "${DRIVOR_DUAL_VAE_KEY}" in
            seed|auto_resume|train_ckpt_path|runtime.require_resume|runtime.rank_seeded_training|agent.config.image_backbone.*|agent.config.visual_feature_mode|agent.config.proposal_num|agent.config.future_register.*|agent.config.pseudo_expert.weight)
                continue ;;
        esac
    fi
    DRIVOR_DUAL_VAE_ARGS+=("${DRIVOR_DUAL_VAE_ARG}")
done
exec bash "${DRIVOR_DUAL_VAE_DIR}/run_drivor_gapfill_train_eval.sh" a28_vae_both_frozen_patch4 \
    seed=2 auto_resume=false train_ckpt_path=null \
    runtime.require_resume=false runtime.rank_seeded_training=true \
    agent.config.proposal_num=64 agent.config.pseudo_expert.weight=0.5 \
    "${DRIVOR_DUAL_VAE_ARGS[@]}"
