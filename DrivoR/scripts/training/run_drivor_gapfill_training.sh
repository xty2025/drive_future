#!/usr/bin/env bash
set -euo pipefail
DRIVOR_GAPFILL_VARIANT="${1:?Specify 1, 2, 4, 5, half_a28 or a variant name}"
shift
DRIVOR_GAPFILL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${DRIVOR_GAPFILL_DIR}/drivor_gapfill_common.sh"
export DRIVOR_EXPERIMENT="${DRIVOR_GAPFILL_TRAIN_EXP}"
DRIVOR_GAPFILL_ARGS=()
if [[ -n "${DRIVOR_GAPFILL_PROPOSAL_COUNT}" ]]; then
    DRIVOR_GAPFILL_ARGS+=("agent.config.proposal_num=${DRIVOR_GAPFILL_PROPOSAL_COUNT}")
fi
for DRIVOR_GAPFILL_ARG in "$@"; do
    if [[ "${DRIVOR_GAPFILL_ARG}" == *=* ]]; then
        DRIVOR_GAPFILL_KEY="${DRIVOR_GAPFILL_ARG%%=*}"
        DRIVOR_GAPFILL_KEY="${DRIVOR_GAPFILL_KEY#+}"
        DRIVOR_GAPFILL_KEY="${DRIVOR_GAPFILL_KEY#+}"
        if [[ "${DRIVOR_GAPFILL_KEY}" == agent.config.proposal_num && -n "${DRIVOR_GAPFILL_PROPOSAL_COUNT}" ]]; then
            continue
        fi
        if [[ "${DRIVOR_GAPFILL_VARIANT}" == a28_current_registers ]]; then
            case "${DRIVOR_GAPFILL_KEY}" in
                agent.config.visual_feature_mode|agent.config.num_scene_tokens) continue ;;
            esac
        fi
        case "${DRIVOR_GAPFILL_KEY}" in
            agent|train_test_split|cache_path|use_cache_without_dataset|runtime.training_data_scope|runtime.validation_is_training_subset|runtime.scheduler_dataset_size_from_data|agent.scheduler_args.dataset_size|agent.config.action_dit.pretrained_path)
                continue ;;
        esac
    fi
    DRIVOR_GAPFILL_ARGS+=("${DRIVOR_GAPFILL_ARG}")
done
exec bash "${DRIVOR_GAPFILL_DIR}/run_drivor_training.sh" \
    "agent=${DRIVOR_GAPFILL_AGENT}" "train_test_split=${DRIVOR_GAPFILL_SPLIT}" \
    cache_path=null use_cache_without_dataset=false \
    "runtime.training_data_scope=${DRIVOR_GAPFILL_DATA_SCOPE}" "runtime.validation_is_training_subset=${DRIVOR_GAPFILL_VALIDATION_SUBSET}" \
    ++runtime.scheduler_dataset_size_from_data=true "agent.scheduler_args.dataset_size=${DRIVOR_GAPFILL_SAMPLES}" \
    "agent.config.action_dit.pretrained_path=${DRIVOR_GAPFILL_PRETRAINED}" \
    agent.config.long_trajectory_additional_poses=0 agent.config.multi_gt.enabled=false \
    agent.config.num_scene_tokens=0 "agent.config.visual_feature_mode=${DRIVOR_GAPFILL_VISUAL_FEATURE_MODE}" \
    "trainer.params.strategy=${DRIVOR_GAPFILL_STRATEGY}" "trainer.params.precision=${DRIVOR_PRECISION}" \
    "${DRIVOR_GAPFILL_ARGS[@]}"
