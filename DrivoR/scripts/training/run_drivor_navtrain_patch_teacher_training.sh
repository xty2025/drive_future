#!/usr/bin/env bash
set -euo pipefail
DRIVOR_PATCH_TEACHER_VARIANT="${1:?Specify experiment 1..7 or its variant name}"
shift
DRIVOR_PATCH_TEACHER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${DRIVOR_PATCH_TEACHER_DIR}/drivor_navtrain_patch_teacher_common.sh"
export DRIVOR_EXPERIMENT="${DRIVOR_PATCH_TEACHER_TRAIN_EXP}"
DRIVOR_PATCH_TEACHER_ARGS=()
for DRIVOR_PATCH_TEACHER_ARG in "$@"; do
    if [[ "${DRIVOR_PATCH_TEACHER_ARG}" != *=* ]]; then
        DRIVOR_PATCH_TEACHER_ARGS+=("${DRIVOR_PATCH_TEACHER_ARG}")
        continue
    fi
    DRIVOR_PATCH_TEACHER_KEY="${DRIVOR_PATCH_TEACHER_ARG%%=*}"
    DRIVOR_PATCH_TEACHER_KEY="${DRIVOR_PATCH_TEACHER_KEY#+}"
    DRIVOR_PATCH_TEACHER_KEY="${DRIVOR_PATCH_TEACHER_KEY#+}"
    case "${DRIVOR_PATCH_TEACHER_KEY}" in
        agent|train_test_split|cache_path|use_cache_without_dataset|runtime.scheduler_dataset_size_from_data|agent.scheduler_args.dataset_size|agent.config.action_dit.pretrained_path)
            continue ;;
    esac
    DRIVOR_PATCH_TEACHER_ARGS+=("${DRIVOR_PATCH_TEACHER_ARG}")
done
exec bash "${DRIVOR_PATCH_TEACHER_DIR}/run_drivor_training.sh" \
    "agent=${DRIVOR_PATCH_TEACHER_AGENT}" train_test_split=navtrain \
    cache_path=null use_cache_without_dataset=false \
    ++runtime.scheduler_dataset_size_from_data=true agent.scheduler_args.dataset_size=85109 \
    agent.config.action_dit.pretrained_path=null \
    agent.config.long_trajectory_additional_poses=0 agent.config.multi_gt.enabled=false \
    agent.config.num_scene_tokens=0 agent.config.visual_feature_mode=native_patches \
    trainer.params.strategy=ddp "trainer.params.precision=${DRIVOR_PRECISION}" \
    "${DRIVOR_PATCH_TEACHER_ARGS[@]}" --config-name="${DRIVOR_TRAINING_CONFIG}"
