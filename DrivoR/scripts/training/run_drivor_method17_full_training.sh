#!/usr/bin/env bash
set -euo pipefail
DRIVOR_METHOD17_SCOPE="${1:?Specify navtrain or trainval}"
shift
DRIVOR_METHOD17_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${DRIVOR_METHOD17_DIR}/drivor_method17_full_common.sh"
export DRIVOR_EXPERIMENT="${DRIVOR_METHOD17_TRAIN_EXP}"
DRIVOR_METHOD17_ARGS=()
for DRIVOR_METHOD17_ARG in "$@"; do
    DRIVOR_METHOD17_KEY="${DRIVOR_METHOD17_ARG%%=*}"
    DRIVOR_METHOD17_KEY="${DRIVOR_METHOD17_KEY#+}"
    DRIVOR_METHOD17_KEY="${DRIVOR_METHOD17_KEY#+}"
    case "${DRIVOR_METHOD17_KEY}" in
        agent|train_test_split|cache_path|use_cache_without_dataset|runtime.scheduler_dataset_size_from_data|agent.scheduler_args.dataset_size)
            continue ;;
    esac
    DRIVOR_METHOD17_ARGS+=("${DRIVOR_METHOD17_ARG}")
done
exec bash "${DRIVOR_METHOD17_DIR}/run_drivor_training.sh" \
    agent=drivoR_method17 train_test_split=navtrain cache_path=null use_cache_without_dataset=false \
    ++runtime.scheduler_dataset_size_from_data=true \
    "agent.scheduler_args.dataset_size=${DRIVOR_METHOD17_DATASET_SIZE}" \
    agent.config.long_trajectory_additional_poses=0 agent.config.multi_gt.enabled=false \
    agent.config.num_scene_tokens=0 agent.config.visual_feature_mode=native_patches \
    trainer.params.strategy=ddp "trainer.params.precision=${DRIVOR_PRECISION}" \
    "${DRIVOR_METHOD17_ARGS[@]}" --config-name="${DRIVOR_TRAINING_CONFIG}"
