#!/usr/bin/env bash
set -euo pipefail
DRIVOR_PATCH_TEACHER_VARIANT="${1:?Specify experiment 1..7 or its variant name}"
DRIVOR_PATCH_TEACHER_CHECKPOINT="${2:?Specify a checkpoint from this experiment}"
shift 2
DRIVOR_PATCH_TEACHER_EVAL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${DRIVOR_PATCH_TEACHER_EVAL_DIR}/../training/drivor_navtrain_patch_teacher_common.sh"
export DRIVOR_EXPERIMENT="${DRIVOR_PATCH_TEACHER_EVAL_EXP}"
export DRIVOR_EVAL_WORKER="${DRIVOR_EVAL_WORKER:-single_machine_thread_pool}"
export DRIVOR_SCORE_WORKERS="${DRIVOR_SCORE_WORKERS:-32}"
DRIVOR_PATCH_TEACHER_EVAL_ARGS=()
for DRIVOR_PATCH_TEACHER_ARG in "$@"; do
    if [[ "${DRIVOR_PATCH_TEACHER_ARG}" != *=* ]]; then
        DRIVOR_PATCH_TEACHER_EVAL_ARGS+=("${DRIVOR_PATCH_TEACHER_ARG}")
        continue
    fi
    DRIVOR_PATCH_TEACHER_KEY="${DRIVOR_PATCH_TEACHER_ARG%%=*}"
    DRIVOR_PATCH_TEACHER_KEY="${DRIVOR_PATCH_TEACHER_KEY#+}"
    DRIVOR_PATCH_TEACHER_KEY="${DRIVOR_PATCH_TEACHER_KEY#+}"
    case "${DRIVOR_PATCH_TEACHER_KEY}" in
        agent|agent.config.action_dit.pretrained_path|trainer.params.precision|seed) continue ;;
    esac
    DRIVOR_PATCH_TEACHER_EVAL_ARGS+=("${DRIVOR_PATCH_TEACHER_ARG}")
done
exec bash "${DRIVOR_PATCH_TEACHER_EVAL_DIR}/run_drivor_pdm_score_evaluation.sh" "${DRIVOR_PATCH_TEACHER_CHECKPOINT}" \
    "agent=${DRIVOR_PATCH_TEACHER_AGENT}" agent.config.action_dit.pretrained_path=null \
    trainer.params.precision=32-true dataloader.params.batch_size=1 seed=2 \
    "${DRIVOR_PATCH_TEACHER_EVAL_ARGS[@]}"
