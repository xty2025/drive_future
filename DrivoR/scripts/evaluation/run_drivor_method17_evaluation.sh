#!/usr/bin/env bash
set -euo pipefail
DRIVOR_METHOD17_SCOPE="${1:?Specify navtrain or trainval}"
DRIVOR_METHOD17_CHECKPOINT="${2:?Specify a checkpoint from this experiment}"
shift 2
DRIVOR_METHOD17_EVAL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${DRIVOR_METHOD17_EVAL_DIR}/../training/drivor_method17_full_common.sh"
export DRIVOR_EXPERIMENT="${DRIVOR_METHOD17_EVAL_EXP}"
export DRIVOR_EVAL_WORKER="${DRIVOR_EVAL_WORKER:-single_machine_thread_pool}"
export DRIVOR_SCORE_WORKERS="${DRIVOR_SCORE_WORKERS:-32}"
DRIVOR_METHOD17_EVAL_ARGS=()
for DRIVOR_METHOD17_ARG in "$@"; do
    DRIVOR_METHOD17_KEY="${DRIVOR_METHOD17_ARG%%=*}"
    DRIVOR_METHOD17_KEY="${DRIVOR_METHOD17_KEY#+}"
    DRIVOR_METHOD17_KEY="${DRIVOR_METHOD17_KEY#+}"
    case "${DRIVOR_METHOD17_KEY}" in
        agent|agent.config.action_dit.pretrained_path|trainer.params.precision) continue ;;
    esac
    DRIVOR_METHOD17_EVAL_ARGS+=("${DRIVOR_METHOD17_ARG}")
done
exec bash "${DRIVOR_METHOD17_EVAL_DIR}/run_drivor_pdm_score_evaluation.sh" "${DRIVOR_METHOD17_CHECKPOINT}" \
    agent=drivoR_method17 agent.config.action_dit.pretrained_path=null \
    trainer.params.precision=32-true dataloader.params.batch_size=1 "${DRIVOR_METHOD17_EVAL_ARGS[@]}"
