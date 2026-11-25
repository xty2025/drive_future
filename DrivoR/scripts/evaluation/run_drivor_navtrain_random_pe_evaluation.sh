#!/usr/bin/env bash
set -euo pipefail
DRIVOR_RANDOM_PE_VARIANT="${1:?Specify experiment 1..5 or its variant name}"
DRIVOR_RANDOM_PE_CHECKPOINT="${2:?Specify a checkpoint from this experiment}"
shift 2
DRIVOR_RANDOM_PE_EVAL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${DRIVOR_RANDOM_PE_EVAL_DIR}/../training/drivor_navtrain_random_pe_common.sh"
export DRIVOR_EXPERIMENT="${DRIVOR_RANDOM_PE_EVAL_EXP}"
export DRIVOR_EVAL_WORKER="${DRIVOR_EVAL_WORKER:-single_machine_thread_pool}"
export DRIVOR_SCORE_WORKERS="${DRIVOR_SCORE_WORKERS:-32}"
DRIVOR_RANDOM_PE_EVAL_ARGS=()
for DRIVOR_RANDOM_PE_ARG in "$@"; do
    if [[ "${DRIVOR_RANDOM_PE_ARG}" != *=* ]]; then
        DRIVOR_RANDOM_PE_EVAL_ARGS+=("${DRIVOR_RANDOM_PE_ARG}")
        continue
    fi
    DRIVOR_RANDOM_PE_KEY="${DRIVOR_RANDOM_PE_ARG%%=*}"
    DRIVOR_RANDOM_PE_KEY="${DRIVOR_RANDOM_PE_KEY#+}"
    DRIVOR_RANDOM_PE_KEY="${DRIVOR_RANDOM_PE_KEY#+}"
    case "${DRIVOR_RANDOM_PE_KEY}" in
        agent|agent.config.action_dit.pretrained_path|trainer.params.precision|seed) continue ;;
    esac
    DRIVOR_RANDOM_PE_EVAL_ARGS+=("${DRIVOR_RANDOM_PE_ARG}")
done
exec bash "${DRIVOR_RANDOM_PE_EVAL_DIR}/run_drivor_pdm_score_evaluation.sh" "${DRIVOR_RANDOM_PE_CHECKPOINT}" \
    "agent=${DRIVOR_RANDOM_PE_AGENT}" agent.config.action_dit.pretrained_path=null \
    trainer.params.precision=32-true dataloader.params.batch_size=1 seed=2 \
    "${DRIVOR_RANDOM_PE_EVAL_ARGS[@]}"
