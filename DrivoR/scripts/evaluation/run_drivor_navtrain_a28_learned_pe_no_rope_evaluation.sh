#!/usr/bin/env bash
set -euo pipefail
DRIVOR_A28_PE_CHECKPOINT="${1:?Specify the trained checkpoint for this experiment}"
shift
DRIVOR_A28_PE_EVAL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${DRIVOR_A28_PE_EVAL_DIR}/../training/drivor_navtrain_a28_pe_common.sh"
export DRIVOR_EXPERIMENT="${DRIVOR_A28_PE_EVAL_EXP}"
export DRIVOR_EVAL_WORKER="${DRIVOR_EVAL_WORKER:-single_machine_thread_pool}"
export DRIVOR_SCORE_WORKERS="${DRIVOR_SCORE_WORKERS:-32}"
DRIVOR_A28_PE_EVAL_ARGS=()
for DRIVOR_A28_PE_ARG in "$@"; do
    if [[ "${DRIVOR_A28_PE_ARG}" == *=* ]]; then
        DRIVOR_A28_PE_KEY="${DRIVOR_A28_PE_ARG%%=*}"
        DRIVOR_A28_PE_KEY="${DRIVOR_A28_PE_KEY#+}"
        DRIVOR_A28_PE_KEY="${DRIVOR_A28_PE_KEY#+}"
        case "${DRIVOR_A28_PE_KEY}" in
            agent|agent.config.action_dit.pretrained_path|trainer.params.precision|seed) continue ;;
        esac
    fi
    DRIVOR_A28_PE_EVAL_ARGS+=("${DRIVOR_A28_PE_ARG}")
done
# Evaluation restores all trained tensors from last.ckpt; do not initialize
# the backbone from the original pretrained payload a second time.
exec bash "${DRIVOR_A28_PE_EVAL_DIR}/run_drivor_pdm_score_evaluation.sh" "${DRIVOR_A28_PE_CHECKPOINT}" \
    "agent=${DRIVOR_A28_PE_AGENT}" agent.config.action_dit.pretrained_path=null \
    trainer.params.precision=32-true dataloader.params.batch_size=1 seed=2 \
    "${DRIVOR_A28_PE_EVAL_ARGS[@]}"
