#!/usr/bin/env bash
set -euo pipefail
DRIVOR_GAPFILL_VARIANT="${1:?Specify 1, 2, 4, 5, half_a28 or a variant name}"
DRIVOR_GAPFILL_CHECKPOINT="${2:?Specify the trained checkpoint for this experiment}"
shift 2
DRIVOR_GAPFILL_EVAL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${DRIVOR_GAPFILL_EVAL_DIR}/../training/drivor_gapfill_common.sh"
export DRIVOR_EXPERIMENT="${DRIVOR_GAPFILL_EVAL_EXP}"
export DRIVOR_EVAL_WORKER="${DRIVOR_EVAL_WORKER:-single_machine_thread_pool}"
export DRIVOR_SCORE_WORKERS="${DRIVOR_SCORE_WORKERS:-32}"
DRIVOR_GAPFILL_EVAL_ARGS=()
# The generic NAVSIM evaluation entry defaults to 64 proposals. These ablations
# must evaluate with the same proposal count used to train their scorer.
if [[ -n "${DRIVOR_GAPFILL_PROPOSAL_COUNT}" ]]; then
    DRIVOR_GAPFILL_EVAL_ARGS+=("agent.config.proposal_num=${DRIVOR_GAPFILL_PROPOSAL_COUNT}")
fi
if [[ "${DRIVOR_GAPFILL_VARIANT}" == a28_current_registers ]]; then
    DRIVOR_GAPFILL_EVAL_ARGS+=(agent.config.visual_feature_mode=native_registers agent.config.num_scene_tokens=0)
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
            agent|agent.config.action_dit.pretrained_path|trainer.params.precision|seed) continue ;;
        esac
    fi
    DRIVOR_GAPFILL_EVAL_ARGS+=("${DRIVOR_GAPFILL_ARG}")
done
# Restore the experiment's complete trained state, without reloading initialization.
exec bash "${DRIVOR_GAPFILL_EVAL_DIR}/run_drivor_pdm_score_evaluation.sh" "${DRIVOR_GAPFILL_CHECKPOINT}" \
    "agent=${DRIVOR_GAPFILL_AGENT}" agent.config.action_dit.pretrained_path=null \
    trainer.params.precision=32-true dataloader.params.batch_size=1 seed=2 \
    "${DRIVOR_GAPFILL_EVAL_ARGS[@]}"
