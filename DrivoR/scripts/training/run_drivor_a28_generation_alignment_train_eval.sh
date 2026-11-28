#!/usr/bin/env bash
# A28 generation/alignment controls; execute once per node in an 8x8 GPU DLC.
set -euo pipefail
DRIVOR_ALIGN_CASE="${1:?Specify 1 (Register query), 2 (Action query), or 3 (both queries)}"
shift
case "${DRIVOR_ALIGN_CASE}" in
    1|a28_register_query_l1)
        DRIVOR_ALIGN_VARIANT=a28_register_query_l1
        DRIVOR_ALIGN_ACTION=flow; DRIVOR_ALIGN_REGISTER=query; DRIVOR_ALIGN_LOSS=x_l1 ;;
    2|a28_action_query_l1)
        DRIVOR_ALIGN_VARIANT=a28_action_query_l1
        DRIVOR_ALIGN_ACTION=query; DRIVOR_ALIGN_REGISTER=flow; DRIVOR_ALIGN_LOSS=velocity ;;
    3|a28_both_query_l1)
        DRIVOR_ALIGN_VARIANT=a28_both_query_l1
        DRIVOR_ALIGN_ACTION=query; DRIVOR_ALIGN_REGISTER=query; DRIVOR_ALIGN_LOSS=x_l1 ;;
    *) printf 'Expected experiment 1, 2, 3 or its variant; got %s\n' "${DRIVOR_ALIGN_CASE}" >&2; exit 2 ;;
esac
export NNODES="${NNODES:-8}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
if [[ "${NNODES}" != 8 || "${NPROC_PER_NODE}" != 8 ]]; then
    printf '%s\n' 'These full-navtrain A28 controls use 8 nodes with 8 GPUs per node.' >&2
    exit 2
fi
export DRIVOR_AUTO_RESUME=false
export DRIVOR_REQUIRE_RESUME=false
export DRIVOR_RUN_ID="${DRIVOR_RUN_ID:-gapfill_${DRIVOR_ALIGN_VARIANT}_seed2_${PAI_JOB_ID:-run1}}"
DRIVOR_ALIGN_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Pin the ablated modes and recipe in both train and evaluation configurations.
DRIVOR_ALIGN_ARGS=()
for DRIVOR_ALIGN_ARG in "$@"; do
    if [[ "${DRIVOR_ALIGN_ARG}" == *=* ]]; then
        DRIVOR_ALIGN_KEY="${DRIVOR_ALIGN_ARG%%=*}"
        DRIVOR_ALIGN_KEY="${DRIVOR_ALIGN_KEY#+}"
        DRIVOR_ALIGN_KEY="${DRIVOR_ALIGN_KEY#+}"
        case "${DRIVOR_ALIGN_KEY}" in
            seed|auto_resume|train_ckpt_path|runtime.require_resume|runtime.rank_seeded_training|agent.config.proposal_num|agent.config.future_register.alignment*|agent.config.future_register.human_loss_type|agent.config.future_register.loss_type|agent.config.pseudo_expert.weight)
                continue ;;
        esac
    fi
    DRIVOR_ALIGN_ARGS+=("${DRIVOR_ALIGN_ARG}")
done
exec bash "${DRIVOR_ALIGN_DIR}/run_drivor_gapfill_train_eval.sh" "${DRIVOR_ALIGN_VARIANT}" \
    seed=2 auto_resume=false train_ckpt_path=null \
    runtime.require_resume=false runtime.rank_seeded_training=true \
    agent.config.proposal_num=64 agent.config.future_register.human_loss_type=l1 \
    agent.config.pseudo_expert.weight=0.5 \
    "agent.config.future_register.alignment.action=${DRIVOR_ALIGN_ACTION}" \
    "agent.config.future_register.alignment.register=${DRIVOR_ALIGN_REGISTER}" \
    "agent.config.future_register.loss_type=${DRIVOR_ALIGN_LOSS}" "${DRIVOR_ALIGN_ARGS[@]}"
