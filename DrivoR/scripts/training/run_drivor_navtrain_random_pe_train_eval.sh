#!/usr/bin/env bash
set -euo pipefail
DRIVOR_RANDOM_PE_VARIANT="${1:?Specify experiment 1..5 or its variant name}"
shift
DRIVOR_RANDOM_PE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${DRIVOR_RANDOM_PE_DIR}/drivor_navtrain_random_pe_common.sh"
export DRIVOR_EXPERIMENT="${DRIVOR_RANDOM_PE_TRAIN_EXP}"
DRIVOR_RANDOM_PE_EVAL_ARGS=()
for DRIVOR_RANDOM_PE_ARG in "$@"; do
    case "${DRIVOR_RANDOM_PE_ARG}" in
        --cfg|--cfg=*|-c|--help|-h|--hydra-help|--info|--info=*|--version)
            exec bash "${DRIVOR_RANDOM_PE_DIR}/run_drivor_navtrain_random_pe_training.sh" "${DRIVOR_RANDOM_PE_VARIANT}" "$@" ;;
    esac
    DRIVOR_RANDOM_PE_KEY="${DRIVOR_RANDOM_PE_ARG#+}"
    DRIVOR_RANDOM_PE_KEY="${DRIVOR_RANDOM_PE_KEY#+}"
    case "${DRIVOR_RANDOM_PE_KEY}" in
        agent.config.*) DRIVOR_RANDOM_PE_EVAL_ARGS+=("${DRIVOR_RANDOM_PE_ARG}") ;;
    esac
done
bash "${DRIVOR_RANDOM_PE_DIR}/run_drivor_navtrain_random_pe_training.sh" "${DRIVOR_RANDOM_PE_VARIANT}" \
    auto_resume=false train_ckpt_path=null runtime.require_resume=false "$@"
if [[ "${NODE_RANK:-${RANK:-${SLURM_NODEID:-0}}}" == 0 ]]; then
    DRIVOR_RANDOM_PE_CHECKPOINT="$("${DRIVOR_PYTHON}" "${DRIVOR_RANDOM_PE_ROOT}/tools/prepare_half_eval_checkpoint.py" \
        --run-dir "${NAVSIM_EXP_ROOT}/ke/${DRIVOR_RANDOM_PE_TRAIN_EXP}/${DRIVOR_RUN_ID}")"
    NPROC_PER_NODE="${DRIVOR_EVAL_GPUS:-${NPROC_PER_NODE:-${GPU_NUM:-8}}}" \
    bash "${DRIVOR_RANDOM_PE_ROOT}/scripts/evaluation/run_drivor_navtrain_random_pe_evaluation.sh" \
        "${DRIVOR_RANDOM_PE_VARIANT}" "${DRIVOR_RANDOM_PE_CHECKPOINT}" "${DRIVOR_RANDOM_PE_EVAL_ARGS[@]}" seed=2
fi
