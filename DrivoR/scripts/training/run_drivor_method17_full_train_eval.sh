#!/usr/bin/env bash
set -euo pipefail
DRIVOR_METHOD17_SCOPE="${1:?Specify navtrain or trainval}"
shift
DRIVOR_METHOD17_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${DRIVOR_METHOD17_DIR}/drivor_method17_full_common.sh"
DRIVOR_METHOD17_EVAL_ARGS=()
for DRIVOR_METHOD17_ARG in "$@"; do
    case "${DRIVOR_METHOD17_ARG}" in
        --cfg|--cfg=*|-c|--help|-h|--hydra-help|--info|--info=*|--version)
            exec bash "${DRIVOR_METHOD17_DIR}/run_drivor_method17_full_training.sh" "${DRIVOR_METHOD17_SCOPE}" "$@" ;;
    esac
    DRIVOR_METHOD17_KEY="${DRIVOR_METHOD17_ARG#+}"
    DRIVOR_METHOD17_KEY="${DRIVOR_METHOD17_KEY#+}"
    case "${DRIVOR_METHOD17_KEY}" in
        agent.config.*) DRIVOR_METHOD17_EVAL_ARGS+=("${DRIVOR_METHOD17_ARG}") ;;
    esac
done
bash "${DRIVOR_METHOD17_DIR}/run_drivor_method17_full_training.sh" "${DRIVOR_METHOD17_SCOPE}" \
    auto_resume=false train_ckpt_path=null runtime.require_resume=false "$@"
if [[ "${NODE_RANK:-${RANK:-${SLURM_NODEID:-0}}}" == 0 ]]; then
    DRIVOR_METHOD17_CHECKPOINT="$("${DRIVOR_PYTHON}" "${DRIVOR_METHOD17_ROOT}/tools/prepare_half_eval_checkpoint.py" \
        --run-dir "${NAVSIM_EXP_ROOT}/ke/${DRIVOR_METHOD17_TRAIN_EXP}/${DRIVOR_RUN_ID}")"
    NPROC_PER_NODE="${DRIVOR_EVAL_GPUS:-${NPROC_PER_NODE:-${GPU_NUM:-8}}}" \
    bash "${DRIVOR_METHOD17_ROOT}/scripts/evaluation/run_drivor_method17_evaluation.sh" \
        "${DRIVOR_METHOD17_SCOPE}" "${DRIVOR_METHOD17_CHECKPOINT}" "${DRIVOR_METHOD17_EVAL_ARGS[@]}" seed=2
fi
