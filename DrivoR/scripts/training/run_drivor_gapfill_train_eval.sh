#!/usr/bin/env bash
set -euo pipefail
DRIVOR_GAPFILL_VARIANT="${1:?Specify 1, 2, 4, 5, half_a28 or a variant name}"
shift
DRIVOR_GAPFILL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${DRIVOR_GAPFILL_DIR}/drivor_gapfill_common.sh"
export DRIVOR_EXPERIMENT="${DRIVOR_GAPFILL_TRAIN_EXP}"
DRIVOR_GAPFILL_EVAL_ARGS=()
for DRIVOR_GAPFILL_ARG in "$@"; do
    case "${DRIVOR_GAPFILL_ARG}" in
        --cfg|--cfg=*|-c|--help|-h|--hydra-help|--info|--info=*|--version)
            exec bash "${DRIVOR_GAPFILL_DIR}/run_drivor_gapfill_training.sh" "${DRIVOR_GAPFILL_VARIANT}" "$@" ;;
    esac
    DRIVOR_GAPFILL_KEY="${DRIVOR_GAPFILL_ARG#+}"
    DRIVOR_GAPFILL_KEY="${DRIVOR_GAPFILL_KEY#+}"
    case "${DRIVOR_GAPFILL_KEY}" in
        agent.config.*) DRIVOR_GAPFILL_EVAL_ARGS+=("${DRIVOR_GAPFILL_ARG}") ;;
    esac
done
bash "${DRIVOR_GAPFILL_DIR}/run_drivor_gapfill_training.sh" "${DRIVOR_GAPFILL_VARIANT}" \
    auto_resume=false train_ckpt_path=null runtime.require_resume=false "$@"
if [[ "${NODE_RANK:-${RANK:-${SLURM_NODEID:-0}}}" == 0 ]]; then
    DRIVOR_GAPFILL_CHECKPOINT="$("${DRIVOR_PYTHON}" "${DRIVOR_GAPFILL_ROOT}/tools/prepare_half_eval_checkpoint.py" \
        --run-dir "${NAVSIM_EXP_ROOT}/ke/${DRIVOR_GAPFILL_TRAIN_EXP}/${DRIVOR_RUN_ID}")"
    NPROC_PER_NODE="${DRIVOR_EVAL_GPUS:-${NPROC_PER_NODE:-${GPU_NUM:-8}}}" \
    bash "${DRIVOR_GAPFILL_ROOT}/scripts/evaluation/run_drivor_gapfill_evaluation.sh" \
        "${DRIVOR_GAPFILL_VARIANT}" "${DRIVOR_GAPFILL_CHECKPOINT}" "${DRIVOR_GAPFILL_EVAL_ARGS[@]}" seed=2
fi
