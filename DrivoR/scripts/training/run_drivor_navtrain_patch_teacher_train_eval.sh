#!/usr/bin/env bash
set -euo pipefail
DRIVOR_PATCH_TEACHER_VARIANT="${1:?Specify experiment 1..7 or its variant name}"
shift
DRIVOR_PATCH_TEACHER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${DRIVOR_PATCH_TEACHER_DIR}/drivor_navtrain_patch_teacher_common.sh"
export DRIVOR_EXPERIMENT="${DRIVOR_PATCH_TEACHER_TRAIN_EXP}"
DRIVOR_PATCH_TEACHER_EVAL_ARGS=()
for DRIVOR_PATCH_TEACHER_ARG in "$@"; do
    case "${DRIVOR_PATCH_TEACHER_ARG}" in
        --cfg|--cfg=*|-c|--help|-h|--hydra-help|--info|--info=*|--version)
            exec bash "${DRIVOR_PATCH_TEACHER_DIR}/run_drivor_navtrain_patch_teacher_training.sh" "${DRIVOR_PATCH_TEACHER_VARIANT}" "$@" ;;
    esac
    DRIVOR_PATCH_TEACHER_KEY="${DRIVOR_PATCH_TEACHER_ARG#+}"
    DRIVOR_PATCH_TEACHER_KEY="${DRIVOR_PATCH_TEACHER_KEY#+}"
    case "${DRIVOR_PATCH_TEACHER_KEY}" in
        agent.config.*) DRIVOR_PATCH_TEACHER_EVAL_ARGS+=("${DRIVOR_PATCH_TEACHER_ARG}") ;;
    esac
done
bash "${DRIVOR_PATCH_TEACHER_DIR}/run_drivor_navtrain_patch_teacher_training.sh" "${DRIVOR_PATCH_TEACHER_VARIANT}" \
    auto_resume=false train_ckpt_path=null runtime.require_resume=false "$@"
if [[ "${NODE_RANK:-${RANK:-${SLURM_NODEID:-0}}}" == 0 ]]; then
    DRIVOR_PATCH_TEACHER_CHECKPOINT="$("${DRIVOR_PYTHON}" "${DRIVOR_PATCH_TEACHER_ROOT}/tools/prepare_half_eval_checkpoint.py" \
        --run-dir "${NAVSIM_EXP_ROOT}/ke/${DRIVOR_PATCH_TEACHER_TRAIN_EXP}/${DRIVOR_RUN_ID}")"
    NPROC_PER_NODE="${DRIVOR_EVAL_GPUS:-${NPROC_PER_NODE:-${GPU_NUM:-8}}}" \
    bash "${DRIVOR_PATCH_TEACHER_ROOT}/scripts/evaluation/run_drivor_navtrain_patch_teacher_evaluation.sh" \
        "${DRIVOR_PATCH_TEACHER_VARIANT}" "${DRIVOR_PATCH_TEACHER_CHECKPOINT}" "${DRIVOR_PATCH_TEACHER_EVAL_ARGS[@]}" seed=2
fi
