#!/usr/bin/env bash
set -euo pipefail
PATCH_COUNT="${1:?Specify 1, 4, 16 or 64}"
shift
case "${PATCH_COUNT}" in 1|4|16|64) ;; *) exit 2 ;; esac
export NNODES="${NNODES:-8}" NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
[[ "${NNODES}" == 8 && "${NPROC_PER_NODE}" == 8 ]]
PATCH_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PATCH_ARGS=()
for PATCH_ARG in "$@"; do
    PATCH_KEY="${PATCH_ARG%%=*}"
    PATCH_KEY="${PATCH_KEY#+}"; PATCH_KEY="${PATCH_KEY#+}"
    case "${PATCH_KEY}" in seed|auto_resume|train_ckpt_path|runtime.require_resume) continue ;; esac
    PATCH_ARGS+=("${PATCH_ARG}")
done
exec bash "${PATCH_DIR}/run_drivor_gapfill_train_eval.sh" "a28_current_patch${PATCH_COUNT}" seed=2 auto_resume=false train_ckpt_path=null runtime.require_resume=false "${PATCH_ARGS[@]}"
