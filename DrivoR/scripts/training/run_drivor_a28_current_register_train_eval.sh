#!/usr/bin/env bash
# A28 current native Register readout; future native Register targets remain EMA.
set -euo pipefail
export NNODES="${NNODES:-8}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
if [[ "${NNODES}" != 8 || "${NPROC_PER_NODE}" != 8 ]]; then
    printf '%s\n' 'This A28 experiment uses 8 nodes with 8 GPUs per node.' >&2
    exit 2
fi
export DRIVOR_RUN_ID="${DRIVOR_RUN_ID:-gapfill_a28_current_registers_seed2_${PAI_JOB_ID:-run1}}"
export DRIVOR_AUTO_RESUME=false
export DRIVOR_REQUIRE_RESUME=false
DRIVOR_A28_CURRENT_REGISTER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DRIVOR_A28_CURRENT_REGISTER_ARGS=()
for DRIVOR_A28_CURRENT_REGISTER_ARG in "$@"; do
    DRIVOR_A28_CURRENT_REGISTER_KEY="${DRIVOR_A28_CURRENT_REGISTER_ARG%%=*}"
    DRIVOR_A28_CURRENT_REGISTER_KEY="${DRIVOR_A28_CURRENT_REGISTER_KEY#+}"
    DRIVOR_A28_CURRENT_REGISTER_KEY="${DRIVOR_A28_CURRENT_REGISTER_KEY#+}"
    case "${DRIVOR_A28_CURRENT_REGISTER_KEY}" in
        seed|auto_resume|train_ckpt_path|runtime.require_resume) continue ;;
    esac
    DRIVOR_A28_CURRENT_REGISTER_ARGS+=("${DRIVOR_A28_CURRENT_REGISTER_ARG}")
done
exec bash "${DRIVOR_A28_CURRENT_REGISTER_DIR}/run_drivor_gapfill_train_eval.sh" \
    a28_current_registers seed=2 auto_resume=false train_ckpt_path=null \
    runtime.require_resume=false "${DRIVOR_A28_CURRENT_REGISTER_ARGS[@]}"
