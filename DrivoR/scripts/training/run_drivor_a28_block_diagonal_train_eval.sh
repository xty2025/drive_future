#!/usr/bin/env bash
# Full-navtrain reproduced A28, with both Action/Register attention paths blocked.
set -euo pipefail
export NNODES="${NNODES:-8}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
if [[ "${NNODES}" != 8 || "${NPROC_PER_NODE}" != 8 ]]; then
    printf '%s\n' 'This A28 experiment uses 8 nodes with 8 GPUs per node.' >&2
    exit 2
fi
export DRIVOR_RUN_ID="${DRIVOR_RUN_ID:-gapfill_a28_block_diagonal_seed2_${PAI_JOB_ID:-run1}}"
export DRIVOR_AUTO_RESUME=false
export DRIVOR_REQUIRE_RESUME=false
DRIVOR_A28_BLOCK_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DRIVOR_A28_BLOCK_ARGS=()
for DRIVOR_A28_BLOCK_ARG in "$@"; do
    case "${DRIVOR_A28_BLOCK_ARG}" in seed=*|+seed=*|++seed=*) continue ;; esac
    DRIVOR_A28_BLOCK_ARGS+=("${DRIVOR_A28_BLOCK_ARG}")
done
exec bash "${DRIVOR_A28_BLOCK_DIR}/run_drivor_gapfill_train_eval.sh" \
    a28_block_diagonal seed=2 "${DRIVOR_A28_BLOCK_ARGS[@]}"
