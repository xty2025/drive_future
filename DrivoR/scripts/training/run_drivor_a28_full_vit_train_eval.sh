#!/usr/bin/env bash
# A28 full-current-ViT ablations; run once per node in an 8-node DLC job.
set -euo pipefail
DRIVOR_A28_FULL_CASE="${1:?Specify 1 (EMA future), 2 (frozen future), or its variant name}"
shift
case "${DRIVOR_A28_FULL_CASE}" in
    1|a28_full_vit_ema) DRIVOR_A28_FULL_VARIANT=a28_full_vit_ema ;;
    2|a28_full_vit_frozen_future) DRIVOR_A28_FULL_VARIANT=a28_full_vit_frozen_future ;;
    *) printf 'Expected 1, 2 or an A28 full-ViT variant; got %s\n' "${DRIVOR_A28_FULL_CASE}" >&2; exit 2 ;;
esac
export NNODES="${NNODES:-8}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
if [[ "${NNODES}" != 8 || "${NPROC_PER_NODE}" != 8 ]]; then
    printf '%s\n' 'These A28 experiments use 8 nodes with 8 GPUs per node.' >&2
    exit 2
fi
export DRIVOR_RUN_ID="${DRIVOR_RUN_ID:-gapfill_${DRIVOR_A28_FULL_VARIANT}_seed2_${PAI_JOB_ID:-run1}}"
export DRIVOR_AUTO_RESUME=false
export DRIVOR_REQUIRE_RESUME=false
DRIVOR_A28_FULL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DRIVOR_A28_FULL_ARGS=()
for DRIVOR_A28_FULL_ARG in "$@"; do
    case "${DRIVOR_A28_FULL_ARG}" in seed=*|+seed=*|++seed=*) continue ;; esac
    DRIVOR_A28_FULL_ARGS+=("${DRIVOR_A28_FULL_ARG}")
done
exec bash "${DRIVOR_A28_FULL_DIR}/run_drivor_gapfill_train_eval.sh" \
    "${DRIVOR_A28_FULL_VARIANT}" seed=2 "${DRIVOR_A28_FULL_ARGS[@]}"
