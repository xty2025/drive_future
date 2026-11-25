#!/usr/bin/env bash
# Run one A28 proposal/time-grid/diverse-count ablation on each DLC node.
set -euo pipefail
DRIVOR_A28_COUNT_CASE="${1:?Specify experiment 1..7 or its variant name}"
shift
case "${DRIVOR_A28_COUNT_CASE}" in
    1|a28_proposals16) DRIVOR_A28_COUNT_VARIANT=a28_proposals16 ;;
    2|a28_proposals32) DRIVOR_A28_COUNT_VARIANT=a28_proposals32 ;;
    3|a28_proposals128) DRIVOR_A28_COUNT_VARIANT=a28_proposals128 ;;
    4|a28_future_4s1hz) DRIVOR_A28_COUNT_VARIANT=a28_future_4s1hz ;;
    5|a28_future_2s2hz) DRIVOR_A28_COUNT_VARIANT=a28_future_2s2hz ;;
    6|a28_diverse2) DRIVOR_A28_COUNT_VARIANT=a28_diverse2 ;;
    7|a28_diverse4) DRIVOR_A28_COUNT_VARIANT=a28_diverse4 ;;
    *) printf 'Expected 1..7 or an A28 count/time variant; got %s\n' "${DRIVOR_A28_COUNT_CASE}" >&2; exit 2 ;;
esac
export NNODES="${NNODES:-8}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
if [[ "${NNODES}" != 8 || "${NPROC_PER_NODE}" != 8 ]]; then
    printf '%s\n' 'These A28 experiments use 8 nodes with 8 GPUs per node.' >&2
    exit 2
fi
# Use the same ID on all nodes; per-node timestamps can split rendezvous groups.
export DRIVOR_RUN_ID="${DRIVOR_RUN_ID:-gapfill_${DRIVOR_A28_COUNT_VARIANT}_seed2_${PAI_JOB_ID:-run1}}"
export DRIVOR_AUTO_RESUME=false
export DRIVOR_REQUIRE_RESUME=false
DRIVOR_A28_COUNT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Keep overrides before Hydra query flags. Appending seed=2 after --resolve
# makes argparse reject the configuration-only launch.
DRIVOR_A28_COUNT_ARGS=()
for DRIVOR_A28_COUNT_ARG in "$@"; do
    case "${DRIVOR_A28_COUNT_ARG}" in seed=*|+seed=*|++seed=*) continue ;; esac
    DRIVOR_A28_COUNT_ARGS+=("${DRIVOR_A28_COUNT_ARG}")
done
exec bash "${DRIVOR_A28_COUNT_DIR}/run_drivor_gapfill_train_eval.sh" \
    "${DRIVOR_A28_COUNT_VARIANT}" seed=2 "${DRIVOR_A28_COUNT_ARGS[@]}"
