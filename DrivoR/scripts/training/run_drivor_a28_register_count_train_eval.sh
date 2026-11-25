#!/usr/bin/env bash
# Full-navtrain pretrained A28: average four native future registers to one/two.
set -euo pipefail
DRIVOR_A28_REGISTER_CASE="${1:?Specify experiment 1/2 or a28_register_avg1/a28_register_avg2}"
shift
case "${DRIVOR_A28_REGISTER_CASE}" in
    1|a28_register_avg1) DRIVOR_A28_REGISTER_VARIANT=a28_register_avg1 ;;
    2|a28_register_avg2) DRIVOR_A28_REGISTER_VARIANT=a28_register_avg2 ;;
    *) printf 'Expected 1/2 or an A28 register-average variant; got %s\n' "${DRIVOR_A28_REGISTER_CASE}" >&2; exit 2 ;;
esac
export NNODES="${NNODES:-8}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
if [[ "${NNODES}" != 8 || "${NPROC_PER_NODE}" != 8 ]]; then
    printf '%s\n' 'These A28 experiments use 8 nodes with 8 GPUs per node.' >&2
    exit 2
fi
# All nodes must share the same ID; a rerun should use a fresh DRIVOR_RUN_ID.
export DRIVOR_RUN_ID="${DRIVOR_RUN_ID:-gapfill_${DRIVOR_A28_REGISTER_VARIANT}_seed2_${PAI_JOB_ID:-run1}}"
export DRIVOR_AUTO_RESUME=false
export DRIVOR_REQUIRE_RESUME=false
DRIVOR_A28_REGISTER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DRIVOR_A28_REGISTER_ARGS=()
for DRIVOR_A28_REGISTER_ARG in "$@"; do
    case "${DRIVOR_A28_REGISTER_ARG}" in seed=*|+seed=*|++seed=*) continue ;; esac
    DRIVOR_A28_REGISTER_ARGS+=("${DRIVOR_A28_REGISTER_ARG}")
done
exec bash "${DRIVOR_A28_REGISTER_DIR}/run_drivor_gapfill_train_eval.sh" \
    "${DRIVOR_A28_REGISTER_VARIANT}" seed=2 "${DRIVOR_A28_REGISTER_ARGS[@]}"
