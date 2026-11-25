#!/usr/bin/env bash
set -euo pipefail
DRIVOR_DUAL_REPEAT_CASE="${1:?Specify vjepa21 or dinov2}"
shift
case "${DRIVOR_DUAL_REPEAT_CASE}" in
    1|vjepa21|a28_vjepa21_both_ema_patch4_repeat) DRIVOR_DUAL_REPEAT_VARIANT=a28_vjepa21_both_ema_patch4_repeat ;;
    2|dinov2|a28_dinov2_ema_repeat) DRIVOR_DUAL_REPEAT_VARIANT=a28_dinov2_ema_repeat ;;
    *) printf 'Expected vjepa21 or dinov2; got %s\n' "${DRIVOR_DUAL_REPEAT_CASE}" >&2; exit 2 ;;
esac
export NNODES="${NNODES:-8}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
if [[ "${NNODES}" != 8 || "${NPROC_PER_NODE}" != 8 ]]; then
    printf '%s\n' 'These A28 repeats use 8 nodes with 8 GPUs per node.' >&2
    exit 2
fi
export DRIVOR_RUN_ID="${DRIVOR_RUN_ID:-gapfill_${DRIVOR_DUAL_REPEAT_VARIANT}_seed2_${PAI_JOB_ID:-run1}}"
export DRIVOR_AUTO_RESUME=false
export DRIVOR_REQUIRE_RESUME=false
DRIVOR_DUAL_REPEAT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DRIVOR_DUAL_REPEAT_ARGS=()
for DRIVOR_DUAL_REPEAT_ARG in "$@"; do
    DRIVOR_DUAL_REPEAT_KEY="${DRIVOR_DUAL_REPEAT_ARG%%=*}"
    DRIVOR_DUAL_REPEAT_KEY="${DRIVOR_DUAL_REPEAT_KEY#+}"
    DRIVOR_DUAL_REPEAT_KEY="${DRIVOR_DUAL_REPEAT_KEY#+}"
    case "${DRIVOR_DUAL_REPEAT_KEY}" in
        seed|auto_resume|train_ckpt_path|runtime.require_resume) continue ;;
    esac
    DRIVOR_DUAL_REPEAT_ARGS+=("${DRIVOR_DUAL_REPEAT_ARG}")
done
exec bash "${DRIVOR_DUAL_REPEAT_DIR}/run_drivor_gapfill_train_eval.sh" \
    "${DRIVOR_DUAL_REPEAT_VARIANT}" seed=2 auto_resume=false train_ckpt_path=null \
    runtime.require_resume=false "${DRIVOR_DUAL_REPEAT_ARGS[@]}"
