#!/usr/bin/env bash
set -euo pipefail
DRIVOR_DUAL_EMA_VARIANT="${1:?Specify experiment 1..7 or its documented variant}"
shift
case "${DRIVOR_DUAL_EMA_VARIANT}" in
    1|a28_d8_weight1) DRIVOR_DUAL_EMA_VARIANT=a28_d8_weight1 ;;
    2|a28_dinov2_ema_patch4) DRIVOR_DUAL_EMA_VARIANT=a28_dinov2_ema_patch4 ;;
    3|a28_sam1_both_ema_patch4) DRIVOR_DUAL_EMA_VARIANT=a28_sam1_both_ema_patch4 ;;
    4|a28_sam3_both_ema_patch4) DRIVOR_DUAL_EMA_VARIANT=a28_sam3_both_ema_patch4 ;;
    5|a28_vjepa2_both_ema_patch4) DRIVOR_DUAL_EMA_VARIANT=a28_vjepa2_both_ema_patch4 ;;
    6|a28_vjepa21_both_ema_patch4) DRIVOR_DUAL_EMA_VARIANT=a28_vjepa21_both_ema_patch4 ;;
    7|a27_repeat) DRIVOR_DUAL_EMA_VARIANT=a27_repeat ;;
    *) printf 'Expected experiment 1..7 or a documented variant; got %s\n' "${DRIVOR_DUAL_EMA_VARIANT}" >&2; exit 2 ;;
esac
DRIVOR_DUAL_EMA_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export DRIVOR_RUN_ID="${DRIVOR_RUN_ID:-gapfill_${DRIVOR_DUAL_EMA_VARIANT}_seed2_${PAI_JOB_ID:-$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)}}"
exec bash "${DRIVOR_DUAL_EMA_SCRIPT_DIR}/run_drivor_gapfill_train_eval.sh" \
    "${DRIVOR_DUAL_EMA_VARIANT}" seed=2 "$@"
