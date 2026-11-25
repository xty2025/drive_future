#!/usr/bin/env bash
# Full-navtrain A28 H+D16 / H+D32; fresh seed-2 training followed by FP32 seed-2 navtest.
set -euo pipefail
DRIVOR_A28_DIVERSE_CASE="${1:?Specify 16 or 32}"
shift
case "${DRIVOR_A28_DIVERSE_CASE}" in
    16|a28_diverse16) DRIVOR_A28_DIVERSE_VARIANT=a28_diverse16; DRIVOR_A28_DIVERSE_COUNT=16 ;;
    32|a28_diverse32) DRIVOR_A28_DIVERSE_VARIANT=a28_diverse32; DRIVOR_A28_DIVERSE_COUNT=32 ;;
    *) printf 'Expected 16 or 32; got %s\n' "${DRIVOR_A28_DIVERSE_CASE}" >&2; exit 2 ;;
esac
export NNODES="${NNODES:-8}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
if [[ "${NNODES}" != 8 || "${NPROC_PER_NODE}" != 8 ]]; then
    printf '%s\n' 'These full-navtrain A28 experiments use 8 nodes × 8 GPUs.' >&2
    exit 2
fi
export DRIVOR_RUN_ID="${DRIVOR_RUN_ID:-gapfill_${DRIVOR_A28_DIVERSE_VARIANT}_seed2_${PAI_JOB_ID:-run1}}"
export DRIVOR_AUTO_RESUME=false
export DRIVOR_REQUIRE_RESUME=false
# K32 RGB is 108 MiB/sample. Cap prefetched samples at 8 ranks × 2 workers × 1.
# This changes CPU loading concurrency only, not batch size, loss, LR or teacher chunking.
export DRIVOR_NUM_WORKERS=2
export DRIVOR_PREFETCH_FACTOR=1
DRIVOR_A28_DIVERSE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DRIVOR_A28_DIVERSE_ARGS=()
for DRIVOR_A28_DIVERSE_ARG in "$@"; do
    case "${DRIVOR_A28_DIVERSE_ARG}" in
        seed=*|+seed=*|++seed=*|auto_resume=*|train_ckpt_path=*|runtime.require_resume=*) continue ;;
        agent.config.pseudo_expert.*=*|+agent.config.pseudo_expert.*=*|++agent.config.pseudo_expert.*=*) continue ;;
        agent.config.future_register.rollout_sources*=*|+agent.config.future_register.rollout_sources*=*|++agent.config.future_register.rollout_sources*=*|agent.config.future_register.frames_root=*) continue ;;
    esac
    DRIVOR_A28_DIVERSE_ARGS+=("${DRIVOR_A28_DIVERSE_ARG}")
done
exec bash "${DRIVOR_A28_DIVERSE_DIR}/run_drivor_gapfill_train_eval.sh" \
    "${DRIVOR_A28_DIVERSE_VARIANT}" seed=2 "${DRIVOR_A28_DIVERSE_ARGS[@]}"
