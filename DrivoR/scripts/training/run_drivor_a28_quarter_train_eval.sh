#!/usr/bin/env bash
set -euo pipefail
DRIVOR_A28_QUARTER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DRIVOR_A28_QUARTER_ARGS=()
for DRIVOR_A28_QUARTER_ARG in "$@"; do
    if [[ "${DRIVOR_A28_QUARTER_ARG}" == *=* ]]; then
        DRIVOR_A28_QUARTER_KEY="${DRIVOR_A28_QUARTER_ARG%%=*}"
        DRIVOR_A28_QUARTER_KEY="${DRIVOR_A28_QUARTER_KEY#+}"
        DRIVOR_A28_QUARTER_KEY="${DRIVOR_A28_QUARTER_KEY#+}"
        case "${DRIVOR_A28_QUARTER_KEY}" in
            seed|auto_resume|train_ckpt_path|runtime.require_resume) continue ;;
        esac
    fi
    DRIVOR_A28_QUARTER_ARGS+=("${DRIVOR_A28_QUARTER_ARG}")
done
exec bash "${DRIVOR_A28_QUARTER_DIR}/run_drivor_gapfill_train_eval.sh" quarter_a28 \
    seed=2 auto_resume=false train_ckpt_path=null runtime.require_resume=false \
    "${DRIVOR_A28_QUARTER_ARGS[@]}"
