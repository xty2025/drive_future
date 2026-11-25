#!/usr/bin/env bash
set -euo pipefail

DRIVOR_PATCH576_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export DRIVOR_NUM_WORKERS="${DRIVOR_NUM_WORKERS:-2}"
export DRIVOR_PREFETCH_FACTOR="${DRIVOR_PREFETCH_FACTOR:-1}"

exec bash "${DRIVOR_PATCH576_DIR}/run_drivor_gapfill_train_eval.sh" a28_dino_patch576 "$@"
