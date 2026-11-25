#!/usr/bin/env bash
set -euo pipefail
DRIVOR_WAN21_REPEAT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${DRIVOR_WAN21_REPEAT_DIR}/run_drivor_gapfill_train_eval.sh" wan21_1p3b_repeat "$@"
