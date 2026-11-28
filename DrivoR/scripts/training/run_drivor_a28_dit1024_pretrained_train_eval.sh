#!/usr/bin/env bash
set -euo pipefail
DRIVOR_A28_WIDTH_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${DRIVOR_A28_WIDTH_DIR}/run_drivor_gapfill_train_eval.sh" a28_dit1024_pretrained "$@"
