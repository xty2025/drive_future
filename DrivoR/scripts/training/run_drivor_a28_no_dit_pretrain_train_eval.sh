#!/usr/bin/env bash
set -euo pipefail
DRIVOR_A28_INIT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${DRIVOR_A28_INIT_DIR}/run_drivor_gapfill_train_eval.sh" a28_no_dit_pretrain "$@"
