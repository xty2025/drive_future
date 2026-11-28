#!/usr/bin/env bash
set -euo pipefail
DRIVOR_METHOD17_ENTRY_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${DRIVOR_METHOD17_ENTRY_DIR}/run_drivor_method17_full_train_eval.sh" navtrain "$@"
