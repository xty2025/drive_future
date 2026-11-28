#!/usr/bin/env bash
set -euo pipefail
LTX_A28_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${LTX_A28_SCRIPT_DIR}/run_drivor_gapfill_train_eval.sh" a28_ltx_2b_vae_both_frozen_patch4 "$@"
