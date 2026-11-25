#!/usr/bin/env bash
set -euo pipefail
COG_A28_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${COG_A28_SCRIPT_DIR}/run_drivor_gapfill_train_eval.sh" a28_cogvideox_2b_vae_both_frozen_patch4 "$@"
