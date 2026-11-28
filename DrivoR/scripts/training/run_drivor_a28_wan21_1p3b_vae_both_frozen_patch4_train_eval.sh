#!/usr/bin/env bash
set -euo pipefail
DRIVOR_WAN21_VAE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${DRIVOR_WAN21_VAE_DIR}/run_drivor_gapfill_train_eval.sh" a28_wan21_1p3b_vae_both_frozen_patch4 "$@"
