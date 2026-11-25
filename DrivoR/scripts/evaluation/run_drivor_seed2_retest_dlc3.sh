#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run_drivor_seed2_retest_dlc.sh" 2 "$@"
