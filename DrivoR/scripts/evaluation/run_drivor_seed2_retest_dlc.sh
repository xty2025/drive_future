#!/usr/bin/env bash
set -euo pipefail
DRIVOR_RETEST_JOB_INDEX="${1:?Specify DLC index 0..3}"
shift
DRIVOR_RETEST_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DRIVOR_RETEST_ROOT="$(cd -- "${DRIVOR_RETEST_SCRIPT_DIR}/../.." && pwd)"
DRIVOR_RETEST_SCOPE="${DRIVOR_SEED2_RETEST_SCOPE:-all99}"
case "${DRIVOR_RETEST_SCOPE}" in
    all99|main60|trainonly_method17_65) ;;
    *) printf 'Unknown retest scope: %s\n' "${DRIVOR_RETEST_SCOPE}" >&2; exit 2 ;;
esac
DRIVOR_RETEST_MANIFEST="${DRIVOR_SEED2_RETEST_MANIFEST:-${DRIVOR_RETEST_ROOT}/exp/seed2_retest/seed2_20261031_121442/${DRIVOR_RETEST_SCOPE}.json}"
DRIVOR_RETEST_PYTHON="${DRIVOR_PYTHON:-/cpfs29jb/data/zhaozc/miniconda3/envs/drive_future/bin/python}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${DRIVOR_RETEST_ROOT}:${DRIVOR_RETEST_ROOT}/nuplan-devkit${PYTHONPATH:+:${PYTHONPATH}}"
# DLC runs this command once on each of its eight nodes. Each node launches
# its own standalone 8-GPU evaluation, with no inter-node inference collective.
exec "${DRIVOR_RETEST_PYTHON}" "${DRIVOR_RETEST_SCRIPT_DIR}/seed2_retest.py" run-node \
    --manifest "${DRIVOR_RETEST_MANIFEST}" --job-index "${DRIVOR_RETEST_JOB_INDEX}" "$@"
