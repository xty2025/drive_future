#!/usr/bin/env bash
# Evaluate from-scratch DrivoR vs DrivoR+Loop on navtest1024 and report per-bucket
# difficulty (DrivoR scratch = baseline). Isolates the Loop method's same-data gain.
# Usage: bash eval_scratch_compare.sh <drivor_exp_name> <loop_exp_name> [max_scenes]
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${DRIVOR_PYTHON:-/mnt/zhaozc_workspace/envs/drivor/bin/python}"
DR_EXP="${1:?drivor scratch experiment name}"
LP_EXP="${2:?loop scratch experiment name}"
N="${3:-1024}"
cd "$ROOT"
DR_CK=$(find "exp/ke/${DR_EXP}" -name 'last.ckpt' 2>/dev/null | head -1)
LP_CK=$(find "exp/ke/${LP_EXP}" -name 'last.ckpt' 2>/dev/null | head -1)
[[ -f "$DR_CK" ]] || { echo "missing DrivoR ckpt: $DR_CK"; exit 2; }
[[ -f "$LP_CK" ]] || { echo "missing Loop ckpt: $LP_CK"; exit 2; }
echo "DrivoR ckpt: $DR_CK"; echo "Loop ckpt: $LP_CK"
EXPERIMENT_NAME="navtest_${DR_EXP}" bash local_repro/run_navtest_eval.sh drivoR "$DR_CK" \
    "train_test_split.scene_filter.max_scenes=${N}" ++trainer.params.devices=1 \
    dataloader.params.num_workers=2 > "local_repro/eval_${DR_EXP}.log" 2>&1
EXPERIMENT_NAME="navtest_${LP_EXP}" bash local_repro/run_navtest_eval.sh drivoR_loop_evolution "$LP_CK" \
    "train_test_split.scene_filter.max_scenes=${N}" ++trainer.params.devices=1 \
    dataloader.params.num_workers=2 \
    agent.config.loop_evolution.final_arbiter=student \
    agent.config.loop_evolution.distill_anchor_weight=0 \
    agent.config.loop_evolution.freeze_generator=false \
    agent.config.loop_evolution.router_enabled=false > "local_repro/eval_${LP_EXP}.log" 2>&1
DR_CSV=$(find "exp/ke/navtest_${DR_EXP}" -name '*.csv' | head -1)
LP_CSV=$(find "exp/ke/navtest_${LP_EXP}" -name '*.csv' | head -1)
echo "=== DrivoR scratch ==="; grep -a 'Final average score' "local_repro/eval_${DR_EXP}.log" | tail -1
echo "=== Loop scratch ==="; grep -a 'Final average score' "local_repro/eval_${LP_EXP}.log" | tail -1
"$PY" local_repro/analyze_difficulty.py "$DR_CSV" "$LP_CSV"