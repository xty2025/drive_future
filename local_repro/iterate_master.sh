#!/usr/bin/env bash
# Master continuous background iteration: scaling law + selection/evolution learned via
# training (NAVSIM has no good/bad labels). Runs a sequence of experiments back-to-back:
#   A) scaling: fusion router (pure-competence) at 768 -> 3072 -> 6144
#   B) evolution amplification: N-round Loop (repair_rounds=3) at 3072
#   C) stronger selection learning: fusion_router_weight=1.0 at 3072
# Each evaluated on navtest1024 + navtest2048 (train AND test scaling). Reports per-bucket.
set -uo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
REPORT="$ROOT/local_repro/iterate_master_report.txt"
: > "$REPORT"
PY="${DRIVOR_PYTHON:-/mnt/zhaozc_workspace/envs/drivor/bin/python}"
BASE=(agent.config.loop_evolution.final_scorer_official=true
      agent.config.loop_evolution.fusion_router_enabled=true
      agent.config.loop_evolution.router_enabled=false
      agent.config.loop_evolution.distill_anchor_weight=0
      agent.config.loop_evolution.freeze_generator=false
      agent.config.loop_evolution.edit.recon_tol=0.5
      agent.loss.distill_anchor_weight=0
      agent.loss.anti_override_weight=0
      agent.loss.fusion_router_weight=0.5)

run_exp () {  # $1=exp_name $2=scenes $3=epochs ; rest=extra overrides
  local EXP="$1" SC="$2" EP="$3"; shift 3
  echo "=== TRAIN $EXP (scenes=$SC ep=$EP) $(date +%H:%M) ===" | tee -a "$REPORT"
  SCENES=$SC EPOCHS=$EP LR=0.0002 EXPERIMENT_NAME="$EXP" \
    bash local_repro/run_scratch.sh drivoR_loop_evolution "${BASE[@]}" "$@" \
    > "local_repro/train_${EXP}.log" 2>&1
  local CK; CK=$(find "exp/ke/${EXP}" -name 'last.ckpt' 2>/dev/null | head -1)
  echo "  ckpt=$CK" | tee -a "$REPORT"
  [[ -n "$CK" ]] || { echo "  NO CKPT - skip eval" | tee -a "$REPORT"; return; }
  local N EV SC2
  for N in 1024 2048; do
    EV="navtest${N}_${EXP}"
    EXPERIMENT_NAME="$EV" bash local_repro/run_navtest_eval.sh drivoR_loop_evolution "$CK" \
      "train_test_split.scene_filter.max_scenes=${N}" ++trainer.params.devices=1 \
      dataloader.params.num_workers=2 "${BASE[@]}" "$@" > "local_repro/eval_${EV}.log" 2>&1
    SC2=$(grep -a 'Final average score' "local_repro/eval_${EV}.log" | tail -1 | sed 's/.*: //')
    echo "  navtest${N} score=$SC2" | tee -a "$REPORT"
    local CSV; CSV=$(find "exp/ke/${EV}" -name '*.csv' 2>/dev/null | head -1)
    local DR; DR=$(find exp/ke/navtest1024_drivor_scratch -name '*.csv' 2>/dev/null | head -1)
    if [[ -n "$CSV" && -n "$DR" && "$N" == "1024" ]]; then
      "$PY" local_repro/analyze_difficulty.py "$DR" "$CSV" 2>/dev/null | grep -E 'overall|hard|easy' | sed 's/^/    /' | tee -a "$REPORT"
    fi
  done
}

# A) scaling law
run_exp drivor_fusion_s768  768  12
run_exp drivor_fusion_s3072 3072 12
run_exp drivor_fusion_s6144 6144 8
# B) evolution amplification (N-round Loop residual recursion)
run_exp drivor_fusion_s3072_r3 3072 12 agent.config.loop_evolution.repair_rounds=3
# C) stronger selection learning
run_exp drivor_fusion_s3072_fw1 3072 12 agent.loss.fusion_router_weight=1.0

echo "=== MASTER ITERATION DONE $(date +%H:%M) ===" | tee -a "$REPORT"