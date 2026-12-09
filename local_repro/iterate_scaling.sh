#!/usr/bin/env bash
# Background scaling iteration: fusion router (pure-competence input) trained on
# increasing data scales, evaluated on increasing navtest sizes. Verifies the scaling
# law (train data up + test data up => better, easy preserved, hard gain).
# Selection (router) + evolution (Loop) learned through training, no scene labels.
set -uo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
LOG="$ROOT/local_repro/iterate_scaling_report.txt"
: > "$LOG"
COMMON=(agent.config.loop_evolution.final_scorer_official=true
        agent.config.loop_evolution.fusion_router_enabled=true
        agent.config.loop_evolution.router_enabled=false
        agent.config.loop_evolution.distill_anchor_weight=0
        agent.config.loop_evolution.freeze_generator=false
        agent.config.loop_evolution.edit.recon_tol=0.5
        agent.loss.distill_anchor_weight=0
        agent.loss.anti_override_weight=0
        agent.loss.fusion_router_weight=0.5)
for SCENES in 768 3072; do
  EXP="drivor_loop_fusion_scale${SCENES}"
  echo "=== TRAIN $EXP (scenes=$SCENES, 12ep) ===" | tee -a "$LOG"
  SCENES=$SCENES EPOCHS=12 LR=0.0002 EXPERIMENT_NAME="$EXP" \
    bash local_repro/run_scratch.sh drivoR_loop_evolution "${COMMON[@]}" \
    > "local_repro/train_${EXP}.log" 2>&1
  CK=$(find "exp/ke/${EXP}" -name 'last.ckpt' 2>/dev/null | head -1)
  echo "ckpt=$CK" | tee -a "$LOG"
  for N in 1024 2048; do
    EV="navtest${N}_${EXP}"
    EXPERIMENT_NAME="$EV" bash local_repro/run_navtest_eval.sh drivoR_loop_evolution "$CK" \
      "train_test_split.scene_filter.max_scenes=${N}" ++trainer.params.devices=1 \
      dataloader.params.num_workers=2 "${COMMON[@]}" > "local_repro/eval_${EV}.log" 2>&1
    SC=$(grep -a 'Final average score' "local_repro/eval_${EV}.log" | tail -1)
    echo "  navtest${N}: $SC" | tee -a "$LOG"
  done
done
echo "=== SCALING ITERATION DONE ===" | tee -a "$LOG"