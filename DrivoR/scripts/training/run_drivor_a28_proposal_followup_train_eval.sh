#!/usr/bin/env bash
# Run one Proposal256/Proposal128-repeat/Proposal128-trainval experiment per DLC node.
set -euo pipefail
DRIVOR_A28_PROPOSAL_CASE="${1:?Specify experiment 1..3 or its variant name}"
shift
case "${DRIVOR_A28_PROPOSAL_CASE}" in
    1|a28_proposals256) DRIVOR_A28_PROPOSAL_VARIANT=a28_proposals256 ;;
    2|a28_proposals128_repeat) DRIVOR_A28_PROPOSAL_VARIANT=a28_proposals128_repeat ;;
    3|a28_proposals128_trainval) DRIVOR_A28_PROPOSAL_VARIANT=a28_proposals128_trainval ;;
    *) printf 'Expected 1..3 or an A28 proposal follow-up variant; got %s\n' "${DRIVOR_A28_PROPOSAL_CASE}" >&2; exit 2 ;;
esac
export NNODES="${NNODES:-8}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
if [[ "${NNODES}" != 8 || "${NPROC_PER_NODE}" != 8 ]]; then
    printf '%s\n' 'These A28 experiments use 8 nodes with 8 GPUs per node.' >&2
    exit 2
fi
# All nodes must share this ID. Each variant has its own train/eval directory.
export DRIVOR_RUN_ID="${DRIVOR_RUN_ID:-gapfill_${DRIVOR_A28_PROPOSAL_VARIANT}_seed2_${PAI_JOB_ID:-run1}}"
export DRIVOR_AUTO_RESUME=false
export DRIVOR_REQUIRE_RESUME=false
DRIVOR_A28_PROPOSAL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DRIVOR_A28_PROPOSAL_ARGS=()
for DRIVOR_A28_PROPOSAL_ARG in "$@"; do
    DRIVOR_A28_PROPOSAL_KEY="${DRIVOR_A28_PROPOSAL_ARG%%=*}"
    DRIVOR_A28_PROPOSAL_KEY="${DRIVOR_A28_PROPOSAL_KEY#+}"
    DRIVOR_A28_PROPOSAL_KEY="${DRIVOR_A28_PROPOSAL_KEY#+}"
    case "${DRIVOR_A28_PROPOSAL_KEY}" in
        seed|auto_resume|train_ckpt_path|runtime.require_resume) continue ;;
    esac
    DRIVOR_A28_PROPOSAL_ARGS+=("${DRIVOR_A28_PROPOSAL_ARG}")
done
# Keep pinned overrides before Hydra query flags; --cfg only resolves configuration.
exec bash "${DRIVOR_A28_PROPOSAL_DIR}/run_drivor_gapfill_train_eval.sh" \
    "${DRIVOR_A28_PROPOSAL_VARIANT}" seed=2 auto_resume=false train_ckpt_path=null \
    runtime.require_resume=false "${DRIVOR_A28_PROPOSAL_ARGS[@]}"
