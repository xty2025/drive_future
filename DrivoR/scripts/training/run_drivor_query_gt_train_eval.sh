#!/usr/bin/env bash
set -euo pipefail

DRIVOR_QUERY_GT_VARIANT="${1:?Specify single_gt, single_gt_long, single_gt_long_register or human_diverse8_l1}"
shift
case "${DRIVOR_QUERY_GT_VARIANT}" in
    single_gt|single_gt_long|single_gt_long_register|human_diverse8_l1) ;;
    *) printf 'Unknown query GT variant: %s\n' "${DRIVOR_QUERY_GT_VARIANT}" >&2; exit 2 ;;
esac
DRIVOR_QUERY_GT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DRIVOR_QUERY_GT_ROOT="$(cd -- "${DRIVOR_QUERY_GT_DIR}/../.." && pwd)"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-${DRIVOR_QUERY_GT_ROOT}/exp}"
export DRIVOR_RUN_ID="${DRIVOR_RUN_ID:-${PAI_JOB_ID:-query_dinov3_vitl_${DRIVOR_QUERY_GT_VARIANT}_seed2_train_eval_run1}}"
export DRIVOR_PRECISION="${DRIVOR_PRECISION:-bf16-mixed}"
DRIVOR_QUERY_GT_TRAIN_EXP="${DRIVOR_TRAIN_EXPERIMENT:-training_drivoR_query_dinov3_vitl_navtrain_${DRIVOR_QUERY_GT_VARIANT}}"
DRIVOR_QUERY_GT_EVAL_ARGS=()
for DRIVOR_QUERY_GT_ARG in "$@"; do
    case "${DRIVOR_QUERY_GT_ARG}" in
        --cfg|--cfg=*|-c|--help|-h|--hydra-help|--info|--info=*|--version)
            DRIVOR_EXPERIMENT="${DRIVOR_QUERY_GT_TRAIN_EXP}" \
            exec bash "${DRIVOR_QUERY_GT_DIR}/run_drivor_query_gt_training.sh" "${DRIVOR_QUERY_GT_VARIANT}" "$@" ;;
    esac
    DRIVOR_QUERY_GT_KEY="${DRIVOR_QUERY_GT_ARG#+}"
    DRIVOR_QUERY_GT_KEY="${DRIVOR_QUERY_GT_KEY#+}"
    case "${DRIVOR_QUERY_GT_KEY}" in
        agent.config.query_register.*|agent.config.ref_num=*|agent.config.scorer_ref_num=*|\
        agent.config.tf_d_model=*|agent.config.tf_d_ffn=*|agent.config.refiner_num_heads=*|\
        agent.config.refiner_ls_values=*|agent.config.proposal_num=*|\
        agent.config.image_backbone.*|agent.config.image_size=*|agent.config.visual_feature_mode=*|\
        agent.config.num_scene_tokens=*|agent.config.cam_*=*|agent.config.future_register.enabled=*|\
        agent.config.noc=*|agent.config.dac=*|agent.config.ddc=*|agent.config.ttc=*|\
        agent.config.ep=*|agent.config.comfort=*)
            DRIVOR_QUERY_GT_EVAL_ARGS+=("${DRIVOR_QUERY_GT_ARG}") ;;
    esac
done

DRIVOR_EXPERIMENT="${DRIVOR_QUERY_GT_TRAIN_EXP}" \
bash "${DRIVOR_QUERY_GT_DIR}/run_drivor_query_gt_training.sh" "${DRIVOR_QUERY_GT_VARIANT}" \
    auto_resume=false train_ckpt_path=null runtime.require_resume=false "$@"

if [[ "${NODE_RANK:-${RANK:-${SLURM_NODEID:-0}}}" == 0 ]]; then
    DRIVOR_QUERY_GT_CHECKPOINT="$(/usr/bin/python3 - "${NAVSIM_EXP_ROOT}/ke/${DRIVOR_QUERY_GT_TRAIN_EXP}/${DRIVOR_RUN_ID}" <<'PY'
from pathlib import Path
import sys
paths=list(Path(sys.argv[1]).glob('lightning_logs/version_*/checkpoints/last.ckpt'))
if not paths:
    raise FileNotFoundError('Training completed without last.ckpt in '+sys.argv[1])
print(max(paths,key=lambda path:path.stat().st_mtime_ns))
PY
    )"
    DRIVOR_EXPERIMENT="${DRIVOR_EVAL_EXPERIMENT:-eval_navtest_query_dinov3_vitl_${DRIVOR_QUERY_GT_VARIANT}}" \
    NPROC_PER_NODE="${DRIVOR_EVAL_GPUS:-${NPROC_PER_NODE:-${GPU_NUM:-8}}}" \
    bash "${DRIVOR_QUERY_GT_ROOT}/scripts/evaluation/run_drivor_query_gt_evaluation.sh" \
        "${DRIVOR_QUERY_GT_VARIANT}" "${DRIVOR_QUERY_GT_CHECKPOINT}" "${DRIVOR_QUERY_GT_EVAL_ARGS[@]}" seed=2
fi

# DLC_HALF_CHAIN_dlc_deployment_20261024_231341: append only; exact predecessor RunIDs.
case "${DRIVOR_RUN_ID:-}" in
    t10_trainval_full_seed2_standalone_20261024_115236)
        /usr/bin/python3 /cpfs29jb/data/zhaozc/project/drive_future/environment/dlc_tail_once.py --control /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/dlc_deployment_20261024_231341/control.json
        ;;
esac
