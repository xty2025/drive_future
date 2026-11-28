#!/usr/bin/env bash
set -euo pipefail
DRIVOR_HALF_VARIANT="${1:?Specify a23, a27, a28, or an a28_* ablation}"
shift
DRIVOR_HALF_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${DRIVOR_HALF_DIR}/drivor_half_ablation_common.sh"
DRIVOR_HALF_EVAL_ARGS=()
for DRIVOR_HALF_ARG in "$@"; do
    case "${DRIVOR_HALF_ARG}" in
        --cfg|--cfg=*|-c|--help|-h|--hydra-help|--info|--info=*|--version)
            exec bash "${DRIVOR_HALF_DIR}/run_drivor_half_ablation_training.sh" "${DRIVOR_HALF_VARIANT}" "$@" ;;
    esac
    DRIVOR_HALF_KEY="${DRIVOR_HALF_ARG#+}"
    DRIVOR_HALF_KEY="${DRIVOR_HALF_KEY#+}"
    case "${DRIVOR_HALF_KEY}" in
        agent.config.*) DRIVOR_HALF_EVAL_ARGS+=("${DRIVOR_HALF_ARG}") ;;
    esac
done
bash "${DRIVOR_HALF_DIR}/run_drivor_half_ablation_training.sh" "${DRIVOR_HALF_VARIANT}" \
    auto_resume=false train_ckpt_path=null runtime.require_resume=false "$@"

if [[ "${NODE_RANK:-${RANK:-${SLURM_NODEID:-0}}}" == 0 ]]; then
    DRIVOR_HALF_CHECKPOINT="$("${DRIVOR_PYTHON}" "${DRIVOR_HALF_ROOT}/tools/prepare_half_eval_checkpoint.py" \
        --run-dir "${NAVSIM_EXP_ROOT}/ke/${DRIVOR_HALF_TRAIN_EXP}/${DRIVOR_RUN_ID}")"
    NPROC_PER_NODE="${DRIVOR_EVAL_GPUS:-${NPROC_PER_NODE:-${GPU_NUM:-8}}}" \
    bash "${DRIVOR_HALF_ROOT}/scripts/evaluation/run_drivor_half_ablation_evaluation.sh" \
        "${DRIVOR_HALF_VARIANT}" "${DRIVOR_HALF_CHECKPOINT}" "${DRIVOR_HALF_EVAL_ARGS[@]}" seed=2
fi

# DLC_HALF_FOLLOWUP_chain_shared_1024_wan5b_20261025_204419: append only; scoped to these completed predecessor runs.
case "${DRIVOR_RUN_ID:-}" in
    half_a27_seed2_after_dlc1aatxjf950vw7_20261024_231341|\
    half_a28_seed2_after_dlcatlogbw4zbpn3_20261024_231341|\
    half_a28_frozen_vit_seed2_20261024_231341)
        /usr/bin/python3 /cpfs29jb/data/zhaozc/project/drive_future/environment/dlc_tail_once.py --control /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/chain_shared_1024_wan5b_20261025_204419/control.json
        ;;
esac

# DLC_HALF_FOLLOWUP_chain_mot_wan21_full_20261026_003951: append only; scoped to these completed predecessor runs.
case "${DRIVOR_RUN_ID:-}" in
    half_a28_grouped_noise_seed2_20261024_231341|\
    half_a28_vae16_seed2_20261024_231341|\
    half_a28_random_dit_seed2_after_dlc1aktix72nfi39_20261024_231341|\
    half_a28_bidirectional_seed2_reuse_dlc16m_20261025_173400)
        /usr/bin/python3 /cpfs29jb/data/zhaozc/project/drive_future/environment/dlc_tail_once.py --control /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/chain_mot_wan21_full_20261026_003951/control.json
        ;;
esac

# DLC_HALF_FOLLOWUP_chain_register_rope_reset_20261026_151128: append only; after the predecessor training and FP32 navtest.
case "${DRIVOR_RUN_ID:-}" in
    half_a28_shared_vit_seed2_after_dlc1aatxjf950vw7_20261025_204419)
        /usr/bin/python3 /cpfs29jb/data/zhaozc/project/drive_future/environment/dlc_tail_once.py --control /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/chain_register_rope_reset_20261026_151128/control.json
        ;;
esac

# DLC_HALF_FOLLOWUP_chain_dit_sizes_random_20261027_193923: append only; after completed predecessor training and FP32 navtest.
case "${DRIVOR_RUN_ID:-}" in
    half_a28_shared_vit_seed2_after_dlc1aatxjf950vw7_20261025_204419|\
    half_a28_wan5b_seed2_after_dlcqj93bfsea2kzc_20261025_204419|\
    half_a28_wan21_1p3b_seed2_after_dlcrd7vgrx8497pl_20261026_003951)
        /usr/bin/python3 /cpfs29jb/data/zhaozc/project/drive_future/environment/dlc_tail_once.py --control /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/chain_dit_sizes_random_20261027_193923/control.json
        ;;
esac

# DLC_HALF_FOLLOWUP_chain_position_ablations_20261027_203336: append only; run after predecessor training and FP32 navtest.
case "${DRIVOR_RUN_ID:-}" in
    half_a28_dit384_12l_random_seed2_after_dlc1aatxjf950vw7_20261027_193923|\
    half_a28_mot_seed2_after_dlcrd7vgruhrjp07_20261026_003951)
        /usr/bin/python3 /cpfs29jb/data/zhaozc/project/drive_future/environment/dlc_tail_once.py --control /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/chain_position_ablations_20261027_203336/control.json
        ;;
esac

# DLC_HALF_FOLLOWUP_migrate_pending_to_front_20261028_210534: append only; migrated pending experiments after destination training and FP32 navtest.
case "${DRIVOR_RUN_ID:-}" in
    half_a28_dit1024_24l_random_register_rope_reset_seed2_after_dlc1aatxjf950vw7_20261027_203336|\
    half_a28_dit1024_24l_random_register_first_rope_reset_seed2_after_dlc16mhamjyg8qtw_20261027_203336|\
    half_a28_learned_pe_no_rope_seed2_after_dlc1aktix72nfi39_20261027_203336)
        /usr/bin/python3 /cpfs29jb/data/zhaozc/project/drive_future/environment/dlc_tail_once.py --control /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/migrate_pending_to_front_20261028_210534/control.json
        ;;
esac

# DLC_POSTRUN_RETENTION_extend_postrun_retention_20261029_202246: append only; after these exact runs finish training and FP32 navtest.
case "${DRIVOR_RUN_ID:-}" in
    half_a28_dit1024_24l_random_seed2_after_dlc16mhamjyg8qtw_20261028_210534|\
    half_a28_dit1024_24l_random_learned_pe_no_rope_seed2_after_dlc1aktix72nfi39_20261028_210534)
        /usr/bin/python3 /cpfs29jb/data/zhaozc/project/drive_future/environment/dlc_tail_retention.py --control /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_workspace_26585/extend_postrun_retention_20261029_202246/control.json
        ;;
esac

# DLC_PATCH4_FOLLOWUP_chain_patch4_20261030_154923: after this exact S run finishes training and FP32 navtest.
case "${DRIVOR_RUN_ID:-}" in
    half_method17_dit384_12l_random_seed2_20261030_145736)
        /usr/bin/python3 /cpfs29jb/data/zhaozc/project/drive_future/environment/dlc_tail_once.py --control /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/method17_half_ablations/chain_patch4_20261030_154923/control.json
        ;;
esac

# DLC_SUPERVISION_FOLLOWUP_chain_supervision_20261030_164656: after this exact B run completes training and FP32 navtest.
case "${DRIVOR_RUN_ID:-}" in
    half_method17_dit768_12l_random_seed2_20261030_145736)
        /usr/bin/python3 /cpfs29jb/data/zhaozc/project/drive_future/environment/dlc_tail_once.py --control /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/method17_half_ablations/chain_supervision_20261030_164656/control.json
        ;;
esac

# DLC_FINAL_RETENTION_20261031_111535: after this exact VAE run completes training and FP32 navtest.
case "${DRIVOR_RUN_ID:-}" in
    half_method17_vae_patch4_seed2_after_dlcsbo8i3ld3ajoc_20261030_154923)
        /usr/bin/python3 /cpfs29jb/data/zhaozc/project/drive_future/environment/dlc_tail_once.py --control /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_workspace_26585/retain_all_20261031_111535/vae_control.json
        ;;
esac
