#!/usr/bin/env bash
set -euo pipefail

# A28（navtest 94.04）轨迹可视化，NAVSIM 官方 BEV（navsim/visualization 原样调用）：
#   mine   CPU：从 navtest 场景 pickle + nuPlan 地图挖掘场景类型（左/右转、直行、换道、路口、起停、跟车、行人、
#          密集、施工、停车场、加塞、复杂组合、A28 失败），每类固定种子随机抽取；
#   infer  GPU：按评测协议（保存的 hydra 配置、逐场景 seed、FP32）重算 A28 的 64 条 proposal 和选中轨迹；
#   score  CPU：官方 PDM 打分器重算选中轨迹并与评测 CSV 逐项比较（不一致则停止，不出图）；
#   render CPU：<类型>/panels/<类别>/ 单张高清图、<类型>/montage/ 拼图、index.html、README.md；
#   front  CPU：d_front_camera_current/panels/<类别>/NN_<token>.jpg = BEV 当前帧的前视相机 CAM_F0 原始 JPEG（逐字节复制，
#          附与当前帧对应的校验 data/front_camera_check.csv/json）、前视图 + (a) BEV 的拼图；刷新 index.html、README.md。
# 用法（任意目录执行）：
#   bash DrivoR/scripts/viz/run_a28_trajectory_bev.sh all [--output-dir DIR] [--per-category 8] [--seed 0]
#   bash DrivoR/scripts/viz/run_a28_trajectory_bev.sh <mine|infer|score|render|front> --output-dir DIR [...]
# GPU：A28_VIZ_GPUS（默认 "6 7"，每块卡一个分片）；CPU 进程数：--workers（默认 12）。
# 输出默认 DrivoR/exp/viz/a28_trajectory_bev_<时间戳>/，各阶段可续跑（已有结果跳过）。
DRIVOR_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DRIVOR_ROOT="$(cd -- "${DRIVOR_SCRIPT_DIR}/../.." && pwd)"
stage="${1:?all, mine, infer, score, render or front}"
shift

run_stage() {
    DRIVOR_VIZ_SCRIPT=a28_trajectory_bev.py bash "${DRIVOR_SCRIPT_DIR}/run_visualize_proposals_bev.sh" "$@"
}

if [[ "${stage}" != "all" ]]; then
    run_stage "${stage}" "$@"
    exit
fi

# all: pin one output directory for every stage (the Python default would differ per stage).
output_dir=""
args=()
while (($#)); do
    case "$1" in
        --output-dir) output_dir="$2"; shift 2 ;;
        --output-dir=*) output_dir="${1#*=}"; shift ;;
        *) args+=("$1"); shift ;;
    esac
done
if [[ -z "${output_dir}" ]]; then
    output_dir="${DRIVOR_ROOT}/exp/viz/a28_trajectory_bev_$(date +%Y%m%d_%H%M%S)"
fi
[[ "${output_dir}" = /* ]] || output_dir="${PWD}/${output_dir}"
mkdir -p "${output_dir}/logs"
echo "output: ${output_dir}"

run_stage mine --output-dir "${output_dir}" ${args[@]+"${args[@]}"} 2>&1 | tee "${output_dir}/logs/mine.log"

read -r -a gpus <<< "${A28_VIZ_GPUS:-6 7}"
pids=()
for index in "${!gpus[@]}"; do
    CUDA_VISIBLE_DEVICES="${gpus[$index]}" run_stage infer --output-dir "${output_dir}" ${args[@]+"${args[@]}"} \
        --shard-index "${index}" --shard-count "${#gpus[@]}" > "${output_dir}/logs/infer_shard${index}.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do
    wait "${pid}"
done

run_stage score --output-dir "${output_dir}" ${args[@]+"${args[@]}"} 2>&1 | tee "${output_dir}/logs/score.log"
run_stage render --output-dir "${output_dir}" ${args[@]+"${args[@]}"} 2>&1 | tee "${output_dir}/logs/render.log"
run_stage front --output-dir "${output_dir}" ${args[@]+"${args[@]}"} 2>&1 | tee "${output_dir}/logs/front.log"
