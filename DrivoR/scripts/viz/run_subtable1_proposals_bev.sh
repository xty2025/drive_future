#!/usr/bin/env bash
set -euo pipefail

# A28_FAMILY_HISTORY_AND_CURRENT_20261106.md 子表 1 的八个 Action-DiT 模型（单 GT 无未来 / A23 / A29 / A30 / A27 /
# A27 重跑 / A28 / A28 D8 权重 1.0）的 64 条候选轨迹、打分器选中的轨迹和 human GT，
# 画在纯白底 BEV 上（无地图、无其他交通参与者），场景为 navtest 的左转、右转、直行：
#   select CPU：复用 A28 官方 BEV run 已挖好的场景特征与其左转/右转/低速直行/高速直行场景，再按固定种子补新场景；
#   infer  GPU：每个模型一个进程，按各自评测协议（保存的 hydra 配置、逐场景 seed 2、FP32）重算 64 条候选与选中轨迹；
#   score  CPU：官方 pairwise PDMS 给每个模型的 64 条候选和 human GT 打分；选中轨迹须与评测导出逐位相同、
#          PDMS 须与评测 CSV 一致，否则停止，不出图；
#   render CPU：rows/（一个场景一张 2×4 图）、panels/（单张）、montage/（多场景拼页）、index.html。
# 用法（任意目录执行）：
#   bash DrivoR/scripts/viz/run_subtable1_proposals_bev.sh all [--output-dir DIR]
#   bash DrivoR/scripts/viz/run_subtable1_proposals_bev.sh <select|score|render> --output-dir DIR [...]
#   CUDA_VISIBLE_DEVICES=0 bash DrivoR/scripts/viz/run_subtable1_proposals_bev.sh infer --model A28 --output-dir DIR
# GPU：SUBTABLE1_VIZ_GPUS（默认 "0 1 2 3 4 5 6 7"，八个模型各占一块卡，
#      按 human_only A23 A29 A30 A27 A27_repeat A28 A28_d8w1 的顺序）。
DRIVOR_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DRIVOR_ROOT="$(cd -- "${DRIVOR_SCRIPT_DIR}/../.." && pwd)"
stage="${1:?all, select, infer, score or render}"
shift

run_stage() {
    DRIVOR_VIZ_SCRIPT=subtable1_proposals_bev.py bash "${DRIVOR_SCRIPT_DIR}/run_visualize_proposals_bev.sh" "$@"
}

if [[ "${stage}" != "all" ]]; then
    run_stage "${stage}" "$@"
    exit
fi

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
    output_dir="${DRIVOR_ROOT}/exp/viz/subtable1_proposals_bev_$(date +%Y%m%d_%H%M%S)"
fi
[[ "${output_dir}" = /* ]] || output_dir="${PWD}/${output_dir}"
mkdir -p "${output_dir}/logs"
echo "output: ${output_dir}"

run_stage select --output-dir "${output_dir}" ${args[@]+"${args[@]}"} 2>&1 | tee "${output_dir}/logs/select.log"

models=(human_only A23 A29 A30 A27 A27_repeat A28 A28_d8w1)
read -r -a gpus <<< "${SUBTABLE1_VIZ_GPUS:-0 1 2 3 4 5 6 7}"
if ((${#gpus[@]} < ${#models[@]})); then
    echo "need ${#models[@]} GPUs in SUBTABLE1_VIZ_GPUS, got ${#gpus[@]}" >&2
    exit 2
fi
pids=()
for index in "${!models[@]}"; do
    CUDA_VISIBLE_DEVICES="${gpus[$index]}" run_stage infer --model "${models[$index]}" --output-dir "${output_dir}" \
        ${args[@]+"${args[@]}"} > "${output_dir}/logs/infer_${models[$index]}.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "${pid}" || status=1
done
if ((status)); then
    echo "an infer process failed, see ${output_dir}/logs/infer_*.log" >&2
    exit 1
fi

run_stage score --output-dir "${output_dir}" ${args[@]+"${args[@]}"} 2>&1 | tee "${output_dir}/logs/score.log"
run_stage render --output-dir "${output_dir}" ${args[@]+"${args[@]}"} 2>&1 | tee "${output_dir}/logs/render.log"
