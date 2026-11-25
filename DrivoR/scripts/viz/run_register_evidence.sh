#!/usr/bin/env bash
set -euo pipefail

# A28（navtest 94.0420）register 证据可视化：GPU 计算 + 出图。
#   1) register_evidence_compute.py：每个 navtest 场景投影 NAVSIM 3D 框（track token 跨帧对应），算 EMA 教师在未来帧上的
#      register 注意力与遮挡后的 register 变化，以及 Action-DiT 逐层逐头的 cross-attention 和去掉当前帧 patch 后预测的变化；
#   2) register_evidence_figures.py：每种可视化一个子文件夹，单张高清图和拼图分开保存，外加 README.md。
# 用法（任意目录执行）：
#   bash DrivoR/scripts/viz/run_register_evidence.sh compute --output-dir DIR [--shard-index i --shard-count n]
#   bash DrivoR/scripts/viz/run_register_evidence.sh figures --run DIR
#   多场景热力图：heatmaps select --evidence-run RUN --output-dir OUT → compute --heatmap-scenes OUT/data/scenes_selected.json
#     --output-dir OUT [--shard-index i --shard-count n] → heatmaps figures --run OUT --evidence-run RUN
DRIVOR_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
stage="${1:?compute or figures}"
shift
case "${stage}" in
    compute) script=register_evidence_compute.py ;;
    figures) script=register_evidence_figures.py ;;
    heatmaps) script=register_heatmaps_figures.py ;;
    *) echo "unknown stage ${stage}" >&2; exit 2 ;;
esac
DRIVOR_VIZ_SCRIPT="${script}" exec bash "${DRIVOR_SCRIPT_DIR}/run_visualize_proposals_bev.sh" "$@"
