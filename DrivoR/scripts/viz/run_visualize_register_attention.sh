#!/usr/bin/env bash
set -euo pipefail

# A28（navtrain 再次复现，navtest 94.0420）的 register 注意力热力图，每个 navtest 场景两张图：
#   test/*_current_registers_*.png  当前帧 DINOv3 里 CLS 与 4 个 register 对当前帧 patch 的自注意力
#                               （A28 当前帧编码器 / 生成 register 目标的 EMA 教师 / 教师逐层）；
#   test/*_dit_registers_*.png      Action-DiT 里 32 个未来 register（8 帧 × 4）对当前帧 3024 个 patch 的
#                               cross-attention（打分器选中的候选，10 步 Euler 的最后一步；逐帧、逐 slot、
#                               与 action token 对照、逐层），以及教师在真实未来帧上的 register 注意力。
# 按评测保存的配置和固定逐场景 seed（base 2，FP32）重跑，选中轨迹的 PDMS 会与评测 CSV 对照。
# 用法（任意目录执行，单卡）：
#   bash DrivoR/scripts/viz/run_visualize_register_attention.sh [--tokens t1 t2 ...] [--num-random 4]
# 只改画法、不跑模型（读该次运行保存的注意力数组，原地重画）：... --reuse DrivoR/exp/viz/a28_register_attention_<时间戳>
# 全部参数见：bash DrivoR/scripts/viz/run_visualize_register_attention.sh --help
# 输出：DrivoR/exp/viz/a28_register_attention_<时间戳>/test/*.png、summary.md、summary.json、index.html。

DRIVOR_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DRIVOR_VIZ_SCRIPT=visualize_register_attention.py exec bash "${DRIVOR_SCRIPT_DIR}/run_visualize_proposals_bev.sh" "$@"
