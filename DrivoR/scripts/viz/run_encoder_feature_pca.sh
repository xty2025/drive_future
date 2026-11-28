#!/usr/bin/env bash
set -euo pipefail
# 当前帧视觉编码器（DINOv3-L / SAM3 / Wan2.2 VAE）的 PCA 特征图，官方权重 vs 训练后权重（类似 REPA-E 的图）。
# 用法（任意目录执行）：CUDA_VISIBLE_DEVICES=7 bash DrivoR/scripts/viz/run_encoder_feature_pca.sh [--output-dir DIR] [--images JPG ...]
DRIVOR_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DRIVOR_VIZ_SCRIPT=encoder_feature_pca.py exec bash "${DRIVOR_SCRIPT_DIR}/run_visualize_proposals_bev.sh" "$@"
