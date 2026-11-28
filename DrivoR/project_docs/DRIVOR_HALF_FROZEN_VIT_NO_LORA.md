# 半量改动 6B：原生冻结 ViT，不使用 LoRA

新增独立版本 `a28_frozen_vit_no_lora`，直接继承 A28 的模型和监督配置。当前帧与未来帧共用一个原生 DINOv3 ViT-L，加载预训练权重后完全冻结，构造时不插入任何 LoRA 模块；未来目标不使用 EMA，也不反传。旧 `a28_frozen_vit` 的配置、权重和 91.7169 分结果保留为历史记录。

| 配置项 | 新版 |
|---|---|
| ViT 权重 | `/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/weights/dinov3/vitl16/model.safetensors` |
| LoRA | `image_backbone.use_lora=false`、`lora_rank=0`，不存在 Q/V adapter 参数 |
| ViT 更新 | `finetune=false`、`freeze_current_vit=true`；全部参数冻结，native ViT 保持 eval 模式 |
| 未来编码器 | `teacher_mode=shared`，直接引用同一个冻结 ViT，无第二份 EMA 编码器 |
| 可训练部分 | 视觉 neck、ego、Action/Register DiT、融合 Scorer；沿用 A28 |
| 图像与输出 | 当前单前视 672×1152、3024 patch K/V；每候选 8 个轨迹点、32×1024 未来 register，共 64 候选 |
| GT 和 loss | H＋有效 D8；`L1(H) + 0.5 L1(D8) + Rv(H,D8) + Lscore`；独立 nearest 匹配，允许多个 GT 选择同一 proposal |
| 数据与训练 | 半量 42,555 train 场景、原 18,179 val；8机×8卡、global batch64、seed2、25轮、16,625步 |
| 保存和测试 | 每轮保存权重、FP32 val；训练结束自动 FP32 navtest |

旧版的 LoRA B 矩阵是零初始化，且训练开始前也被整体冻结，因此仅保留这些模块并不意味着给原生 Q/V 增加了非零更新。6B 按新的要求彻底移除这些模块并重新训练，用单独的目录记录结果；旧版分数不代填为新版结果。

训练并测试：

```bash
cd /cpfs29jb/data/zhaozc/project/drive_future
bash DrivoR/scripts/training/run_drivor_half_a28_frozen_vit_no_lora_train_eval.sh
```

只训练：

```bash
bash DrivoR/scripts/training/run_drivor_half_a28_frozen_vit_no_lora_training.sh
```

单独测试这次新训练的权重：

```bash
bash DrivoR/scripts/evaluation/run_drivor_half_ablation_evaluation.sh \
  a28_frozen_vit_no_lora /absolute/path/to/new/last.ckpt
```

输出目录：

```text
DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a28_frozen_vit_no_lora/<RunID>
DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28_frozen_vit_no_lora/<RunID>
```

[模型配置](../navsim/planning/script/config/common/agent/drivoR_half_a28_frozen_vit_no_lora.yaml) · [训练配置](../navsim/planning/script/config/training/half_a28_frozen_vit_no_lora.yaml) · [本地验证记录](../exp/navtrain_half_ablations/validation_frozen_vit_no_lora_20261026/validation.json)。

本地完成 7 项定向检查，覆盖新配置、8×8 启动参数、FP32 测试路由、小模型联合前向/反传/权重恢复，以及原生 ViT 数值对照。另在本地 GPU 0 使用真实 ViT-L 预训练权重和生产分辨率验证：LoRA 模块为 0、ViT 可训练参数为 0，一步更新后全部 ViT 参数不变而 neck 更新；当前视觉输出与原生前向一致，未来输出为 `[1,1,8,4,1024]`。这些检查不代表 NAVSIM 性能结果。

已安排到 `dlc1gh1ibvu2j54q` 当前训练和测试之后：[续接记录](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/chain_frozen_vit_no_lora_20261026_111432/README.md)。
