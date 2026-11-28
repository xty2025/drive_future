# 全量 A28：D8 权重、双端编码器 EMA 与 A27 复现（7 组）

结果更新：2026-11-17 01:27（北京时间）。本次补入相关双端视觉及A28后续六份训练＋最终last.ckpt结果；逐epoch补测不加入本次结果更新。

本批次已准备七组代码、配置和启动命令。**2026-11-07 已安排全部七组：第 1、2、7 组见第 7 节，第 3、4、5 组续接见第 8 节；第 6 组按最新要求从原队列撤出，独立提交为 `dlc18onp57b25zc1`，见第 9 节。** 按最新确认，使用 **SAM1 和 SAM3**。所有实验以当前加速复现版 A28 为基线，ActionDiT 加载原 A28 的预训练权重；当前图像编码器从各自官方预训练权重开始，仅微调 Q/V LoRA；未来图像编码器通过 EMA 更新。

## 1. 七组实验

| 编号 | 启动名称 | 当前图像编码器 | 未来编码器及读出 | D8 轨迹 loss 系数 | Scorer 读预测 Register |
|---|---|---|---|---:|---|
| 1 | `a28_d8_weight1` | DINOv3 ViT-L/16，LoRA | DINOv3 EMA，原生 4 Register/帧 | **1.0** | 是 |
| 2 | `a28_dinov2_ema_patch4` | DINOv2 ViT-L/14 reg4，LoRA | DINOv2 EMA，原生 patch → 2×2 pooling | 0.5 | 是 |
| 3 | `a28_sam1_both_ema_patch4` | SAM1 ViT-L/16，LoRA | SAM1 EMA，原生 patch → 2×2 pooling | 0.5 | 是 |
| 4 | `a28_sam3_both_ema_patch4` | SAM3 官方图像主干，LoRA | SAM3 EMA，原生 patch → 2×2 pooling | 0.5 | 是 |
| 5 | `a28_vjepa2_both_ema_patch4` | V-JEPA 2 ViT-L/16，LoRA | V-JEPA 2 EMA，原生 patch → 2×2 pooling | 0.5 | 是 |
| 6 | `a28_vjepa21_both_ema_patch4` | V-JEPA 2.1 ViT-L/16，LoRA | V-JEPA 2.1 EMA，原生 patch → 2×2 pooling | 0.5 | 是 |
| 7 | `a27_repeat` | DINOv3 ViT-L/16，LoRA | DINOv3 EMA，原生 4 Register/帧 | 0.5 | **否** |

第 1 组把 `config.pseudo_expert.weight` 从 0.5 改为 1.0，即轨迹项从 `L_human + 0.5 × L_D8` 改为 `L_human + 1.0 × L_D8`。未来特征 loss 的系数、human/D8 未来监督配方与 Scorer loss 保持 A28 设置。

第 2 组应与已经完成的“双端 DINOv2 + EMA + 原生 Register”比较，检验同一编码器下 Register 与 pooled patch 的差别。DINOv2 的原生 CLS/Register 仍参与编码，但未来目标只读取 patch，排除前 5 个 prefix token。

第 7 组是 A27 的独立重跑：保留 H+D8 轨迹监督、未来预测、未来 loss 和 EMA，关闭 Scorer 的 Register 输入。

## 2. 统一训练与测试配方

- 数据：全量 `navtrain`，当前过滤后 **85,109** 个训练样本；使用独立验证集。
- 训练：8 节点 × 8 GPU，全局 batch 64，25 epoch，预期 33,250 optimizer updates；LR 峰值 2e-4，warmup 3,325 steps 后 cosine 衰减。调度器仍按实际训练样本数校验。
- ActionDiT：原 A28 预训练版本，hidden 256、FFN 1024、30 层、24 heads × head_dim 128；保留原连续 RoPE，不新增 action 学习 PE。
- 视觉：当前输入 H×W = 672×1152，未来帧 384×384；当前 LoRA rank 32，仅 Q/V，基础 ViT 权重冻结。
- 未来：human + D8 共 9 条监督轨迹、8 个未来时间点、每帧 4 个 1024 维 token；对这 32 个未来 token 加噪，未来目标停止梯度。
- EMA：衰减 0.999，每次 optimizer step 后更新一次。平均的是当前编码器的**有效 Q/V 权重** `W + B @ A`，不是分别平均两个 LoRA 因子；基础 K 和其他冻结参数保持不变。EMA 副本不包含当前侧的 1024→256 neck。
- 加速：BF16 训练、视觉 block gradient checkpointing、ActionDiT checkpointing 关闭、推理 K/V cache 开启、10 步动作采样；沿用当前 A28 的设置。
- 随机流：训练公共 seed=2，模型随机流沿用 `2 + global_rank`；训练中验证使用 FP32。训练结束后自动进行 **FP32、按场景固定 seed=2 的 navtest**。中间 val 与最终 navtest 是两套评估协议，不能直接当同一读数。

原 A28 ActionDiT 预训练文件：

```text
/cpfs29jb/data/zhaozc/project/FastWam_re/checkpoints/ActionDiT_linear_interp_Wan22_alphascale_256hdim_1024ffn_3outdim.pt
```

## 3. 官方编码器适配

SAM1 加载官方 `sam_vit_l_0b3195.pth` 的完整图像编码器并严格核对参数，取最后一层的 **1024 维原生 patch**，省去后面的 256 维分割 neck 和分割头。原生绝对位置表按实际输入 grid 插值，relative position 保留官方规则。

SAM3 使用官方发布图像主干：**1024 宽、32 层、patch14**，不是另造一个 24 层 ViT-L。加载 `sam3.pt` 中图像 trunk 的参数，保持官方 absolute-position tiling 与 RoPE 插值规则。当前 grid 为 48×82，未来 grid 为 27×27；两端各自生成 global-attention RoPE buffer，EMA 不复制当前帧的位置相位。SAM3 输入使用官方 `(RGB−0.5)/0.5` 归一化。

SAM3 官方 MLP 的 fused `addmm_act` 是推理专用：会 detach、强制 BF16，并在启用梯度时抛错。本批当前侧及其 EMA 副本使用相同预训练层和参数名的 **Linear → GELU → Linear** 运算，支持 LoRA 反向传播和 FP32 测试；未改变层宽、层数或加载参数。旧的独立冻结教师分支保持原实现。

V-JEPA 2 使用官方视频编码器：对每张图片复制成同一帧的 2-frame tubelet，分别编码；不把两个不同的未来时间点混在一个 tubelet。V-JEPA 2.1 使用官方单图分支。两组当前端和未来端采用相同的原生图像处理规则。

patch pooling 均为原生二维网格的 `adaptive_avg_pool2d(2,2)`，按固定空间顺序得到每帧 4 个 token；不跨未来时间点 pooling。SAM3/DINOv2 的 patch14 在 384 输入上得到原生 27×27 grid，SAM1/V-JEPA 的 patch16 得到 24×24 grid。

官方权重已在本地准备好：

| 编码器 | 文件（目录均位于 `/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/weights/`） |
|---|---|
| DINOv3 | `dinov3/vitl16/model.safetensors` |
| DINOv2 | `dinov2/vitl14_reg4/dinov2_vitl14_reg4_pretrain.pth` |
| SAM1 | `sam1/vitl/sam_vit_l_0b3195.pth` |
| SAM3 | `sam3/official/sam3.pt` |
| V-JEPA 2 | `vjepa2/vitl/target_encoder.safetensors` |
| V-JEPA 2.1 | `vjepa2_1/vitl/ema_encoder.safetensors` |

## 4. 配置文件

训练配置目录：`/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/`。
对应 agent 配置目录：`/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/`。

| 编号 | 训练 YAML | Agent YAML |
|---|---|---|
| 1 | `gapfill_a28_d8_weight1.yaml` | `drivoR_gapfill_a28_d8_weight1.yaml` |
| 2 | `gapfill_a28_dinov2_ema_patch4.yaml` | `drivoR_gapfill_a28_dinov2_ema_patch4.yaml` |
| 3 | `gapfill_a28_sam1_both_ema_patch4.yaml` | `drivoR_gapfill_a28_sam1_both_ema_patch4.yaml` |
| 4 | `gapfill_a28_sam3_both_ema_patch4.yaml` | `drivoR_gapfill_a28_sam3_both_ema_patch4.yaml` |
| 5 | `gapfill_a28_vjepa2_both_ema_patch4.yaml` | `drivoR_gapfill_a28_vjepa2_both_ema_patch4.yaml` |
| 6 | `gapfill_a28_vjepa21_both_ema_patch4.yaml` | `drivoR_gapfill_a28_vjepa21_both_ema_patch4.yaml` |
| 7 | `gapfill_a27_repeat.yaml` | `drivoR_gapfill_a27_repeat.yaml` |

## 5. 启动命令

在 DLC 的 **8 节点、每节点 8 GPU 的 PyTorch 分布式任务**中，选择以下一条作为任务命令；平台注入节点编号和主节点地址。七条命令分别对应七个实验，不能在同一资源组里并发执行。该入口完成训练后，由主节点自动启动最终 seed=2 测试。

```bash
# 1. A28：D8 轨迹 loss 权重 1.0
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_dual_ema_suite.sh 1

# 2. 双端 DINOv2 + EMA：未来 patch pooling4
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_dual_ema_suite.sh 2

# 3. 双端 SAM1 ViT-L + EMA：未来 patch pooling4
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_dual_ema_suite.sh 3

# 4. 双端 SAM3 官方图像主干 + EMA：未来 patch pooling4
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_dual_ema_suite.sh 4

# 5. 双端 V-JEPA 2 ViT-L + EMA：未来 patch pooling4
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_dual_ema_suite.sh 5

# 6. 双端 V-JEPA 2.1 ViT-L + EMA：未来 patch pooling4
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_dual_ema_suite.sh 6

# 7. A27 独立复现
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_dual_ema_suite.sh 7
```

入口也接受表中完整启动名称。输出位于 `/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_<启动名称>/<DRIVOR_RUN_ID>/`，训练和评估分目录保存。默认 run ID 含实验名与 DLC 的 `PAI_JOB_ID`；手动启动多节点或在同一个 DLC 重跑同一组时，应显式设置一个所有节点一致的新 `DRIVOR_RUN_ID`。

只查看配置、不会启动训练：

```bash
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_dual_ema_suite.sh 4 --cfg job --package agent --resolve
```

## 6. 验证记录

验证文件保存在 `/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_dual_ema_20261107/`：

本批验证结果：**18 项测试、14 份训练/测试配置、7 组真实场景与官方权重检查全部通过**。

- `launcher_validation.json`：通过实际启动入口解析 7 组训练及 7 组测试配置，核对预训练初始化、全量数据、加速参数、架构一致性与权重存在性。
- `unit_tests.log`：有效 Q/V EMA 的手写计算对照、目标停止梯度、未来帧独立性、教师 checkpoint 恢复、SAM3 位置相位分离及支持反向传播的 MLP 检查。
- `gpu_smoke.json`：官方权重、真实 navtrain 场景、真实 metric cache 下的 H/D8/未来 loss 前向与反向、一次临时 optimizer step 的 EMA 更新，以及不读取未来 GT 的 FP32 推理检查。

这些检查只验证代码可运行和信息流正确，**不提供本批实验的 PDMS 结果**。正式性能须等 25 epoch 训练与固定 seed=2 的最终测试完成后，再填入现有 A28 消融主表。

## 7. 第 1、2、7 组 DLC 续接记录

2026-11-07 已按以下顺序续接，三个 DLC 共 24 个节点均已启动续接管理程序。启动条件为上一组八节点全部成功退出、完整 12,146 场景 navtest CSV 有效、各节点 GPU 空闲；保留原有容器管理进程。新任务训练结束后自动执行 FP32、按场景固定 seed=2 的测试；出错时保留容器。

| 实验 | DLC | 直接前置实验 | 续接后初始状态 |
|---|---|---|---|
| 1：D8 轨迹 loss 权重 1.0 | `dlcqj93bfsea2kzc` | A28＋独立冻结 SAM3 未来 patch4 教师 | 等待 SAM3 最终测试完成 |
| 2：双端 DINOv2＋EMA，未来 patch4 | `dlcrd7vgrx8497pl` | A28 Register 前置 | 上一组训练和测试已完成，新任务已启动 |
| 7：A27 独立重跑 | `dlcslntvvurid4mv` | A28 当前 ViT 实时权重、未来 stop-grad | 上一组训练和测试已完成，新任务已启动 |

本批 run ID 后缀统一为 `seed2_20261107_162126`；各实验使用独立输出目录。

续接计划目录：`/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_dual_ema_20261107_162126/`。
24 节点回执及核验记录：[queue_verification.json](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_dual_ema_followup_20261107/queue_verification.json)。表中状态是续接时的记录，实时状态以该计划目录下的 `watchers/<DLC>/node0.json` 及训练日志为准。

## 8. 第 3、4、5 组 DLC 续接记录

2026-11-07 已接到三个 DLC 的真实队尾。第 6 组随后按用户要求改为独立任务，原容器的八节点续接程序已重新载入只含第 5 组的队列。

| DLC | 当前前置任务 | 后续顺序 | 续接时状态 |
|---|---|---|---|
| `dlc1aktix72nfi39` | A28 NAVSIM v2 10 epoch 训练，`a28_nav2_seed2_64gpu_run1` | **3：双端 SAM1＋EMA，未来 patch4** | 等待原训练命令完成 |
| `dlcrd7vgruhrjp07` | A28 独立冻结 V-JEPA2.1 未来教师，`gapfill_a28_vjepa21_patch4_seed2_20261106_123415` | **4：双端 SAM3＋EMA，未来 patch4** | 等待原训练和完整 navtest 完成 |
| `dlc16mhamjyg8qtw` | FastWAM 重试，`fastwam_query_regression_seed42_retry_20261107_163738` | **5：双端 V-JEPA2＋EMA，未来 patch4** | 等待原训练命令完成 |

前置 NAVSIM v2 和 FastWAM 的入口是训练命令，因此核验它们真实的 **8 节点成功退出记录**；不会要求不存在的 navtest CSV，也不会伪造指标。A28 的前置继续要求 8 节点成功退出、完整 12,146 场景有效 navtest CSV。所有接棒还要求各节点 GPU 空闲，并经 8 节点同步确认。

三组均使用全量 navtrain、25 epoch、预训练 A28 ActionDiT、当前加速配方，训练后自动进行 FP32、按场景固定 seed=2 的 navtest。任意前置或新任务失败时保留容器，等待检查。

已在续接目录中保存运行源码及配置，模型权重和数据使用原有路径；后续编辑工作目录不影响这批排队任务的实现。三组 run ID 后缀统一为 `seed2_20261107_203537`。

续接计划目录：`/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_dual_ema_3456_20261107_203537/`。
初次部署回执及状态核验：[queue_verification.json](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_dual_ema_followup_3456_20261107/queue_verification.json)。该目录还有 8 份实际训练/测试配置核验及 6 项完成条件测试记录；记录中已附第 6 组独立迁移的最新核验。

## 9. 第 6 组改为独立 DLC 任务

2026-11-07 已按最新要求，撤出原来排在第 5 组后面的第 6 组，独立提交 **`dlc18onp57b25zc1`**；无需等待第 5 组完成。服务端回读已核对任务所有者、工作空间、8 节点×8 GPU、镜像、数据挂载与实际启动命令。创建时平台状态为 `Creating`；2026-11-07 22:36 回读为 **`Queuing`（等待平台分配资源）**，截至2026-11-08 12:04已启动训练，实时状态以 DLC 及训练日志为准。

| 实验 | DLC | 调度方式 | 训练与测试 |
|---|---|---|---|
| **6：双端 V-JEPA2.1＋EMA，未来 patch4** | `dlc18onp57b25zc1` | **独立任务，已启动训练** | 全量 navtrain，25 epoch；预训练 A28；训练后 FP32、逐场景 seed=2 navtest |

该任务使用上述同一批已验证源码，当前 V-JEPA2.1 ViT-L 做 Q/V LoRA 微调，未来编码器通过有效权重 EMA 0.999 更新；384×384 原生 patch 按 2×2 pooling 得到每帧 4 个 token。保留 H＋0.5×D8、Register 输入 Scorer 和当前加速配方。所有节点完成训练和最终测试后保留 24 小时，训练或测试出错时保留容器。

新 run ID：`gapfill_a28_vjepa21_both_ema_patch4_seed2_20261107_222940`。旧 run ID `gapfill_a28_vjepa21_both_ema_patch4_seed2_20261107_203537` 已在启动前取消，八节点均已核验只保留第 5 组，不会重复启动第 6 组。

提交与迁移记录：[README.md](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vjepa21_both_ema_20261107_222940/README.md)；[migration_verification.json](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vjepa21_both_ema_20261107_222940/migration_verification.json)。

训练输出：`/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vjepa21_both_ema_patch4/gapfill_a28_vjepa21_both_ema_patch4_seed2_20261107_222940`。

最终测试输出：`/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa21_both_ema_patch4/gapfill_a28_vjepa21_both_ema_patch4_seed2_20261107_222940`。

## 10. 本批当前状态（2026-11-10 02:26）

前置的独立冻结SAM1、SAM3、V-JEPA2、V-JEPA2.1未来教师已完成正式测试，分别93.7514、93.8918、93.7260、94.0265；已写入[A28主表](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/A28_FAMILY_HISTORY_AND_CURRENT_20261106.md)。这四份不是本表双端编码器＋EMA的结果。

| 编号 | 实验 | DLC | 当前状态 | 本批完整navtest |
| --- | --- | --- | --- | --- |
| 1 | D8轨迹loss权重1.0 | `dlcqj93bfsea2kzc` | 25轮与完整seed2/FP32 navtest完成 | [**93.9214**][r-GF-a28_d8_weight1] |
| 2 | 双端DINOv2＋EMA，未来patch4 | `dlcrd7vgrx8497pl` | 25轮与完整seed2/FP32 navtest完成 | [**93.6368**][r-GF-a28_dinov2_ema_patch4] |
| 3 | 双端SAM1＋EMA，未来patch4 | `dlc1aktix72nfi39` | 25轮与完整seed2/FP32 navtest完成 | [**92.5093**][r-GF-a28_sam1_both_ema_patch4] |
| 4 | 双端SAM3＋EMA，未来patch4 | `dlcrd7vgruhrjp07` | 25轮与完整seed2/FP32 navtest完成 | [**93.1880**][r-GF-a28_sam3_both_ema_patch4] |
| 5 | 双端V-JEPA2＋EMA，未来patch4 | `dlc16mhamjyg8qtw` | 25轮与完整seed2/FP32 navtest完成 | [**91.3867**][r-GF-a28_vjepa2_both_ema_patch4] |
| 6 | 双端V-JEPA2.1＋EMA，未来patch4 | `dlc18onp57b25zc1` | 25轮与完整seed2/FP32 navtest完成 | [**94.0718**][r-GF-a28_vjepa21_both_ema_patch4] |
| 7 | A27独立重跑 | `dlcslntvvurid4mv` | 25轮与完整seed2/FP32 navtest完成 | [**93.6870**][r-GF-a27_repeat] |

本批第1～7组正式navtest均已完成，新增SAM3为93.1880；第11节的冻结DINOv2 patch4补充实验也已完成94.0556。中间val不作为最终性能。[最新135份正式CSV、配置与配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261110/evidence.json)。此前各日期的审计和结果继续保留。

## 11. 补充实验：预训练A28＋冻结DINOv2，未来patch池化4个

基线是已完成的“预训练A28＋原RoPE＋未来独立冻结DINOv2原生4个Register”（93.6771）。本组仅把未来目标读出改为`dinov2_patches`、`pooling_grid: [2, 2]`；使用同一官方DINOv2 ViT-L/14 reg4权重，CLS/Register仍参与编码器内部注意力，目标只读取它们之后的原生patch。384×384得到27×27 patch网格，逐帧空间池化成4×1024，8帧合计32个token；加噪和未来loss使用同一池化表示。

当前仍是DINOv3 ViT-L Q/V LoRA32；未来教师永久冻结、无EMA更新、目标stop-grad；预测未来token仍送Scorer。DiT仍加载原A28指定预训练权重并使用continuous RoPE。全量navtrain 85,109场景、25轮、64卡、H＋0.5D8、现有加速及训练后逐场景seed2/FP32测试均沿用基线。

配置：[训练YAML](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_dinov2_frozen_patch4.yaml) · [Agent YAML](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_a28_dinov2_frozen_patch4.yaml)。

```bash
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh a28_dinov2_frozen_patch4
```

**本组25轮训练和八节点完整正式navtest已完成，PDMS为[**94.0556**][r-GF-a28_dinov2_frozen_patch4]。** 实际run ID为`gapfill_a28_dinov2_frozen_patch4_seed2_20261108_160744`，对应训练/测试配置和最终last.ckpt已核对；同配方原生Register→patch4为+0.3785，完整对照见第15节。部署时的容器保留策略继续按既有命令执行，本次仅更新结果文档。

[配置与原冻结Register运行的逐项核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_dinov2_frozen_patch4_20261108/config_validation.json)确认模型配置仅改目标类型和池化网格；真实训练／测试入口与队列快照配置均解析通过，已有池化、固定教师及Register读出行为测试3项通过。[八节点续接核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_dinov2_frozen_patch4_20261108/queue_verification.json)。尚无本组正式性能结果，已列入A28主表和未来编码器子表待测行。

## 12. 本批三组已完成结果与A27审计

| 新完成实验 | 固定seed2/FP32 navtest | 对照 | 差值 | 136-log配对95%区间 |
| --- | ---: | --- | ---: | --- |
| A27第二次重跑：未来仅辅助，Scorer不读R | [**93.6870**][r-GF-a27_repeat] | 上次A27 94.1242 | -0.4372 | [-0.7777,-0.1170] |
| A28：D8轨迹loss权重0.5→1.0 | [**93.9214**][r-GF-a28_d8_weight1] | A28 94.0420 | -0.1206 | [-0.4651,+0.2138] |
| 双端DINOv2 EMA：未来原生patch池化4个 | [**93.6368**][r-GF-a28_dinov2_ema_patch4] | 双端DINOv2 EMA原生R 94.0391 | -0.4023 | [-0.7494,-0.0725] |

三组均已核对25轮、33,250次optimizer与EMA更新（各组实际教师模式适用）、8节点成功退出及12,146个有效、唯一navtest场景；最终权重、逐场景seed2、FP32协议一致。新结果并列保留，未覆盖上一轮A27。

**A27不能再被单次94.1242概括为“不读Register更好”。** 同配方第二次93.6870，比最新A28低0.3550；第一次则高0.0822。两次A27相差0.4372，固定权重测试log配对区间不跨0，但区间不包含训练重复的方差。两次同seed的A28只差0.0111，不能据此假定A27也有同等稳定性。

**D8轨迹权重1.0没有显示收益。** 93.9214相对A28为−0.1206，区间跨0；仅将轨迹项从H＋0.5D8改为H＋1.0D8，未来H/D8监督及Scorer输入保持。不能从单次结果宣布1.0必然更差。

**双端DINOv2 EMA由原生Register改为patch4，本次下降0.4023。** 两组同为当前DINOv2 LoRA、未来DINOv2有效权重EMA、预训练原DiT与原RoPE、384×384，每帧4个1024维目标；只改未来读出。该差值的固定权重测试log区间不跨0，是比混合“当前DINOv3＋冻结未来DINOv2”的比较更直接的读出消融。DINOv3 EMA原生R→patch4为−0.1007，旧随机／学习PE配方DINOv3为+0.0249，因此pooling效果依赖编码器与配方，不能概括为patch普遍更好或更差；训练重复仍未覆盖。

[A27实际配置、代码、loss／LR／val与反向复现性分析](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/A28_FAMILY_HISTORY_AND_CURRENT_20261106.md)。

[r-GF-a28_d8_weight1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_d8_weight1/gapfill_a28_d8_weight1_seed2_20261107_162126/2026.11.08.16.44.59.csv
[c-GF-a28_d8_weight1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_d8_weight1/gapfill_a28_d8_weight1_seed2_20261107_162126/code/hydra/config.yaml
[k-GF-a28_d8_weight1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_d8_weight1/gapfill_a28_d8_weight1_seed2_20261107_162126/lightning_logs/version_0/checkpoints/last.ckpt
[s-GF-a28_d8_weight1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_d8_weight1/gapfill_a28_d8_weight1_seed2_20261107_162126/seed_protocol.json
[r-GF-a28_dinov2_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov2_ema_patch4/gapfill_a28_dinov2_ema_patch4_seed2_20261107_162126/2026.11.08.17.53.42.csv
[c-GF-a28_dinov2_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov2_ema_patch4/gapfill_a28_dinov2_ema_patch4_seed2_20261107_162126/code/hydra/config.yaml
[k-GF-a28_dinov2_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov2_ema_patch4/gapfill_a28_dinov2_ema_patch4_seed2_20261107_162126/lightning_logs/version_0/checkpoints/last.ckpt
[s-GF-a28_dinov2_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov2_ema_patch4/gapfill_a28_dinov2_ema_patch4_seed2_20261107_162126/seed_protocol.json
[r-GF-a27_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a27_repeat/gapfill_a27_repeat_seed2_20261107_162126/2026.11.08.16.30.41.csv
[c-GF-a27_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a27_repeat/gapfill_a27_repeat_seed2_20261107_162126/code/hydra/config.yaml
[k-GF-a27_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a27_repeat/gapfill_a27_repeat_seed2_20261107_162126/lightning_logs/version_0/checkpoints/last.ckpt
[s-GF-a27_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a27_repeat/gapfill_a27_repeat_seed2_20261107_162126/seed_protocol.json

## 13. 双端SAM1与V-JEPA2.1：正式结果及对应教师比较（2026-11-09 10:36）

**两组均已核对全量navtrain 85,109场景、18,179独立val、25轮／33,250次更新、八节点成功退出及12,146个有效、唯一navtest场景。** 原Action-DiT仍加载A28预训练并保留原RoPE；H＋0.5D8轨迹和H＋D8未来监督不变，未来384×384原生patch逐帧空间2×2池化为4×1024，8帧共32个token。当前端Q/V LoRA训练，未来端EMA更新，预测未来token继续进入Scorer。实际训练与测试Agent配置逐项一致，最终测试只恢复本组last.ckpt，逐场景seed2／FP32；不使用中间val作主成绩。

| 新完成实验：当前LoRA＋未来EMA，patch池化4个/帧 | 正式navtest PDMS | Δ对A28 94.0420 | 136-log配对95%区间 |
| --- | ---: | ---: | --- |
| 双端SAM1 ViT-L | [**92.5093**][r-GF-a28_sam1_both_ema_patch4] | -1.5327 | [-2.0430,-1.0577] |
| 双端V-JEPA2.1 ViT-L | [**94.0718**][r-GF-a28_vjepa21_both_ema_patch4] | +0.0298 | [-0.3586,+0.4000] |

| 未来编码器／相同patch4读出 | 当前DINOv3 LoRA＋未来独立冻结 | 双端同编码器LoRA＋未来EMA | 后者减前者 | 136-log配对95%区间 |
| --- | ---: | ---: | ---: | --- |
| SAM1 ViT-L | [93.7514][r-GF-a28_sam1_patch4] | [**92.5093**][r-GF-a28_sam1_both_ema_patch4] | -1.2422 | [-1.7313,-0.7877] |
| V-JEPA2.1 ViT-L | [94.0265][r-GF-a28_vjepa21_patch4] | [**94.0718**][r-GF-a28_vjepa21_both_ema_patch4] | +0.0453 | [-0.3188,+0.3880] |

**双端SAM1这份训练结果明显低于A28，也低于保留当前DINOv3、只换冻结SAM1未来教师的版本。** 相对A28为-1.5327，相对冻结SAM1为-1.2422，上述固定权重测试log区间均不跨0。同为双端LoRA／EMA＋patch4时，DINOv3为93.9413、DINOv2为93.6368；双端SAM1的差值分别为-1.4320／-1.1276。EP相对A28为-3.6672，NC和TTC分别变化+0.0494／+0.0659；总分下降伴随进度项明显降低，现有分项尚不能区分候选覆盖与Scorer排序的贡献。

**双端V-JEPA2.1接近A28，尚未证明稳定提分。** 相对A28为+0.0298，相对冻结V-JEPA2.1为+0.0453，区间均跨0；相对DINOv3 EMA patch4为+0.1305，区间也跨0。它的EP相对A28为-0.6038，TTC为+0.5516，近似总分下存在分项取舍。

**“仅换冻结未来教师”与“双端更换＋EMA”的对比同时改变当前视觉和未来权重更新方式，不能把差值单独归因于EMA。** 两组新实验也不是随机DiT／学习PE配方。当前证据支持保留SAM1下降和V-JEPA2.1接近A28的观测；不能概括为所有双端编码器或所有patch目标都有相同效果。区间只覆盖指定训练checkpoint、固定推理seed和136个navtest log的配对bootstrap，不包含独立训练seed方差。

最后一轮val：SAM1 91.9331、V-JEPA2.1 92.9692；与正式navtest分开列示。双端V-JEPA2后续已完成91.3867，最新比较见本页新增结果；双端SAM3与冻结DINOv2 patch4现已完成93.1880／94.0556，最新同类比较见本页11月10日更新。

[最新131份正式CSV、配置与配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261109/evidence.json)。

[r-GF-a28_sam1_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_sam1_both_ema_patch4/gapfill_a28_sam1_both_ema_patch4_seed2_20261107_203537/2026.11.09.09.16.19.csv
[c-GF-a28_sam1_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_sam1_both_ema_patch4/gapfill_a28_sam1_both_ema_patch4_seed2_20261107_203537/code/hydra/config.yaml
[s-GF-a28_sam1_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_sam1_both_ema_patch4/gapfill_a28_sam1_both_ema_patch4_seed2_20261107_203537/seed_protocol.json
[k-GF-a28_sam1_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_sam1_both_ema_patch4/gapfill_a28_sam1_both_ema_patch4_seed2_20261107_203537/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_vjepa21_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa21_both_ema_patch4/gapfill_a28_vjepa21_both_ema_patch4_seed2_20261107_222940/2026.11.09.03.37.00.csv
[c-GF-a28_vjepa21_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vjepa21_both_ema_patch4/gapfill_a28_vjepa21_both_ema_patch4_seed2_20261107_222940/code/hydra/config.yaml
[s-GF-a28_vjepa21_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa21_both_ema_patch4/gapfill_a28_vjepa21_both_ema_patch4_seed2_20261107_222940/seed_protocol.json
[k-GF-a28_vjepa21_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vjepa21_both_ema_patch4/gapfill_a28_vjepa21_both_ema_patch4_seed2_20261107_222940/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_sam1_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_sam1_patch4/gapfill_a28_sam1_patch4_seed2_recovery_20261106_134101/2026.11.07.15.12.49.csv
[r-GF-a28_vjepa21_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa21_patch4/gapfill_a28_vjepa21_patch4_seed2_20261106_123415/2026.11.08.15.31.55.csv

## 14. 双端V-JEPA2＋EMA patch4：正式结果与同类对照（2026-11-09 15:02）

正式PDMS为[**91.3867**][r-GF-a28_vjepa2_both_ema_patch4]，相对A28为-2.6553。全量navtrain 85,109场景、25轮／33,250步、八节点退出码均为0；相同12,146个有效、唯一场景的逐场景seed2／FP32 navtest，实际训测Agent类及模型配置一致。当前V-JEPA2 ViT-L Q/V LoRA训练、未来V-JEPA2 EMA，384×384原生patch逐帧2×2池化为4×1024；H＋0.5D8轨迹、H＋D8未来、Scorer读取32个预测未来token均保留。

| 双端V-JEPA2直接对照 | 对照PDMS | 双端V-JEPA2 PDMS | 后者减前者 | 136-log配对95%区间 |
| --- | ---: | ---: | ---: | --- |
| A28：双端DINOv3，EMA原生Register | [94.0420][r-GF-a28_repeat] | [**91.3867**][r-GF-a28_vjepa2_both_ema_patch4] | -2.6553 | [-3.2154,-2.1091] |
| 当前DINOv3＋未来冻结V-JEPA2，patch4 | [93.7260][r-GF-a28_vjepa2_patch4] | [**91.3867**][r-GF-a28_vjepa2_both_ema_patch4] | -2.3393 | [-2.8777,-1.8141] |
| 双端V-JEPA2.1＋EMA，patch4 | [94.0718][r-GF-a28_vjepa21_both_ema_patch4] | [**91.3867**][r-GF-a28_vjepa2_both_ema_patch4] | -2.6851 | [-3.1967,-2.1719] |
| 双端DINOv3＋EMA，patch4 | [93.9413][r-GF-a28_dino_patch4] | [**91.3867**][r-GF-a28_vjepa2_both_ema_patch4] | -2.5546 | [-3.1106,-2.0087] |

**双端V-JEPA2这次明显下降，不能与仅替换冻结未来教师混为同一实验。** 相对A28为-2.6553，相对当前DINOv3＋冻结未来V-JEPA2为-2.3393，相对双端V-JEPA2.1为-2.6851；这些固定权重的测试log区间均不跨0。相对A28，EP为-6.4181，NC和TTC分别为+0.1029／+0.0494，总分下降伴随进度项大幅降低。双端DINOv3／DINOv2／SAM1／V-JEPA2／V-JEPA2.1的EMA patch4分数分别为93.9413／93.6368／92.5093／91.3867／94.0718；SAM3后续已完成93.1880，完整同类对照见本页11月10日更新。从“当前DINOv3＋冻结未来V-JEPA2”到“双端V-JEPA2＋EMA”同时更换当前视觉和教师更新方式，不能将下降单独归因于EMA、patch pooling或Scorer；现有指标也不足以分开候选覆盖与排序贡献。

最后一轮val为89.9684，正式性能采用最终navtest。区间不包含独立训练seed方差。双端SAM3后续已完成93.1880；Proposal32续接的部署记录保留，本页11月10日更新已补齐双端比较。

[最新133份正式CSV、配置与配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261109_afternoon/evidence.json)。

GF-a28_vjepa2_both_ema_patch4证据：[CSV][r-GF-a28_vjepa2_both_ema_patch4] · [实际训练配置][c-GF-a28_vjepa2_both_ema_patch4] · [种子协议][s-GF-a28_vjepa2_both_ema_patch4] · [最终权重][k-GF-a28_vjepa2_both_ema_patch4]。

[r-GF-a28_dino_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dino_patch4/gapfill_a28_dino_patch4_seed2_20261105_083126/2026.11.06.09.04.01.csv
[r-GF-a28_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_repeat/gapfill_a28_repeat_seed2_20261106_123415/2026.11.07.12.53.11.csv
[r-GF-a28_vjepa2_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa2_patch4/gapfill_a28_vjepa2_patch4_seed2_20261106_123415/2026.11.07.15.09.41.csv
[r-GF-a28_vjepa2_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa2_both_ema_patch4/gapfill_a28_vjepa2_both_ema_patch4_seed2_20261107_203537/2026.11.09.14.58.55.csv
[c-GF-a28_vjepa2_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vjepa2_both_ema_patch4/gapfill_a28_vjepa2_both_ema_patch4_seed2_20261107_203537/code/hydra/config.yaml
[s-GF-a28_vjepa2_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa2_both_ema_patch4/gapfill_a28_vjepa2_both_ema_patch4_seed2_20261107_203537/seed_protocol.json
[k-GF-a28_vjepa2_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vjepa2_both_ema_patch4/gapfill_a28_vjepa2_both_ema_patch4_seed2_20261107_203537/lightning_logs/version_0/checkpoints/last.ckpt

## 15. 冻结DINOv2 patch4与双端SAM3：完整结果及对应消融（2026-11-10 02:26）

两项均完成全量navtrain 85,109场景、25轮／33,250次更新和八节点完整训测；18,179个val独立验证。实际训测Agent及模型配置一致，最终恢复各自last.ckpt，正式navtest为相同12,146个有效、唯一场景、逐场景seed2／FP32。预训练原Action-DiT、原continuous RoPE、H＋0.5D8轨迹、H＋D8未来、64候选及Scorer读取32个预测未来token均保留。

| 新完成A28消融：全量navtrain | 正式navtest PDMS | Δ对A28 94.0420 | 136-log配对95%区间 |
| --- | ---: | ---: | --- |
| 当前DINOv3 LoRA＋未来冻结DINOv2，patch池化4个/帧 | [**94.0556**][r-GF-a28_dinov2_frozen_patch4] | +0.0136 | [-0.2914,+0.3146] |
| 当前SAM3 LoRA＋未来SAM3 EMA，patch池化4个/帧 | [**93.1880**][r-GF-a28_sam3_both_ema_patch4] | -0.8540 | [-1.2665,-0.4400] |

| DINOv2未来读出：各自配方内比较 | 原生4个Register/帧 | 原生patch池化4个/帧 | patch−Register | 136-log配对95%区间 |
| --- | ---: | ---: | ---: | --- |
| 当前DINOv3 LoRA＋未来DINOv2永久冻结 | [93.6771][r-GF-a28_dinov2_frozen] | [**94.0556**][r-GF-a28_dinov2_frozen_patch4] | +0.3785 | [+0.0824,+0.6832] |
| 双端DINOv2：当前LoRA＋未来EMA | [94.0391][r-GF-a28_dinov2_ema] | [**93.6368**][r-GF-a28_dinov2_ema_patch4] | -0.4023 | [-0.7494,-0.0725] |

**冻结DINOv2的patch对照已补齐：93.6771→94.0556，提高+0.3785。** 两份实际配置除未来目标从原生Register改为原生patch的2×2池化外一致，仍使用同一个官方ViT-L/14 reg4骨干、永久冻结、384×384、4×1024目标；这不是换成无Register版本的DINOv2权重。相对A28仅+0.0136，区间[-0.2914,+0.3146]跨0，不能宣布已超过主实验。

**DINOv2的patch效应在两套配方里方向相反，不能抹平。** 冻结未来配方为+0.3785，双端EMA配方为−0.4023，响应差+0.7807、配对区间[+0.3283,+1.2688]。但两套配方同时改变当前视觉编码器（DINOv3/DINOv2）和未来教师更新方式（永久冻结/EMA），因此不能把反差单独归因于EMA，也不能概括为DINOv2 patch必然更好。两条配方内读出对照的配置改变更单一；区间仍不包含重新训练的方差。

| 未来独立冻结、同为patch池化4个/帧；当前保持DINOv3 LoRA | PDMS | Δ对冻结DINOv2 patch4 | 136-log配对95%区间 |
| --- | ---: | ---: | --- |
| DINOv2 ViT-L/14 | [**94.0556**][r-GF-a28_dinov2_frozen_patch4] | +0.0000 | 本组参照 |
| SAM1 | [93.7514][r-GF-a28_sam1_patch4] | -0.3041 | [-0.6554,+0.0454] |
| SAM3 | [93.8918][r-GF-a28_sam3_patch4] | -0.1638 | [-0.4205,+0.0918] |
| V-JEPA2 | [93.7260][r-GF-a28_vjepa2_patch4] | -0.3296 | [-0.7612,+0.0872] |
| V-JEPA2.1 | [94.0265][r-GF-a28_vjepa21_patch4] | -0.0291 | [-0.3072,+0.2538] |

这里已将SAM/V-JEPA与相同冻结、相同patch4读出的DINOv2直接比较：DINOv2目前点估计最高，V-JEPA2.1相近；这些教师间差值的配对区间均跨0，不能建立稳定排名。冻结DINOv3现有94.1366是原生Register，DINOv3 patch4现有93.9413是EMA，预训练A28＋冻结DINOv3 patch4仍缺，不能把它们当成完全同条件的冻结patch编码器对照。旧随机DiT＋学习PE的冻结DINOv2 patch4 93.6196继续独立保留。

| 当前LoRA＋未来EMA：同编码器、相同patch4读出 | PDMS | Δ对A28 94.0420 |
| --- | ---: | ---: |
| 双端DINOv3 | [**93.9413**][r-GF-a28_dino_patch4] | -0.1007 |
| 双端DINOv2 | [**93.6368**][r-GF-a28_dinov2_ema_patch4] | -0.4052 |
| 双端SAM1 | [**92.5093**][r-GF-a28_sam1_both_ema_patch4] | -1.5327 |
| 双端SAM3 | [**93.1880**][r-GF-a28_sam3_both_ema_patch4] | -0.8540 |
| 双端V-JEPA2 | [**91.3867**][r-GF-a28_vjepa2_both_ema_patch4] | -2.6553 |
| 双端V-JEPA2.1 | [**94.0718**][r-GF-a28_vjepa21_both_ema_patch4] | +0.0298 |

**双端SAM3为93.1880，相对A28为−0.8540，区间[-1.2665,-0.4400]；相对双端DINOv3 EMA patch4为−0.7533，相对双端V-JEPA2.1为−0.8837。** 后两项区间也不跨0。相对A28，NC/TTC分别为+0.1935/+0.2964个百分点，EP为−2.3266，表明总分下降伴随进度降低，不能仅凭指标解释为网络或EMA代码错误。

当前DINOv3＋冻结未来SAM3为93.8918，改为双端SAM3＋EMA后为-0.7038，区间[-1.1228,-0.2740]。此比较同时更换当前视觉与教师更新方式，不能当成SAM3的单独EMA消融。双端SAM3高于双端SAM1/V-JEPA2的点估计，但完整patch4编码器表中V-JEPA2.1最高、DINOv3次之；接近的分数不等于已验证跨训练seed的稳定排名。

最后一轮val单列：冻结DINOv2 patch4 92.9657，双端SAM3 92.5430；主成绩采用最终navtest。以上区间按136个真实navtest log配对重采样10,000次、seed2，只覆盖指定checkpoint的测试集不确定性，不包含独立训练seed或训练数值分叉的方差。

[最新135份正式CSV、配置与配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261110/evidence.json)。

GF-a28_dinov2_frozen_patch4证据：[CSV][r-GF-a28_dinov2_frozen_patch4] · [实际训练配置][c-GF-a28_dinov2_frozen_patch4] · [种子协议][s-GF-a28_dinov2_frozen_patch4] · [最终权重][k-GF-a28_dinov2_frozen_patch4]。

GF-a28_sam3_both_ema_patch4证据：[CSV][r-GF-a28_sam3_both_ema_patch4] · [实际训练配置][c-GF-a28_sam3_both_ema_patch4] · [种子协议][s-GF-a28_sam3_both_ema_patch4] · [最终权重][k-GF-a28_sam3_both_ema_patch4]。

[r-GF-a28_dinov2_frozen_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov2_frozen_patch4/gapfill_a28_dinov2_frozen_patch4_seed2_20261108_160744/2026.11.09.16.01.05.csv
[c-GF-a28_dinov2_frozen_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov2_frozen_patch4/gapfill_a28_dinov2_frozen_patch4_seed2_20261108_160744/code/hydra/config.yaml
[s-GF-a28_dinov2_frozen_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov2_frozen_patch4/gapfill_a28_dinov2_frozen_patch4_seed2_20261108_160744/seed_protocol.json
[k-GF-a28_dinov2_frozen_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov2_frozen_patch4/gapfill_a28_dinov2_frozen_patch4_seed2_20261108_160744/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_sam3_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_sam3_both_ema_patch4/gapfill_a28_sam3_both_ema_patch4_seed2_20261107_203537/2026.11.09.22.07.09.csv
[c-GF-a28_sam3_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_sam3_both_ema_patch4/gapfill_a28_sam3_both_ema_patch4_seed2_20261107_203537/code/hydra/config.yaml
[s-GF-a28_sam3_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_sam3_both_ema_patch4/gapfill_a28_sam3_both_ema_patch4_seed2_20261107_203537/seed_protocol.json
[k-GF-a28_sam3_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_sam3_both_ema_patch4/gapfill_a28_sam3_both_ema_patch4_seed2_20261107_203537/lightning_logs/version_0/checkpoints/last.ckpt

[r-GF-a28_dinov2_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov2_ema/gapfill_a28_dinov2_ema_seed2_20261105_083126/2026.11.06.09.51.13.csv
[r-GF-a28_dinov2_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov2_frozen/gapfill_a28_dinov2_frozen_seed2_20261105_083126/2026.11.06.08.29.12.csv
[r-GF-a28_sam3_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_sam3_patch4/gapfill_a28_sam3_patch4_seed2_20261106_123415/2026.11.07.16.28.24.csv

## 16. 本批后续续接实验：冻结未来DINOv3重复与Proposal16（2026-11-10 10:00）

这两项是A28后续消融，另计入主表，不改变第1节原七组双端实验的编号或成绩。

| 新完成A28消融：全量navtrain | 正式navtest PDMS | Δ对A28 94.0420 | 136-log配对95%区间 | 最后一轮独立val |
| --- | ---: | ---: | --- | ---: |
| 独立永久冻结未来DINOv3：同配方重跑 | [**93.9632**][r-GF-a28_frozen_future_repeat] | -0.0788 | [-0.3581,+0.1762] | 92.7287 |
| 初始化Proposal64→16，训练／验证／测试均16 | [**92.7522**][r-GF-a28_proposals16] | -1.2898 | [-1.7323,-0.8697] | 91.3352 |

**冻结未来DINOv3的优势没有稳定复现：94.1366→93.9632，下降0.1734分。** 本次保存的模型、Trainer、seed及其余训练配置与第一次冻结组一致，仍为独立预训练未来ViT永久冻结、无EMA，当前LoRA／DiT／Scorer从头训练。第一次相对A28为+0.0946，区间[-0.2014,+0.3730]；第二次为-0.0788，区间[-0.3581,+0.1762]，点估计方向反转且两项区间均跨0。两次冻结的差值区间[-0.4581,+0.1017]也跨0。应保留两份权重，不能只选94.1366断言关闭EMA更好，也不能据第二次小幅下降断言EMA必需。

EMA两次为94.0309／94.0420，冻结两次为94.1366／93.9632；这里都是同训练seed2的重复，未形成独立训练seed统计。已确认配置相同不代表整个GPU训练逐位确定；既有默认CUDA反向分叉审计仍适用，但本次尚未量化它对0.1734分差的贡献。实时共享当前ViT且未来stop-grad仍为另一种教师模式（93.8786），不能与独立永久冻结混称为同一次“关闭EMA”实验。

**Proposal16为92.7522，比默认64个候选的A28低1.2898分，配对区间[-1.7323,-0.8697]不跨0。** 已核对实际训练、val和最终测试均为`proposal_num=16`；将它恢复为64后，保存的模型配置与A28主实验完全一致，Trainer、训练seed及其余训练配置也一致。D8数量、未来32R与动作8pose没有同步减少。该比较是独立重训后候选数16／64的整体配方差异，不能解释成同一checkpoint只在推理时删去48条候选。

相对A28，EP为-1.9957、DAC为-0.4940、TTC为-0.4034个百分点，NC为-0.0247，DDC反而为+1.0168。总分下降伴随进度与可行驶区域合规降低；候选覆盖、训练匹配以及Scorer排序都可能参与，现有总分和分项没有分开其贡献。16个候选的最后一轮val为91.3352，与最终navtest下降方向一致。该段记录的是11月10日10:00的截点；截至2026-11-11 10:33，Proposal32／128已完成93.5364／94.4177，本轮16／32／64／128的点估计依次提高，完整比较见本次数量／时间／D4结果更新。

完整两次EMA／冻结记录及Proposal子表见[A28消融主表](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/A28_FAMILY_HISTORY_AND_CURRENT_20261106.md)。[最新137份正式CSV、配置与配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261110_morning/evidence.json)。

GF-a28_frozen_future_repeat证据：[CSV][r-GF-a28_frozen_future_repeat] · [实际训练配置][c-GF-a28_frozen_future_repeat] · [种子协议][s-GF-a28_frozen_future_repeat] · [最终权重][k-GF-a28_frozen_future_repeat]。

GF-a28_proposals16证据：[CSV][r-GF-a28_proposals16] · [实际训练配置][c-GF-a28_proposals16] · [种子协议][s-GF-a28_proposals16] · [最终权重][k-GF-a28_proposals16]。

[r-GF-a28_frozen_future_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_frozen_future/gapfill_a28_frozen_future_repeat_seed2_20261109_002556/2026.11.10.03.47.46.csv
[c-GF-a28_frozen_future_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_frozen_future/gapfill_a28_frozen_future_repeat_seed2_20261109_002556/code/hydra/config.yaml
[s-GF-a28_frozen_future_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_frozen_future/gapfill_a28_frozen_future_repeat_seed2_20261109_002556/seed_protocol.json
[k-GF-a28_frozen_future_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_frozen_future/gapfill_a28_frozen_future_repeat_seed2_20261109_002556/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_proposals16]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_proposals16/gapfill_a28_proposals16_seed2_20261109_011831/2026.11.10.04.12.52.csv
[c-GF-a28_proposals16]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_proposals16/gapfill_a28_proposals16_seed2_20261109_011831/code/hydra/config.yaml
[s-GF-a28_proposals16]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_proposals16/gapfill_a28_proposals16_seed2_20261109_011831/seed_protocol.json
[k-GF-a28_proposals16]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_proposals16/gapfill_a28_proposals16_seed2_20261109_011831/lightning_logs/version_0/checkpoints/last.ckpt

## 17. A28后续数量／时间／D4：五份新完成结果（2026-11-11 10:33）

这些是全量navtrain A28后续消融，另计主表，不改变本页原七组双端视觉实验的编号或已归档成绩。

| 新完成A28消融：全量navtrain | 正式navtest PDMS | Δ对A28 94.0420 | 136-log配对95%区间 | 最后一轮独立val |
| --- | ---: | ---: | --- | ---: |
| Proposal 32 | [**93.5364**][r-GF-a28_proposals32] | -0.5056 | [-0.9175, -0.1337] | 92.2580 |
| Proposal 128 | [**94.4177**][r-GF-a28_proposals128] | +0.3757 | [+0.0369, +0.6913] | 93.6459 |
| 未来4秒1Hz：4帧、16R | [**93.9100**][r-GF-a28_future_4s1hz] | -0.1320 | [-0.4596, +0.1709] | 92.8384 |
| 未来2秒2Hz：4帧、16R | [**93.7108**][r-GF-a28_future_2s2hz] | -0.3312 | [-0.6825, -0.0010] | 93.0114 |
| H＋0.5D4：各轨迹配自身未来 | [**93.8798**][r-GF-a28_diverse4] | -0.1622 | [-0.4764, +0.1320] | 92.9293 |

Proposal16／32／64／128当前依次92.7522／93.5364／94.0420／94.4177；128−64为+0.3757，固定权重配对区间[+0.0369,+0.6913]不跨0。未来4秒1Hz／2秒2Hz和D4均未超过A28，动作轨迹仍4秒2Hz、8个pose。截至2026-11-11 16:44，D2已完成93.1503，双向隔离已接棒；全参数ViT两组与每帧1个平均Register仍训练，每帧2个继续排队。完整分项、比较边界与八个消融子表见[A28主表](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/A28_FAMILY_HISTORY_AND_CURRENT_20261106.md)，训测进展见[现有部署文档](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/DRIVOR_ACTION_DIT_METHOD17_GAPFILL.md)。

95%区间按136个真实navtest log配对重采样10,000次、seed2，按场景数加权。它只描述指定checkpoint和固定推理seed下的测试log抽样不确定性，不包含独立训练seed或GPU数值执行方差；val不替代navtest。

[最新142份正式CSV、训测配置及配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261111/evidence.json)。

GF-a28_proposals32证据：[CSV][r-GF-a28_proposals32] · [实际训练配置][c-GF-a28_proposals32] · [种子协议][s-GF-a28_proposals32] · [最终权重][k-GF-a28_proposals32]。

GF-a28_proposals128证据：[CSV][r-GF-a28_proposals128] · [实际训练配置][c-GF-a28_proposals128] · [种子协议][s-GF-a28_proposals128] · [最终权重][k-GF-a28_proposals128]。

GF-a28_future_4s1hz证据：[CSV][r-GF-a28_future_4s1hz] · [实际训练配置][c-GF-a28_future_4s1hz] · [种子协议][s-GF-a28_future_4s1hz] · [最终权重][k-GF-a28_future_4s1hz]。

GF-a28_future_2s2hz证据：[CSV][r-GF-a28_future_2s2hz] · [实际训练配置][c-GF-a28_future_2s2hz] · [种子协议][s-GF-a28_future_2s2hz] · [最终权重][k-GF-a28_future_2s2hz]。

GF-a28_diverse4证据：[CSV][r-GF-a28_diverse4] · [实际训练配置][c-GF-a28_diverse4] · [种子协议][s-GF-a28_diverse4] · [最终权重][k-GF-a28_diverse4]。

[r-GF-a28_proposals32]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_proposals32/gapfill_a28_proposals32_seed2_20261109_011831/2026.11.10.11.28.08.csv
[c-GF-a28_proposals32]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_proposals32/gapfill_a28_proposals32_seed2_20261109_011831/code/hydra/config.yaml
[s-GF-a28_proposals32]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_proposals32/gapfill_a28_proposals32_seed2_20261109_011831/seed_protocol.json
[k-GF-a28_proposals32]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_proposals32/gapfill_a28_proposals32_seed2_20261109_011831/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_proposals128]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_proposals128/gapfill_a28_proposals128_seed2_20261109_011831/2026.11.10.17.34.55.csv
[c-GF-a28_proposals128]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_proposals128/gapfill_a28_proposals128_seed2_20261109_011831/code/hydra/config.yaml
[s-GF-a28_proposals128]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_proposals128/gapfill_a28_proposals128_seed2_20261109_011831/seed_protocol.json
[k-GF-a28_proposals128]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_proposals128/gapfill_a28_proposals128_seed2_20261109_011831/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_future_4s1hz]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_future_4s1hz/gapfill_a28_future_4s1hz_seed2_20261109_011831/2026.11.11.00.57.36.csv
[c-GF-a28_future_4s1hz]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_future_4s1hz/gapfill_a28_future_4s1hz_seed2_20261109_011831/code/hydra/config.yaml
[s-GF-a28_future_4s1hz]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_future_4s1hz/gapfill_a28_future_4s1hz_seed2_20261109_011831/seed_protocol.json
[k-GF-a28_future_4s1hz]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_future_4s1hz/gapfill_a28_future_4s1hz_seed2_20261109_011831/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_future_2s2hz]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_future_2s2hz/gapfill_a28_future_2s2hz_seed2_20261109_011831/2026.11.11.08.11.42.csv
[c-GF-a28_future_2s2hz]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_future_2s2hz/gapfill_a28_future_2s2hz_seed2_20261109_011831/code/hydra/config.yaml
[s-GF-a28_future_2s2hz]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_future_2s2hz/gapfill_a28_future_2s2hz_seed2_20261109_011831/seed_protocol.json
[k-GF-a28_future_2s2hz]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_future_2s2hz/gapfill_a28_future_2s2hz_seed2_20261109_011831/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_diverse4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_diverse4/gapfill_a28_diverse4_seed2_20261109_011831/2026.11.11.02.55.14.csv
[c-GF-a28_diverse4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_diverse4/gapfill_a28_diverse4_seed2_20261109_011831/code/hydra/config.yaml
[s-GF-a28_diverse4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_diverse4/gapfill_a28_diverse4_seed2_20261109_011831/seed_protocol.json
[k-GF-a28_diverse4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_diverse4/gapfill_a28_diverse4_seed2_20261109_011831/lightning_logs/version_0/checkpoints/last.ckpt

## 18. A28后续D2正式结果与2／4／8监督集合（2026-11-11 16:44）

原七组双端视觉编号保持，D2属于后续A28消融。

| Diverse监督上限：各轨迹仍配自身未来 | 正式navtest PDMS | Δ对D8 A28 94.0420 | 最后一轮独立val |
| --- | ---: | ---: | ---: |
| H＋0.5D2 | [**93.1503**][r-GF-a28_diverse2] | -0.8917 | 92.0588 |
| H＋0.5D4 | [**93.8798**][r-GF-a28_diverse4] | -0.1622 | 92.9293 |
| H＋0.5D8：A28 | [**94.0420**][r-GF-a28_repeat] | +0.0000 | 93.0495 |

**D2正式navtest为93.1503，相对D8 A28为-0.8917，相对D4为-0.7295。** 配对95%区间分别为[-1.2876, -0.4754]、[-1.0967, -0.3408]，均不跨0。本轮D2→D4→D8的点估计为93.1503→93.8798→94.0420；D2落后较明确，D4−D8为−0.1622、区间[−0.4764,+0.1320]仍跨0，不能宣布D8稳定优于D4。

95%区间以136个真实navtest log为单位配对重采样10,000次、seed2，按场景数加权；仅覆盖指定checkpoint和固定推理seed下的测试log不确定性，不包含独立训练seed或GPU训练数值方差。

[最新143份正式CSV、训测配置及配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261111_afternoon/evidence.json)。

GF-a28_diverse2证据：[CSV][r-GF-a28_diverse2] · [实际训练配置][c-GF-a28_diverse2] · [种子协议][s-GF-a28_diverse2] · [最终权重][k-GF-a28_diverse2]。

[r-GF-a28_diverse2]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_diverse2/gapfill_a28_diverse2_seed2_20261109_011831/2026.11.11.15.51.44.csv
[c-GF-a28_diverse2]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_diverse2/gapfill_a28_diverse2_seed2_20261109_011831/code/hydra/config.yaml
[s-GF-a28_diverse2]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_diverse2/gapfill_a28_diverse2_seed2_20261109_011831/seed_protocol.json
[k-GF-a28_diverse2]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_diverse2/gapfill_a28_diverse2_seed2_20261109_011831/lightning_logs/version_0/checkpoints/last.ckpt

## 19. A28后续全参数ViT与平均Register：三份新结果（2026-11-12 11:21）

这三项为A28后续消融，原七组双端视觉的编号和既有成绩保留。

| 新完成全量navtrain A28消融 | 正式navtest PDMS | Δ对A28 94.0420 | 136-log配对95%区间 | 最后一轮独立val |
| --- | ---: | ---: | --- | ---: |
| 当前DINOv3全参数训练＋未来EMA | [**91.2471**][r-GF-a28_full_vit_ema] | -2.7949 | [-3.4679, -2.1081] | 90.8444 |
| 当前DINOv3全参数训练＋未来永久冻结 | [**89.4255**][r-GF-a28_full_vit_frozen_future] | -4.6165 | [-5.4185, -3.8139] | 88.0610 |
| 每帧4个原生Register平均成1个，LoRA＋EMA | [**94.0220**][r-GF-a28_register_avg1] | -0.0201 | [-0.3482, +0.2864] | 93.0833 |

| 当前DINOv3训练方式 | 未来EMA：原生4R/帧 | 未来独立永久冻结：原生4R/帧 |
| --- | ---: | ---: |
| Q/V LoRA：原A28配方 | [**94.0420**][r-GF-a28_repeat] | 第一次[**94.1366**][r-GF-a28_frozen_future]；同seed重跑[**93.9632**][r-GF-a28_frozen_future_repeat] |
| 全参数训练，无LoRA | [**91.2471**][r-GF-a28_full_vit_ema] | [**89.4255**][r-GF-a28_full_vit_frozen_future] |

当前全参数训练＋EMA／冻结未来明显低于LoRA A28；全参数内EMA增量+1.8215，不能套用LoRA教师比较的结论。每帧1个平均Register 94.0220与A28接近，但未证明等价或实测加速。完整分项、初始化／超参边界见[A28主表5.12](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/A28_FAMILY_HISTORY_AND_CURRENT_20261106.md)，配置与后续状态见[现有部署文档](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/DRIVOR_ACTION_DIT_METHOD17_GAPFILL.md)。

95%区间按136个真实navtest log配对重采样10,000次、seed2，按场景数加权，只描述指定checkpoint、固定推理seed下的测试log不确定性，不包含独立训练seed或GPU训练数值方差。

[最新146份正式CSV、训测配置及配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261112/evidence.json)。

GF-a28_full_vit_ema证据：[CSV][r-GF-a28_full_vit_ema] · [实际训练配置][c-GF-a28_full_vit_ema] · [种子协议][s-GF-a28_full_vit_ema] · [最终权重][k-GF-a28_full_vit_ema]。

GF-a28_full_vit_frozen_future证据：[CSV][r-GF-a28_full_vit_frozen_future] · [实际训练配置][c-GF-a28_full_vit_frozen_future] · [种子协议][s-GF-a28_full_vit_frozen_future] · [最终权重][k-GF-a28_full_vit_frozen_future]。

GF-a28_register_avg1证据：[CSV][r-GF-a28_register_avg1] · [实际训练配置][c-GF-a28_register_avg1] · [种子协议][s-GF-a28_register_avg1] · [最终权重][k-GF-a28_register_avg1]。

[r-GF-a28_full_vit_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_full_vit_ema/gapfill_a28_full_vit_ema_seed2_20261110_115035/2026.11.12.01.30.28.csv
[c-GF-a28_full_vit_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_full_vit_ema/gapfill_a28_full_vit_ema_seed2_20261110_115035/code/hydra/config.yaml
[s-GF-a28_full_vit_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_full_vit_ema/gapfill_a28_full_vit_ema_seed2_20261110_115035/seed_protocol.json
[k-GF-a28_full_vit_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_full_vit_ema/gapfill_a28_full_vit_ema_seed2_20261110_115035/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_full_vit_frozen_future]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_full_vit_frozen_future/gapfill_a28_full_vit_frozen_future_seed2_20261110_115035/2026.11.12.03.29.55.csv
[c-GF-a28_full_vit_frozen_future]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_full_vit_frozen_future/gapfill_a28_full_vit_frozen_future_seed2_20261110_115035/code/hydra/config.yaml
[s-GF-a28_full_vit_frozen_future]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_full_vit_frozen_future/gapfill_a28_full_vit_frozen_future_seed2_20261110_115035/seed_protocol.json
[k-GF-a28_full_vit_frozen_future]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_full_vit_frozen_future/gapfill_a28_full_vit_frozen_future_seed2_20261110_115035/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_register_avg1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_register_avg1/gapfill_a28_register_avg1_seed2_20261111_032356/2026.11.12.05.03.31.csv
[c-GF-a28_register_avg1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_register_avg1/gapfill_a28_register_avg1_seed2_20261111_032356/code/hydra/config.yaml
[s-GF-a28_register_avg1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_register_avg1/gapfill_a28_register_avg1_seed2_20261111_032356/seed_protocol.json
[k-GF-a28_register_avg1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_register_avg1/gapfill_a28_register_avg1_seed2_20261111_032356/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_frozen_future]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_frozen_future/gapfill_a28_frozen_future_seed2_20261105_083126/2026.11.06.08.55.37.csv

### 全参数ViT低于LoRA的进一步核对（2026-11-12 11:53）

实际checkpoint确认当前ViT已训练、EMA正常更新／冻结教师不变；全参数组沿用单一AdamW参数组、ViT／DiT／Scorer峰值LR均2e-4且无梯度裁剪。全参数EMA末轮val候选平均／最佳分81.0752／99.3046高于LoRA的78.7643／99.2469，但选中分90.8444低于93.0495，选择损失8.4406高于6.1935，支持评分泛化问题；第14轮val最好92.4628，末轮退化1.6184。冻结未来组第7轮还出现总loss 15.0070、val降至67.1244的失稳。

4个navtrain场景、24张相同D8 Cosmos渲染缓存图片的小样本教师探针中，全参数EMA跨图片特征差异仅约LoRA的40.0%、跨轨迹差异约57.8%，未来loss变小也包含目标本身变得更相似。当前不能宣称全参数训练普遍更差、完全特征塌缩或某一因素已证明为唯一原因。详见[A28主表代码与曲线诊断](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/A28_FAMILY_HISTORY_AND_CURRENT_20261106.md)、[实际核验证据](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_full_vit_audit_20261112/diagnosis.json)及[训练诊断图](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_full_vit_audit_20261112/full_vit_diagnosis.png)。


## 双端V-JEPA2.1与DINOv2原生Register的独立重跑（2026-11-12）

当前正式完成：V-JEPA2.1首次[**94.0718**][r-GF-a28_vjepa21_both_ema_patch4]→重跑[**94.0657**][r-GF-a28_vjepa21_both_ema_patch4_repeat]；DINOv2首次[**94.0391**][r-GF-a28_dinov2_ema]→重跑[**93.7801**][r-GF-a28_dinov2_ema_repeat]。两次训练分别保留，详细比较见文末。

| 实验 | 首轮正式PDMS，仅供对照 | 新DLC | 提交核验状态 |
| --- | ---: | --- | --- |
| 双端V-JEPA2.1 LoRA＋EMA，未来patch池化4个/帧 | 94.0718 | `dlc4ioah7ot9km2q` | 已完成正式训测；重跑成绩见最新结果表（2026-11-14 21:41） |
| 双端DINOv2 LoRA＋EMA，未来原生4个Register/帧 | 94.0391 | `dlc5cn2mjw2jpj0g` | 已完成正式训测；重跑成绩见最新结果表（2026-11-14 21:41） |

两组各8节点×8GPU，使用全量navtrain和25轮训练。新配置分别为[gapfill_a28_vjepa21_both_ema_patch4_repeat.yaml](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_vjepa21_both_ema_patch4_repeat.yaml)和[gapfill_a28_dinov2_ema_repeat.yaml](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_dinov2_ema_repeat.yaml)，仅新增重跑名称，整套模型配置已与首轮实际保存配置逐项比较一致。继续使用预训练原Action-DiT、原RoPE、Proposal64、H＋0.5D8、当前Q/V LoRA32和未来EMA；未来的池化／原生Register同时用于加噪和监督，预测未来token继续进入Scorer。

训练和训后FP32正式navtest均固定seed2，从预训练初始化重训，不恢复首轮checkpoint。每组使用独立run ID、输出目录和源码快照；8节点等待训练及12,146场景正式测试成功后直接退出，平台保留时间0，失败时也退出。共享目录中的日志、checkpoint和测试CSV保留。这里是同seed配方重复，不是更换训练seed的统计实验。

[统一启动脚本](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_dual_ema_repeat_train_eval.sh) · [V-JEPA2.1实际DLC命令](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_dual_ema_repeat_20261112_160049/vjepa21/job.command.sh) · [DINOv2实际DLC命令](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_dual_ema_repeat_20261112_160049/dinov2/job.command.sh) · [任务登记与平台核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_dual_ema_repeat_20261112_160049/registered_jobs.json) · [训测配置核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_dual_ema_repeat_20261112_160049/wrapper_validation.json) · [完成／失败即退出的生命周期检查](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_dual_ema_repeat_20261112_160049/lifecycle_validation.json)。

登记时间：2026-11-12T16:08:39.210820+08:00。配置查询与生命周期测试没有产生NAVSIM成绩；现已完成正式测试，V-JEPA2.1重跑94.0657、DINOv2重跑93.7801，与首轮的比较见最新结果表。

新独立DLC启动核验：截至2026-11-12T16:09:42.345639+08:00，`dlc4ioah7ot9km2q`和`dlc5cn2mjw2jpj0g`均为Running，16/16节点已运行各自训测入口，torchrun配置均为world_size=64；启动日志未见报错。此状态不代表已经产生正式测试结果。[启动核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_dual_ema_repeat_20261112_160049/startup_verification.json)。

## 最新12项正式结果及对应A28消融（2026-11-14 21:41）

本次新增12份最终last.ckpt的正式navtest：11份全量navtrain（85,109场景、25轮／33,250次更新、18,179独立val），1份trainval（103,288场景、25轮／40,350次更新，val只监控训练子集）。12组各8节点退出码均为0，正式测试均为相同12,146个有效、唯一场景，average与逐场景均值一致；逐场景seed2、FP32、checkpoint和实际训练／测试模型配置已核对一致。测试配置关闭DiT预训练二次加载，使用各自训练后的完整checkpoint。

| 新完成：全量navtrain A28消融 | 正式navtest PDMS | Δ对A28 94.0420 | 配对95%区间 | 末轮独立val PDMS |
| --- | ---: | ---: | --- | ---: |
| Proposal256 | [**94.4870**][r-GF-a28_proposals256] | +0.4450 | [+0.0878, +0.7780] | 93.9527 |
| Proposal128，同seed独立重跑 | [**94.2674**][r-GF-a28_proposals128_repeat] | +0.2254 | [-0.1696, +0.6032] | 93.4624 |
| 当前改读4个原生Register，未来原生4R | [**92.9164**][r-GF-a28_current_registers] | -1.1256 | [-1.4980, -0.7585] | 91.7562 |
| 当前patch池化1个，未来EMA原生4R | [**92.5637**][r-GF-a28_current_patch1] | -1.4783 | [-1.9326, -1.0452] | 91.6987 |
| 当前patch池化4个，未来EMA原生4R | [**92.8907**][r-GF-a28_current_patch4] | -1.1513 | [-1.6532, -0.6744] | 91.9064 |
| 当前patch池化16个，未来EMA原生4R | [**93.2535**][r-GF-a28_current_patch16] | -0.7885 | [-1.2572, -0.3553] | 92.5822 |
| 未来原生Register逐帧平均成2个 | [**93.8798**][r-GF-a28_register_avg2] | -0.1622 | [-0.4835, +0.1557] | 92.9806 |
| Action／Register双向隔离mask | [**93.9642**][r-GF-a28_block_diagonal] | -0.0778 | [-0.3681, +0.1926] | 93.0670 |
| 双端DINOv3 ViT-S/16，当前LoRA＋未来EMA | [**93.5439**][r-GF-a28_dinov3_vits_ema] | -0.4981 | [-0.8531, -0.1476] | 92.4431 |
| 双端DINOv2 LoRA＋EMA原生4R，同seed重跑 | [**93.7801**][r-GF-a28_dinov2_ema_repeat] | -0.2619 | [-0.6857, +0.1231] | 92.5297 |
| 双端V-JEPA2.1 LoRA＋EMA patch4，同seed重跑 | [**94.0657**][r-GF-a28_vjepa21_both_ema_patch4_repeat] | +0.0237 | [-0.4399, +0.4508] | 93.1099 |

| trainval单列 | 正式navtest PDMS | Δ对同范围Proposal64 | 末轮val：训练子集监测 |
| --- | ---: | ---: | ---: |
| A28，Proposal64 | [**94.7841**][r-GF-a28_trainval] | +0.0000 | 96.8356 |
| A28，Proposal128 | [**94.7908**][r-GF-a28_proposals128_trainval] | +0.0067 | 97.3683 |

**Proposal256是当前全量navtrain的最高点估计94.4870。** 对64个A28为+0.4450，区间[+0.0878, +0.7780]；128首次94.4177、重跑94.2674，对64分别+0.3757／+0.2254，重跑区间[-0.1696, +0.6032]。128重跑相对首次为-0.1503，区间[-0.4817, +0.1715]；256相对128首次／重跑为+0.0692／+0.2195，区间分别[-0.2611, +0.3817]／[-0.0530, +0.4922]。128两次均高于64的点估计，但重跑对64的区间跨0，256对128的两项区间也跨0，目前不能建立稳定胜负；训练、val与测试的Proposal数分别一致，当前缺少对应延迟／显存实测，不能宣称收益没有成本。

**trainval增加候选数没有出现同等幅度的收益。** 128个为94.7908，对同范围64个94.7841仅+0.0067，区间[-0.2973, +0.2982]；对128个navtrain重跑94.2674为+0.5234，区间[+0.1829, +0.8670]。navtrain→trainval还同时增加数据和更新次数；两个trainval末轮val均属于训练子集，不能拿它们与navtrain独立val直接排名。

**当前视觉读出预算的1／4／16／64个patch对照已补齐。** 正式PDMS依次为92.5637／92.8907／93.2535／93.7573；当前完整3024个patch的A28为94.0420，当前原生4个Register为92.9164。64−16为+0.5038，配对95%区间[+0.1702, +0.8641]；64−4为+0.8666，区间[+0.4447, +1.3147]。在这些已训练权重上，保留更多当前patch改善了成绩；64−完整patch为-0.2847，区间[-0.5948, +0.0212]跨0，不能宣布64个等价于完整patch或有稳定下降。同为4个当前token，patch4−原生Register4仍为−0.0257、区间[-0.4737, +0.3882]，不能把3024→4的下降归因于Register类型本身。这组只压缩当前scene K/V，未来均保持EMA原生4R/帧×8帧，动作始终4秒2Hz共8pose。ViT内部仍编码完整patch，池化发生在neck／DiT与Scorer读取前；没有延迟／显存实测，暂不能量化速度收益。

**每帧未来Register数量的点估计不单调。** 4个94.0420、平均成2个93.8798、平均成1个94.0220；2−4为-0.1622、区间[-0.4835, +0.1557]，2−1为-0.1422、区间[-0.3917, +0.1364]。加噪、未来预测、监督与Scorer分别一致使用32／16／8个未来token，动作仍8pose。少量差值不证明等价，也不证明两个token比一个差的机制；DiT未来序列和Scorer投影同步改变，仍需训练重复及成本测试。

**双向隔离mask为93.9642，与默认94.0420接近。** 隔离−默认为-0.0778、区间[-0.3681, +0.1926]；双向可见为94.0517，隔离−双向为-0.0875、区间[-0.3865, +0.2036]。默认是Action不读Register、Register读Action；隔离把两个交叉块都关掉，双向则都打开。这三组仍预测未来并把预测Register送入Scorer，因此隔离组不能当成A27（Scorer不读未来）或无未来baseline，也不能单凭总分相近证明未来已学到相同程度的轨迹条件信息。

**V-JEPA2.1重跑接近首轮，DINOv2重跑有明显点估计下降。** V-JEPA2.1首次94.0718→重跑94.0657，变化-0.0061、区间[-0.3115, +0.2947]；DINOv2原生Register首次94.0391→重跑93.7801，变化-0.2590、区间[-0.6216, +0.0739]。两项重复差的测试log区间均跨0；DINOv2的点估计下降须保留，但尚未建立稳定退化。实际模型配置与各自首轮一致，首次和重跑分别保留，不取最大值代替重复结果。两组仍是同训练seed2重新训练；固定测试seed不能保证CUDA训练逐位重复，也不能在本次仅更新结果的核验中指定某个后端为分差根因。双端DINOv2 EMA的patch4 93.6368对两次原生Register分别低0.4023／0.1433，后一次的配对区间[-0.4563, +0.1798]跨0；原来的点估计方向仍保留，但幅度明显依赖选哪次训练作参照。

**双端V-JEPA2.1已有三次完整训练结果，尚未显示稳定超过A28。** 首次94.0718→第一次重跑94.0657→第二次重跑93.9822，全幅0.0896点。第三次−首次为-0.0896、区间[-0.3801, +0.2030]；第三次−A28为-0.0598、区间[-0.4988, +0.3482]，均跨0。首两次略高于A28、第三次略低，不能将微小点估计写成V-JEPA2.1必然更好。三次实际模型配置相同，均是训练seed2的重复，不是三个独立训练seed；固定测试seed也不等于严格确定性训练。

**双端DINOv3规模对照已补齐：S／B／L／H+分别为93.5439／93.4319／94.0420／93.4925。** H+−L为-0.5495，136-log配对95%区间[-0.9404, -0.1715]不跨0；S−L为−0.4981、区间[-0.8531, -0.1476]，B−L为−0.6101、区间[-1.0918, -0.1461]。H+−S为-0.0514、区间[-0.4585, +0.3434]；H+−B为+0.0606、区间[-0.3860, +0.4965]；B−S为−0.1120、区间[-0.4769, +0.2393]，这三项区间均跨0。在当前A28固定配方和25轮预算下，L的这次成绩高于S／B／H+，S／B／H+之间尚未建立稳定排名，结果不随规模单调提高。这些实验同时更换当前骨干和EMA未来教师，目标宽度384／768／1024／1280、未来预测头及Scorer投影也随之适配；H+另使用官方SwiGLU。当前完整3024个patch、Q/V LoRA32、Proposal64、LR计划及训练轮数保持一致，但不是相同计算预算。因此不能只归因于当前编码器、参数量或EMA，也不能推广为更大的视觉模型普遍更差；配对区间不包含独立训练seed方差。

统计区间按相同12,146个场景、136个navtest log做10,000次配对bootstrap（seed2）；只反映指定训练权重的测试集差异，不包含独立训练seed方差。重跑仍为训练seed2，不能当作不同训练seed的重复。
[158份正式CSV、实际训测配置及136-log配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261114/evidence.json)。

GF-a28_proposals256证据：[正式CSV][r-GF-a28_proposals256] · [实际训练配置][c-GF-a28_proposals256] · [种子协议][s-GF-a28_proposals256] · [最终权重][k-GF-a28_proposals256]。

GF-a28_proposals128_repeat证据：[正式CSV][r-GF-a28_proposals128_repeat] · [实际训练配置][c-GF-a28_proposals128_repeat] · [种子协议][s-GF-a28_proposals128_repeat] · [最终权重][k-GF-a28_proposals128_repeat]。

GF-a28_current_registers证据：[正式CSV][r-GF-a28_current_registers] · [实际训练配置][c-GF-a28_current_registers] · [种子协议][s-GF-a28_current_registers] · [最终权重][k-GF-a28_current_registers]。

GF-a28_current_patch1证据：[正式CSV][r-GF-a28_current_patch1] · [实际训练配置][c-GF-a28_current_patch1] · [种子协议][s-GF-a28_current_patch1] · [最终权重][k-GF-a28_current_patch1]。

GF-a28_current_patch4证据：[正式CSV][r-GF-a28_current_patch4] · [实际训练配置][c-GF-a28_current_patch4] · [种子协议][s-GF-a28_current_patch4] · [最终权重][k-GF-a28_current_patch4]。

GF-a28_current_patch16证据：[正式CSV][r-GF-a28_current_patch16] · [实际训练配置][c-GF-a28_current_patch16] · [种子协议][s-GF-a28_current_patch16] · [最终权重][k-GF-a28_current_patch16]。

GF-a28_register_avg2证据：[正式CSV][r-GF-a28_register_avg2] · [实际训练配置][c-GF-a28_register_avg2] · [种子协议][s-GF-a28_register_avg2] · [最终权重][k-GF-a28_register_avg2]。

GF-a28_block_diagonal证据：[正式CSV][r-GF-a28_block_diagonal] · [实际训练配置][c-GF-a28_block_diagonal] · [种子协议][s-GF-a28_block_diagonal] · [最终权重][k-GF-a28_block_diagonal]。

GF-a28_dinov3_vits_ema证据：[正式CSV][r-GF-a28_dinov3_vits_ema] · [实际训练配置][c-GF-a28_dinov3_vits_ema] · [种子协议][s-GF-a28_dinov3_vits_ema] · [最终权重][k-GF-a28_dinov3_vits_ema]。

GF-a28_dinov2_ema_repeat证据：[正式CSV][r-GF-a28_dinov2_ema_repeat] · [实际训练配置][c-GF-a28_dinov2_ema_repeat] · [种子协议][s-GF-a28_dinov2_ema_repeat] · [最终权重][k-GF-a28_dinov2_ema_repeat]。

GF-a28_vjepa21_both_ema_patch4_repeat证据：[正式CSV][r-GF-a28_vjepa21_both_ema_patch4_repeat] · [实际训练配置][c-GF-a28_vjepa21_both_ema_patch4_repeat] · [种子协议][s-GF-a28_vjepa21_both_ema_patch4_repeat] · [最终权重][k-GF-a28_vjepa21_both_ema_patch4_repeat]。

GF-a28_proposals128_trainval证据：[正式CSV][r-GF-a28_proposals128_trainval] · [实际训练配置][c-GF-a28_proposals128_trainval] · [种子协议][s-GF-a28_proposals128_trainval] · [最终权重][k-GF-a28_proposals128_trainval]。

[c-GF-a28_block_diagonal]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_block_diagonal/gapfill_a28_block_diagonal_seed2_20261110_200958/code/hydra/config.yaml
[c-GF-a28_current_patch1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_current_patch1/gapfill_a28_current_patch1_seed2_20261112_203549/code/hydra/config.yaml
[c-GF-a28_current_patch16]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_current_patch16/gapfill_a28_current_patch16_seed2_20261112_203549/code/hydra/config.yaml
[c-GF-a28_current_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_current_patch4/gapfill_a28_current_patch4_seed2_20261112_204423/code/hydra/config.yaml
[c-GF-a28_current_registers]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_current_registers/gapfill_a28_current_registers_seed2_20261112_153105/code/hydra/config.yaml
[c-GF-a28_dinov2_ema_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov2_ema_repeat/gapfill_a28_dinov2_ema_repeat_seed2_20261112_160049/code/hydra/config.yaml
[c-GF-a28_dinov3_vits_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov3_vits_ema/gapfill_a28_dinov3_vits_ema_seed2_20261113_125109/code/hydra/config.yaml
[c-GF-a28_proposals128_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_proposals128_repeat/gapfill_a28_proposals128_repeat_seed2_20261112_134105/code/hydra/config.yaml
[c-GF-a28_proposals128_trainval]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_proposals128_trainval/gapfill_a28_proposals128_trainval_seed2_20261112_134105/code/hydra/config.yaml
[c-GF-a28_proposals256]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_proposals256/gapfill_a28_proposals256_seed2_20261112_134105/code/hydra/config.yaml
[c-GF-a28_register_avg2]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_register_avg2/gapfill_a28_register_avg2_seed2_20261111_032356/code/hydra/config.yaml
[c-GF-a28_vjepa21_both_ema_patch4_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vjepa21_both_ema_patch4_repeat/gapfill_a28_vjepa21_both_ema_patch4_repeat_seed2_20261112_160049/code/hydra/config.yaml
[k-GF-a28_block_diagonal]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_block_diagonal/gapfill_a28_block_diagonal_seed2_20261110_200958/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_current_patch1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_current_patch1/gapfill_a28_current_patch1_seed2_20261112_203549/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_current_patch16]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_current_patch16/gapfill_a28_current_patch16_seed2_20261112_203549/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_current_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_current_patch4/gapfill_a28_current_patch4_seed2_20261112_204423/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_current_registers]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_current_registers/gapfill_a28_current_registers_seed2_20261112_153105/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_dinov2_ema_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov2_ema_repeat/gapfill_a28_dinov2_ema_repeat_seed2_20261112_160049/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_dinov3_vits_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov3_vits_ema/gapfill_a28_dinov3_vits_ema_seed2_20261113_125109/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_proposals128_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_proposals128_repeat/gapfill_a28_proposals128_repeat_seed2_20261112_134105/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_proposals128_trainval]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_proposals128_trainval/gapfill_a28_proposals128_trainval_seed2_20261112_134105/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_proposals256]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_proposals256/gapfill_a28_proposals256_seed2_20261112_134105/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_register_avg2]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_register_avg2/gapfill_a28_register_avg2_seed2_20261111_032356/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_vjepa21_both_ema_patch4_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vjepa21_both_ema_patch4_repeat/gapfill_a28_vjepa21_both_ema_patch4_repeat_seed2_20261112_160049/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_block_diagonal]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_block_diagonal/gapfill_a28_block_diagonal_seed2_20261110_200958/2026.11.12.16.09.14.csv
[r-GF-a28_current_patch1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_current_patch1/gapfill_a28_current_patch1_seed2_20261112_203549/2026.11.13.20.27.59.csv
[r-GF-a28_current_patch16]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_current_patch16/gapfill_a28_current_patch16_seed2_20261112_203549/2026.11.14.18.54.16.csv
[r-GF-a28_current_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_current_patch4/gapfill_a28_current_patch4_seed2_20261112_204423/2026.11.14.10.12.11.csv
[r-GF-a28_current_registers]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_current_registers/gapfill_a28_current_registers_seed2_20261112_153105/2026.11.13.13.07.34.csv
[r-GF-a28_dinov2_ema_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov2_ema_repeat/gapfill_a28_dinov2_ema_repeat_seed2_20261112_160049/2026.11.13.17.19.03.csv
[r-GF-a28_dinov3_vits_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov3_vits_ema/gapfill_a28_dinov3_vits_ema_seed2_20261113_125109/2026.11.14.14.07.37.csv
[r-GF-a28_proposals128_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_proposals128_repeat/gapfill_a28_proposals128_repeat_seed2_20261112_134105/2026.11.13.21.59.26.csv
[r-GF-a28_proposals128_trainval]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_proposals128_trainval/gapfill_a28_proposals128_trainval_seed2_20261112_134105/2026.11.14.03.08.59.csv
[r-GF-a28_proposals256]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_proposals256/gapfill_a28_proposals256_seed2_20261112_134105/2026.11.14.13.42.44.csv
[r-GF-a28_register_avg2]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_register_avg2/gapfill_a28_register_avg2_seed2_20261111_032356/2026.11.12.23.28.25.csv
[r-GF-a28_trainval]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_trainval/gapfill_a28_trainval_seed2_20261105_083126/2026.11.06.14.44.06.csv
[r-GF-a28_vjepa21_both_ema_patch4_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa21_both_ema_patch4_repeat/gapfill_a28_vjepa21_both_ema_patch4_repeat_seed2_20261112_160049/2026.11.13.18.04.05.csv
[s-GF-a28_block_diagonal]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_block_diagonal/gapfill_a28_block_diagonal_seed2_20261110_200958/seed_protocol.json
[s-GF-a28_current_patch1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_current_patch1/gapfill_a28_current_patch1_seed2_20261112_203549/seed_protocol.json
[s-GF-a28_current_patch16]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_current_patch16/gapfill_a28_current_patch16_seed2_20261112_203549/seed_protocol.json
[s-GF-a28_current_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_current_patch4/gapfill_a28_current_patch4_seed2_20261112_204423/seed_protocol.json
[s-GF-a28_current_registers]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_current_registers/gapfill_a28_current_registers_seed2_20261112_153105/seed_protocol.json
[s-GF-a28_dinov2_ema_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov2_ema_repeat/gapfill_a28_dinov2_ema_repeat_seed2_20261112_160049/seed_protocol.json
[s-GF-a28_dinov3_vits_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov3_vits_ema/gapfill_a28_dinov3_vits_ema_seed2_20261113_125109/seed_protocol.json
[s-GF-a28_proposals128_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_proposals128_repeat/gapfill_a28_proposals128_repeat_seed2_20261112_134105/seed_protocol.json
[s-GF-a28_proposals128_trainval]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_proposals128_trainval/gapfill_a28_proposals128_trainval_seed2_20261112_134105/seed_protocol.json
[s-GF-a28_proposals256]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_proposals256/gapfill_a28_proposals256_seed2_20261112_134105/seed_protocol.json
[s-GF-a28_register_avg2]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_register_avg2/gapfill_a28_register_avg2_seed2_20261111_032356/seed_protocol.json
[s-GF-a28_vjepa21_both_ema_patch4_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa21_both_ema_patch4_repeat/gapfill_a28_vjepa21_both_ema_patch4_repeat_seed2_20261112_160049/seed_protocol.json

## 双端V-JEPA2.1 ViT-L：第三次训练／第二次重跑（2026-11-15 00:59）

本组第三次训练已完成25轮及最终last.ckpt正式测试，PDMS为[**93.9822**][r-GF-a28_vjepa21_both_ema_patch4_repeat2]；首轮94.0718、第一次重跑94.0657继续保留，三次比较见本次新增最终权重结果节。

全量navtrain 85,109场景、25轮／33,250次更新、8节点×8GPU；预训练原Action-DiT＋原continuous RoPE、Proposal64、H＋0.5D8、当前V-JEPA2.1 ViT-L Q/V LoRA32、未来同型号EMA（0.999）、未来384×384原生patch空间2×2池化4个/帧，8帧共32个未来token且输入Scorer。未来仍沿用A28联合去噪及vMSE loss；本次未切换为无噪声的直接L1特征预测。

沿用第一次重跑的同一源码快照与模型配置，3,680份文件哈希已核验；独立run ID为`gapfill_a28_vjepa21_both_ema_patch4_repeat2_seed2_20261115_005632`，从预训练初始化训练，不恢复任何前次checkpoint。训练seed2，val及正式navtest为FP32，正式测试按场景固定seed2。训练与完整12,146场景正式测试结束后直接退出释放，保留时间0；CPFS保存日志、权重及测试结果。

[实际沿用配置](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_dual_ema_repeat_20261112_160049/source_snapshot/DrivoR/navsim/planning/script/config/training/gapfill_a28_vjepa21_both_ema_patch4_repeat.yaml) · [实际启动命令](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vjepa21_both_ema_repeat2_20261115_005632/vjepa21/job.command.sh) · [训测配置核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vjepa21_both_ema_repeat2_20261115_005632/wrapper_validation.json) · [源码快照核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vjepa21_both_ema_repeat2_20261115_005632/snapshot_reuse_validation.json) · [任务登记](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vjepa21_both_ema_repeat2_20261115_005632/registered_jobs.json) · [节点进度](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vjepa21_both_ema_repeat2_20261115_005632/vjepa21/node_state)。

## 当前patch64与双端DINOv3 ViT-B：后续A28正式结果（2026-11-15 11:21）

本次新增两份全量navtrain正式结果：85,109训练场景、18,179独立val场景、8节点×8GPU、25轮／33,250次更新，使用最终last.ckpt。两组各8节点退出码均为0；正式navtest均为相同12,146个有效、唯一场景，average与逐场景均值一致。实际模型配置核对：patch64相对A28只增加当前8×8池化；ViT-B只更换DINOv3型号和官方权重路径，派生维度按该骨干适配。训练seed2、逐场景测试seed2／FP32及训测模型配置一致，测试配置禁用DiT预训练二次加载。

| 新完成：全量navtrain A28消融 | 正式navtest PDMS | Δ对A28 94.0420 | 配对95%区间 | 末轮独立val PDMS |
| --- | ---: | ---: | --- | ---: |
| 当前DINOv3 ViT-L原生patch池化64个，未来EMA原生4R | [**93.7573**][r-GF-a28_current_patch64] | -0.2847 | [-0.5948, +0.0212] | 92.8419 |
| 双端DINOv3 ViT-B/16，当前LoRA＋未来EMA原生4R | [**93.4319**][r-GF-a28_dinov3_vitb_ema] | -0.6101 | [-1.0918, -0.1461] | 92.7290 |

**当前视觉读出预算的1／4／16／64个patch对照已补齐。** 正式PDMS依次为92.5637／92.8907／93.2535／93.7573；当前完整3024个patch的A28为94.0420，当前原生4个Register为92.9164。64−16为+0.5038，配对95%区间[+0.1702, +0.8641]；64−4为+0.8666，区间[+0.4447, +1.3147]。在这些已训练权重上，保留更多当前patch改善了成绩；64−完整patch为-0.2847，区间[-0.5948, +0.0212]跨0，不能宣布64个等价于完整patch或有稳定下降。同为4个当前token，patch4−原生Register4仍为−0.0257、区间[-0.4737, +0.3882]，不能把3024→4的下降归因于Register类型本身。这组只压缩当前scene K/V，未来均保持EMA原生4R/帧×8帧，动作始终4秒2Hz共8pose。ViT内部仍编码完整patch，池化发生在neck／DiT与Scorer读取前；没有延迟／显存实测，暂不能量化速度收益。

**双端DINOv3规模对照已补齐：S／B／L／H+分别为93.5439／93.4319／94.0420／93.4925。** H+−L为-0.5495，136-log配对95%区间[-0.9404, -0.1715]不跨0；S−L为−0.4981、区间[-0.8531, -0.1476]，B−L为−0.6101、区间[-1.0918, -0.1461]。H+−S为-0.0514、区间[-0.4585, +0.3434]；H+−B为+0.0606、区间[-0.3860, +0.4965]；B−S为−0.1120、区间[-0.4769, +0.2393]，这三项区间均跨0。在当前A28固定配方和25轮预算下，L的这次成绩高于S／B／H+，S／B／H+之间尚未建立稳定排名，结果不随规模单调提高。这些实验同时更换当前骨干和EMA未来教师，目标宽度384／768／1024／1280、未来预测头及Scorer投影也随之适配；H+另使用官方SwiGLU。当前完整3024个patch、Q/V LoRA32、Proposal64、LR计划及训练轮数保持一致，但不是相同计算预算。因此不能只归因于当前编码器、参数量或EMA，也不能推广为更大的视觉模型普遍更差；配对区间不包含独立训练seed方差。

| 新结果证据 | 正式测试 | 实际训练配置／最终权重 |
| --- | --- | --- |
| GF-a28_current_patch64 | [CSV][r-GF-a28_current_patch64] · [种子协议][s-GF-a28_current_patch64] | [配置][c-GF-a28_current_patch64] · [last.ckpt][k-GF-a28_current_patch64] |
| GF-a28_dinov3_vitb_ema | [CSV][r-GF-a28_dinov3_vitb_ema] · [种子协议][s-GF-a28_dinov3_vitb_ema] | [配置][c-GF-a28_dinov3_vitb_ema] · [last.ckpt][k-GF-a28_dinov3_vitb_ema] |

[160份正式CSV、实际训测配置与136-log配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261115/evidence.json)。统计按136个navtest log、10,000次配对bootstrap（seed2）计算；区间只覆盖指定checkpoint的测试集差异，不包含独立训练seed方差。半量及trainval本次没有新增正式结果。

[c-GF-a28_current_patch64]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_current_patch64/gapfill_a28_current_patch64_seed2_20261112_203549/code/hydra/config.yaml
[c-GF-a28_dinov3_vitb_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov3_vitb_ema/gapfill_a28_dinov3_vitb_ema_seed2_20261113_125109/code/hydra/config.yaml
[k-GF-a28_current_patch64]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_current_patch64/gapfill_a28_current_patch64_seed2_20261112_203549/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_dinov3_vitb_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov3_vitb_ema/gapfill_a28_dinov3_vitb_ema_seed2_20261113_125109/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_current_patch64]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_current_patch64/gapfill_a28_current_patch64_seed2_20261112_203549/2026.11.15.10.40.35.csv
[r-GF-a28_dinov3_vitb_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov3_vitb_ema/gapfill_a28_dinov3_vitb_ema_seed2_20261113_125109/2026.11.14.21.50.29.csv
[s-GF-a28_current_patch64]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_current_patch64/gapfill_a28_current_patch64_seed2_20261112_203549/seed_protocol.json
[s-GF-a28_dinov3_vitb_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov3_vitb_ema/gapfill_a28_dinov3_vitb_ema_seed2_20261113_125109/seed_protocol.json

## 全量A28：当前与未来均永久冻结Wan2.2 VAE（2026-11-15 14:13）


本组双端冻结VAE已完成25轮及最终last.ckpt正式测试，PDMS为[**81.4411**][r-GF-a28_vae_both_frozen_patch4]，末轮独立val为77.9322；与仅未来VAE的对照见本次新增结果节。


两端均加载与既有未来VAE组一致的官方Wan2.2-TI2V-5B VAE权重，永久冻结，不创建LoRA，也不做EMA。当前帧保持672×1152，取独立单帧的确定性scaled posterior mean，得到42×72网格、3024个48维latent token，经可训练Linear(48,256)送入DiT和Scorer。当前端沿用A28的GridMask；先还原共享特征加载器的ImageNet归一化，再转为Wan的[-1,1]像素。未来端保持384×384，每帧原生latent空间2×2池化得到4个48维token，8帧共32个；加噪输入、预测头、未来loss及Scorer均使用该表示。每帧独立编码，不采样posterior，不压缩时间。


其余沿用当前A28：全量navtrain85,109场景，独立val18,179场景，8节点×8GPU、25轮／33,250次更新，Proposal64，4秒2Hz共8pose，H＋0.5D8轨迹L1及H＋D8配对未来监督；原Action-DiT预训练、原continuous RoPE、默认Register读Action的单向mask，生成分支仍为原加噪和10步flow。当前投影层、DiT、Scorer正常训练；Scorer输入轨迹及预测未来token继续detach。训练seed2在模型创建前设置，val及训后正式navtest使用FP32，navtest逐场景seed2；从预训练初始化重新训练，不恢复已训A28权重。


直接对照为“当前DINOv3 ViT-L LoRA＋冻结未来Wan VAE patch4” **93.7713**；主A28为94.0420。这组还没有正式PDMS，不能判断换成双端VAE后的收益。官方VAE当前和未来接口实测通过，新增7项与既有31项检查通过，覆盖冻结、投影反传、Scorer detach、无EMA以及完整checkpoint恢复。权重接口检查使用合成像素，只验证shape与梯度，没有生成NAVSIM成绩。冻结源码共3,716份文件，包含外部Wan VAE源文件；真实Hydra训测配置一致性查询通过。


启动命令（8节点中每节点启动一次）：


```bash

bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_vae_both_frozen_train_eval.sh

```


[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_vae_both_frozen_patch4.yaml) · [DLC实际冻结配置](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vae_both_frozen_20261115_140743/source_snapshot/DrivoR/navsim/planning/script/config/training/gapfill_a28_vae_both_frozen_patch4.yaml) · [任务登记](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vae_both_frozen_20261115_140743/registered_jobs.json) · [训测配置核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vae_both_frozen_20261115_140743/wrapper_validation.json) · [官方权重接口核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vae_both_frozen_20261115_140743/real_weight_validation.json)。新任务训练和正式测试结束直接释放，无额外保留；日志、checkpoint及结果留在共享目录。

## 双端DINOv3 ViT-H+：后续A28规模对照（2026-11-16 04:55）

新增H+已完成全量navtrain85,109场景、25轮／33,250次更新，独立val18,179场景；8节点退出码均为0。正式navtest为与既有实验相同的12,146个有效、唯一场景，使用最终last.ckpt、逐场景seed2／FP32，average与逐场景均值一致。实际训测Agent及模型配置一致，测试仅禁用DiT预训练重复加载；相对A28只更换DINOv3型号与官方预训练权重路径，派生维度由H+骨干适配。

| 双端DINOv3：全量navtrain，当前LoRA＋未来EMA原生Register | 正式navtest PDMS | Δ对A28 ViT-L | 末轮独立val |
| --- | ---: | ---: | ---: |
| ViT-S/16 | [**93.5439**][r-GF-a28_dinov3_vits_ema] | -0.4981 | 92.4431 |
| ViT-B/16 | [**93.4319**][r-GF-a28_dinov3_vitb_ema] | -0.6101 | 92.7290 |
| ViT-L/16：A28 | [**94.0420**][r-GF-a28_repeat] | +0.0000 | 93.0495 |
| ViT-H+/16 | [**93.4925**][r-GF-a28_dinov3_vithplus_ema] | -0.5495 | 92.9667 |

**双端DINOv3规模对照已补齐：S／B／L／H+分别为93.5439／93.4319／94.0420／93.4925。** H+−L为-0.5495，136-log配对95%区间[-0.9404, -0.1715]不跨0；S−L为−0.4981、区间[-0.8531, -0.1476]，B−L为−0.6101、区间[-1.0918, -0.1461]。H+−S为-0.0514、区间[-0.4585, +0.3434]；H+−B为+0.0606、区间[-0.3860, +0.4965]；B−S为−0.1120、区间[-0.4769, +0.2393]，这三项区间均跨0。在当前A28固定配方和25轮预算下，L的这次成绩高于S／B／H+，S／B／H+之间尚未建立稳定排名，结果不随规模单调提高。这些实验同时更换当前骨干和EMA未来教师，目标宽度384／768／1024／1280、未来预测头及Scorer投影也随之适配；H+另使用官方SwiGLU。当前完整3024个patch、Q/V LoRA32、Proposal64、LR计划及训练轮数保持一致，但不是相同计算预算。因此不能只归因于当前编码器、参数量或EMA，也不能推广为更大的视觉模型普遍更差；配对区间不包含独立训练seed方差。

H+相对L的分项变化：TTC -1.1032点，NC −0.3211、DAC −0.2058；EP +0.1823、DDC +0.2099，Comfort不变。总分下降伴随TTC与碰撞／可行驶区域合规降低，并非各分项全面下降；这些分项尚不能定位到当前编码器或未来目标的单独作用。

[H+正式CSV][r-GF-a28_dinov3_vithplus_ema] · [实际训练配置][c-GF-a28_dinov3_vithplus_ema] · [最终权重][k-GF-a28_dinov3_vithplus_ema] · [测试种子协议][s-GF-a28_dinov3_vithplus_ema]。[161份正式结果、配置与136-log配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261116/evidence.json)。bootstrap按136个log、10,000次配对重采样、seed2计算。半量及trainval本次无新增正式结果。

[c-GF-a28_dinov3_vithplus_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov3_vithplus_ema/gapfill_a28_dinov3_vithplus_ema_seed2_20261113_125109/code/hydra/config.yaml
[k-GF-a28_dinov3_vithplus_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov3_vithplus_ema/gapfill_a28_dinov3_vithplus_ema_seed2_20261113_125109/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_dinov3_vithplus_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov3_vithplus_ema/gapfill_a28_dinov3_vithplus_ema_seed2_20261113_125109/2026.11.15.17.41.54.csv
[s-GF-a28_dinov3_vithplus_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov3_vithplus_ema/gapfill_a28_dinov3_vithplus_ema_seed2_20261113_125109/seed_protocol.json

## A28后续六份最终权重结果：Query对齐、双端VAE与重复训练（2026-11-17 01:27）

本次只新增完成训练后最终 **last.ckpt** 的六份正式测试结果，逐epoch checkpoint补测不加入本次汇总，也不增加训练实验计数。六组均为全量navtrain85,109场景、独立val18,179场景、25轮／33,250次更新、8节点×8GPU；训练seed2，正式navtest为同样12,146个有效、唯一场景的逐场景seed2／FP32。三组Query改变生成模式和适用loss；每帧1R组未来共8个token；双端VAE两端都冻结且不创建LoRA／EMA；V-JEPA2.1组仍为当前LoRA＋未来EMA patch4。动作始终4秒2Hz、8个pose，Proposal64，预测轨迹与未来表征仍detach后送入Scorer。

| 新完成实验：全量navtrain | 最终last.ckpt navtest PDMS | Δ对A28 94.0420 | 136-log配对95%区间 | 训练末轮独立val |
| --- | ---: | ---: | --- | ---: |
| Action生成＋Register Query L1对齐 | [**93.8044**][r-GF-a28_register_query_l1] | -0.2376 | [-0.5672, +0.0625] | 92.6835 |
| Action Query L1对齐＋Register生成 | [**93.8881**][r-GF-a28_action_query_l1] | -0.1539 | [-0.4331, +0.1191] | 93.0985 |
| Action／Register均Query L1对齐 | [**93.8164**][r-GF-a28_both_query_l1] | -0.2256 | [-0.5955, +0.0909] | 93.1036 |
| 双端Wan2.2 VAE均冻结 | [**81.4411**][r-GF-a28_vae_both_frozen_patch4] | -12.6009 | [-14.3465, -10.8841] | 77.9322 |
| 每帧1个Register、共8个未来token：独立重跑 | [**93.9654**][r-GF-a28_register_avg1_repeat] | -0.0766 | [-0.4400, +0.2513] | 92.9929 |
| 双端V-JEPA2.1＋EMA patch4：第三次训练 | [**93.9822**][r-GF-a28_vjepa21_both_ema_patch4_repeat2] | -0.0598 | [-0.4988, +0.3482] | 93.2534 |

训练末轮val来自训练期间的独立验证，不是本次新做逐epoch navtest；其协议与正式navtest不同。

| Action分支 | Register分支 | 未来loss | 最终navtest PDMS | Δ对A28 |
| --- | --- | --- | ---: | ---: |
| Flow生成 | Flow生成 | vMSE | [**94.0420**][r-GF-a28_repeat] | +0.0000 |
| Flow生成 | Query直接对齐 | 干净特征L1 | [**93.8044**][r-GF-a28_register_query_l1] | -0.2376 |
| Query直接对齐 | Flow生成 | vMSE | [**93.8881**][r-GF-a28_action_query_l1] | -0.1539 |
| Query直接对齐 | Query直接对齐 | 干净特征L1 | [**93.8164**][r-GF-a28_both_query_l1] | -0.2256 |

**Query对齐三组没有建立优于A28的证据。** Register Query为93.8044、Action Query为93.8881、双Query为93.8164；相对Flow／Flow A28分别-0.2376、-0.1539、-0.2256，配对区间[-0.5672, +0.0625]、[-0.4331, +0.1191]、[-0.5955, +0.0909]均跨0。Action Query−Register Query为+0.0837、区间[-0.2816, +0.4662]；双Query−Action Query为-0.0717、区间[-0.4215, +0.2360]，也不能建立三组间稳定排名。改动不止输入是否加噪：对齐支路使用可学习query、timestep=0和直接输出；Register Query同时把未来loss由vMSE改为干净特征L1，loss量级不能与原A28直接比较。双Query结构上只做一次DiT前向，混合模式仍为生成支路执行10步；尚无这些新Query配置的实际耗时测试，不能套用此前Proposal Flow配置的测时数字。

**每帧1个Register已完成两次训练，均接近A28。** 首次94.0220、重跑93.9654，重跑−首次为-0.0566、区间[-0.3382, +0.2048]；重跑−4R A28为-0.0766、区间[-0.4400, +0.2513]；重跑−每帧2R为+0.0856、区间[-0.2239, +0.3726]，三项均跨0。这是原生4个Register逐帧平均成1个、8帧共8个预测token，未来教师仍为EMA；不是永久冻结未来ViT。首次与重跑分别保留，未取最高分替代重复结果。

| 双端V-JEPA2.1，当前LoRA＋未来EMA patch4 | 最终navtest PDMS | Δ对A28 |
| --- | ---: | ---: |
| 首次 | [**94.0718**][r-GF-a28_vjepa21_both_ema_patch4] | +0.0298 |
| 第一次重跑 | [**94.0657**][r-GF-a28_vjepa21_both_ema_patch4_repeat] | +0.0237 |
| 第二次重跑／第三次训练 | [**93.9822**][r-GF-a28_vjepa21_both_ema_patch4_repeat2] | -0.0598 |

**双端V-JEPA2.1已有三次完整训练结果，尚未显示稳定超过A28。** 首次94.0718→第一次重跑94.0657→第二次重跑93.9822，全幅0.0896点。第三次−首次为-0.0896、区间[-0.3801, +0.2030]；第三次−A28为-0.0598、区间[-0.4988, +0.3482]，均跨0。首两次略高于A28、第三次略低，不能将微小点估计写成V-JEPA2.1必然更好。三次实际模型配置相同，均是训练seed2的重复，不是三个独立训练seed；固定测试seed也不等于严格确定性训练。

| 当前视觉 | 未来视觉／读出 | 最终navtest PDMS | Δ对A28 |
| --- | --- | ---: | ---: |
| DINOv3 LoRA | DINOv3 EMA原生Register | [**94.0420**][r-GF-a28_repeat] | +0.0000 |
| DINOv3冻结 | DINOv3冻结原生Register | [**92.5646**][r-GF-a28_frozen_both] | -1.4775 |
| DINOv3 LoRA | 冻结Wan VAE patch4 | [**93.7713**][r-GF-a28_vae_patch4] | -0.2707 |
| 冻结Wan VAE，无LoRA | 冻结Wan VAE patch4，无EMA | [**81.4411**][r-GF-a28_vae_both_frozen_patch4] | -12.6009 |

**双端冻结VAE明显低于现有A28视觉方案，不能与“仅未来VAE”混为一谈。** 新组合81.4411，相对A28为-12.6009、区间[-14.3465, -10.8841]；当前DINOv3 LoRA＋未来冻结VAE为93.7713，双端VAE相对它为-12.3302、区间[-13.9906, -10.6648]；双端DINOv3均冻结为92.5646，双端VAE相对它为-11.1235、区间[-12.7462, -9.5467]，三项区间均不跨0。新组训练末轮独立val已为77.9322，低分不只在训练后navtest出现。当前端同时从DINOv3语义patch＋LoRA换成冻结VAE的48维latent和可训练投影，未来也换为冻结VAE patch4；结果反映该双端配置在25轮A28配方下的整体效应，不能单独归因于未来VAE、取消EMA或参数量。已核对25轮／33,250更新、8节点成功退出、最终checkpoint及完整固定seed正式CSV；本次结果归档没有进一步隔离表征、优化或实现方面的原因。

| 新结果证据 | 最终正式测试 | 实际训练配置／最终权重 |
| --- | --- | --- |
| Action生成＋Register Query L1对齐 | [CSV][r-GF-a28_register_query_l1] · [种子协议][s-GF-a28_register_query_l1] | [实际配置][c-GF-a28_register_query_l1] · [last.ckpt][k-GF-a28_register_query_l1] |
| Action Query L1对齐＋Register生成 | [CSV][r-GF-a28_action_query_l1] · [种子协议][s-GF-a28_action_query_l1] | [实际配置][c-GF-a28_action_query_l1] · [last.ckpt][k-GF-a28_action_query_l1] |
| Action／Register均Query L1对齐 | [CSV][r-GF-a28_both_query_l1] · [种子协议][s-GF-a28_both_query_l1] | [实际配置][c-GF-a28_both_query_l1] · [last.ckpt][k-GF-a28_both_query_l1] |
| 双端Wan2.2 VAE均冻结 | [CSV][r-GF-a28_vae_both_frozen_patch4] · [种子协议][s-GF-a28_vae_both_frozen_patch4] | [实际配置][c-GF-a28_vae_both_frozen_patch4] · [last.ckpt][k-GF-a28_vae_both_frozen_patch4] |
| 每帧1个Register、共8个未来token：独立重跑 | [CSV][r-GF-a28_register_avg1_repeat] · [种子协议][s-GF-a28_register_avg1_repeat] | [实际配置][c-GF-a28_register_avg1_repeat] · [last.ckpt][k-GF-a28_register_avg1_repeat] |
| 双端V-JEPA2.1＋EMA patch4：第三次训练 | [CSV][r-GF-a28_vjepa21_both_ema_patch4_repeat2] · [种子协议][s-GF-a28_vjepa21_both_ema_patch4_repeat2] | [实际配置][c-GF-a28_vjepa21_both_ema_patch4_repeat2] · [last.ckpt][k-GF-a28_vjepa21_both_ema_patch4_repeat2] |

[167份最终结果索引、新配置核验及配对统计](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261117/evidence.json)。新增六份均核对训练／测试模型配置一致，测试仅关闭预训练重复加载；两个重复实验与各自上一轮模型配置相同。95%区间按136个navtest log、10,000次配对bootstrap、seed2计算，只覆盖指定checkpoint的测试log差异，不包含独立训练seed方差。半量navtrain及trainval本次无新增最终结果。

[c-GF-a28_action_query_l1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_action_query_l1/gapfill_a28_action_query_l1_seed2_20261115_022607/code/hydra/config.yaml
[c-GF-a28_both_query_l1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_both_query_l1/gapfill_a28_both_query_l1_seed2_20261115_022607/code/hydra/config.yaml
[c-GF-a28_register_avg1_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_register_avg1/gapfill_a28_register_avg1_repeat_seed2_20261115_152746/code/hydra/config.yaml
[c-GF-a28_register_query_l1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_register_query_l1/gapfill_a28_register_query_l1_seed2_20261115_022607/code/hydra/config.yaml
[c-GF-a28_vae_both_frozen_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vae_both_frozen_patch4/gapfill_a28_vae_both_frozen_patch4_seed2_20261115_140743/code/hydra/config.yaml
[c-GF-a28_vjepa21_both_ema_patch4_repeat2]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vjepa21_both_ema_patch4_repeat/gapfill_a28_vjepa21_both_ema_patch4_repeat2_seed2_20261115_005632/code/hydra/config.yaml
[k-GF-a28_action_query_l1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_action_query_l1/gapfill_a28_action_query_l1_seed2_20261115_022607/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_both_query_l1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_both_query_l1/gapfill_a28_both_query_l1_seed2_20261115_022607/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_register_avg1_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_register_avg1/gapfill_a28_register_avg1_repeat_seed2_20261115_152746/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_register_query_l1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_register_query_l1/gapfill_a28_register_query_l1_seed2_20261115_022607/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_vae_both_frozen_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vae_both_frozen_patch4/gapfill_a28_vae_both_frozen_patch4_seed2_20261115_140743/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_vjepa21_both_ema_patch4_repeat2]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vjepa21_both_ema_patch4_repeat/gapfill_a28_vjepa21_both_ema_patch4_repeat2_seed2_20261115_005632/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_action_query_l1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_action_query_l1/gapfill_a28_action_query_l1_seed2_20261115_022607/2026.11.16.10.50.01.csv
[r-GF-a28_both_query_l1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_both_query_l1/gapfill_a28_both_query_l1_seed2_20261115_022607/2026.11.16.13.27.41.csv
[r-GF-a28_frozen_both]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_frozen_both/gapfill_a28_frozen_both_seed2_20261105_083126/2026.11.06.03.19.48.csv
[r-GF-a28_register_avg1_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_register_avg1/gapfill_a28_register_avg1_repeat_seed2_20261115_152746/2026.11.16.19.23.08.csv
[r-GF-a28_register_query_l1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_register_query_l1/gapfill_a28_register_query_l1_seed2_20261115_022607/2026.11.16.08.02.17.csv
[r-GF-a28_vae_both_frozen_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vae_both_frozen_patch4/gapfill_a28_vae_both_frozen_patch4_seed2_20261115_140743/2026.11.16.18.58.47.csv
[r-GF-a28_vae_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vae_patch4/gapfill_a28_vae_patch4_seed2_20261105_083126/2026.11.06.10.36.32.csv
[r-GF-a28_vjepa21_both_ema_patch4_repeat2]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa21_both_ema_patch4_repeat/gapfill_a28_vjepa21_both_ema_patch4_repeat2_seed2_20261115_005632/2026.11.17.00.51.39.csv
[s-GF-a28_action_query_l1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_action_query_l1/gapfill_a28_action_query_l1_seed2_20261115_022607/seed_protocol.json
[s-GF-a28_both_query_l1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_both_query_l1/gapfill_a28_both_query_l1_seed2_20261115_022607/seed_protocol.json
[s-GF-a28_register_avg1_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_register_avg1/gapfill_a28_register_avg1_repeat_seed2_20261115_152746/seed_protocol.json
[s-GF-a28_register_query_l1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_register_query_l1/gapfill_a28_register_query_l1_seed2_20261115_022607/seed_protocol.json
[s-GF-a28_vae_both_frozen_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vae_both_frozen_patch4/gapfill_a28_vae_both_frozen_patch4_seed2_20261115_140743/seed_protocol.json
[s-GF-a28_vjepa21_both_ema_patch4_repeat2]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa21_both_ema_patch4_repeat/gapfill_a28_vjepa21_both_ema_patch4_repeat2_seed2_20261115_005632/seed_protocol.json
