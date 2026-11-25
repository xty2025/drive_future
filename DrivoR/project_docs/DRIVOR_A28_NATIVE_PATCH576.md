# A28：8 帧完整原生 patch 实验

实验名：`a28_dino_patch576`。基于当前加速版 `a28_repeat`，未来图像仍按 A28 的 `384×384` 输入 DINOv3 ViT-L/16；每帧直接监督全部 `24×24=576` 个原生 patch 特征，宽度 1024。这里的“原生 patch”指 ViT 输出的 patch token，不是原始渲染视频的像素尺寸。

**2026-11-20 显存检查：80GB 上第二步反向 OOM，当前默认 DDP 配置不通过。** 单卡与 DDP 单 rank（已启用可扩展 allocator）均完成第一步，但 Adam 状态建立后第二步失败。需先解决显存，再启动下面的正式实验。详细结果见 [显存报告](../../artifacts/a28_native_patch576_memory_20261120/REPORT.md)。

随后已停止本地全部占卡进程并实测 8 卡：普通 DDP 的 8 个 rank 均在第二步 OOM；**8 卡 ZeRO-2 的两次更新全部通过，实际张量峰值 68.99 GiB/卡、缓存池峰值 74.02 GiB/卡**。诊断探针保留完整模型、64 候选及全部 patch。正式 launcher 尚未改为 ZeRO-2，接入时还需处理 EMA 在参数回写之后更新，以及验证真实数据/FP32 验证路径。见 [8 卡报告](../../artifacts/a28_native_patch576_multigpu_20261120/REPORT.md)。

目标和预测均为 `[B, candidate/GT, 8, 576, 1024]`。复用现有 patch Teacher 的 `pooling_grid=[24,24]`，原生 24×24 网格到 24×24 的读出逐值相同，没有空间压缩，也没有时间池化。未来时间仍是 `+0.5、+1.0、…、+4.0s`。

保留 A28 的 Wan 预训练、连续 RoPE、Action-first 单向可见性、EMA Teacher、H+D8 监督、X-L1 和 velocity loss、64 个候选，以及未来特征参与评分的原始 `project` 融合方式。训练为完整 navtrain、seed 2、25 epochs、8 节点×8 卡、每卡 batch 1、全局 batch 64，BF16 训练，FP32 验证和最终 navtest。为控制激活和预取内存，开启 DiT 梯度重计算，DataLoader 默认每卡 2 workers、prefetch 1。

配置：

- 模型：`navsim/planning/script/config/common/agent/drivoR_gapfill_a28_dino_patch576.yaml`
- 训练：`navsim/planning/script/config/training/gapfill_a28_dino_patch576.yaml`
- 训练后自动评测：`scripts/training/run_drivor_a28_dino_patch576_train_eval.sh`

## 正式训练后评测

在 DLC PyTorch 分布式任务中配置 **8 节点，每节点 8 张 80GB GPU**，每节点执行一次以下命令。平台注入节点地址和编号，脚本内部启动 torchrun；不要再包一层 torchrun。

```bash
DRIVOR_RUN_ID=a28_dino_patch576_seed2_20261120_run1 \
DRIVOR_PRECISION=bf16-mixed \
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_dino_patch576_train_eval.sh
```

这条命令从 A28 的预训练初始化开始新实验，不自动续训。完成后由 rank 0 使用同一个 patch576 配置执行 FP32 navtest。

训练输出：

```text
/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dino_patch576/a28_dino_patch576_seed2_20261120_run1/
```

## 先检查两步训练的显存

在同样的 8×8 卡任务里执行以下命令，候选数、序列长度和模型宽度保持正式实验设置。只训练两步，不运行验证和最终 navtest。与正式实验使用不同的 run ID。

```bash
DRIVOR_RUN_ID=a28_dino_patch576_seed2_20261120_smoke \
DRIVOR_NUM_WORKERS=2 DRIVOR_PREFETCH_FACTOR=1 \
DRIVOR_PERF_ENABLED=true DRIVOR_PERF_SAMPLE_EVERY=1 \
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_training.sh \
  a28_dino_patch576 \
  ++trainer.params.max_steps=2 \
  trainer.params.limit_train_batches=2 \
  trainer.params.limit_val_batches=0
```

只训练、不自动评测时，也可使用上面的通用训练入口并去掉三个步数/批次限制。

## 只查看配置

以下查询单进程解析配置，不启动训练。两个 `all_scenes` 覆盖只用于避免查询时展开很长的 token 列表，正式训练命令不带它们。

```bash
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_dino_patch576_train_eval.sh \
  train_test_split/scene_filter=all_scenes \
  train_test_split_synthetic/scene_filter=all_scenes \
  --cfg job --package agent --resolve
```

## 资源开销

未来段从 32 增为 4608 token，联合序列长度为 `8+4608=4616`。A28 的评分器将所有未来特征展平再投影到 256 维；保留此设计后，投影层为 `Linear(4718592,256)`，有 **1,207,959,808 个参数**。该层的 FP32 权重、梯度和两份 Adam 状态合计约 **18 GiB/卡**，还需其他模型状态、激活、混合精度临时副本和多卡通信缓冲区。

每份 `[64,8,576,1024]` FP32 预测/噪声张量另占 **1.125 GiB/卡**。梯度重计算减少保存的中间激活，但不减少参数、优化器状态或计算量。

完整生产规模的实测：单卡第一步 allocated 峰值 **66.56 GiB**；DDP 单 rank 第一步峰值 **71.85 GiB**。两者均在第二步反向 OOM。DDP 测试失败时已分配 **76.88 GiB**，空闲缓存约 149 MiB，还需申请 3.38 GiB，因此可扩展 allocator 也未解决容量问题。输入为合成批次、oracle 标签为占位值，模型、loss 和优化器按生产配置执行。

测试覆盖完整 8×576 位置的原生 patch 值与空间顺序、逐帧隔离、训练反向传播、部署推理不调用未来 Teacher，以及训练/评测脚本选择同一配置。反向传播测试使用缩小的通道数、层数和候选数，不能代替 64 候选生产模型的显存测试。

另外已加载真实 ViT-L 预训练权重（415/415 张量），在 A100 上用 BF16 为 8 张合成图像提取目标：输出 `[1,1,8,576,1024]`、全部有限、Teacher 无梯度，且 576 个位置的值与池化之前的原生 patch 输出逐位相同。这项检查只验证目标提取，不产生 NAVSIM 指标。

新增实验测试和现有 A28 启动/评测回归测试共 **83 项通过**。正式模型配置和两步训练参数均已通过实际启动入口的配置解析；完整生产模型的显存测试已执行并发现第二步 OOM，长训练尚未启动。
