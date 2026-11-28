# 全量 A28：DiT 初始化与 1024 隐藏维度对照

两组均从当前 `gapfill_a28_repeat` 独立继承，全量 navtrain 85,109 场景、独立 val 18,179 场景；
25 轮、8 节点×8 GPU、每卡 batch 1、全局 batch 64、seed 2。
训练 BF16 mixed，验证与训练结束后的首份正式 navtest 为 FP32；2026-11-23追加最终权重的BF16＋Flash、2步推理复测，结果见下。
保持当前 DINOv3 ViT-L Q/V LoRA32、未来 DINOv3 EMA 原生 Register（8 帧×4 个×1024 维）、
H＋0.5D8 轨迹监督、H＋D8 未来监督、Scorer 读取预测 Register、64 候选及原 continuous RoPE。

| 配置 | DiT 初始化 | 隐藏维度 | FFN | 层数 | 注意力 heads×head_dim |
| --- | --- | ---: | ---: | ---: | --- |
| `gapfill_a28_no_dit_pretrain` | 随机，`pretrained_path: null` | 256 | 1024 | 30 | 24×128 |
| `gapfill_a28_dit1024_pretrained` | 对应的转换后 Wan2.2 预训练 | 1024 | 4096 | 30 | 24×128 |

1024 版加载 `/cpfs29jb/data/zhaozc/project/FastWam_re/checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim_3outdim.pt`。
FFN 4096 是该权重的元数据要求。当前视觉、Scorer 保持 256 宽，已有的 scene/ego 投影负责连接较宽 DiT。
随机组只取消 DiT 预训练；视觉 DINOv3 仍使用预训练。两组均不恢复之前已经训练的 checkpoint。

在 DLC 的 8 节点 PyTorch 任务中，每节点执行对应命令；平台提供节点编号和主节点地址：

```bash
DRIVOR_RUN_ID=a28_no_dit_pretrain_seed2_20261120 \
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_no_dit_pretrain_train_eval.sh

DRIVOR_RUN_ID=a28_dit1024_pretrained_seed2_20261120 \
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_dit1024_pretrained_train_eval.sh
```

脚本在训练结束后由主节点加载该组最终完整 checkpoint 并自动运行正式 navtest；测试不重新加载 DiT 初始化权重。
本次 DLC 任务使用冻结的源码快照、带时间戳的独立 run ID，以及 workers=2/prefetch=1。
提交目录与实际任务编号见 [本次 DLC 提交记录](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_dit_init_width_20261120_165910/README.md)。

## 最终权重结果：预训练与DiT容量消融（2026-11-23）

三行均为全量navtrain、25轮／33,250次更新、seed2及64候选，完整navtest 12,146个有效场景。本次仅重新测试已有完整权重；BF16列统一使用Flash与2步Flow，Δ对同口径A28主基线。

| DiT配置 | 原FP32／10步 PDMS | BF16＋Flash／2步 PDMS | Δ对BF16预训练256宽A28 | 完整本次结果 |
| --- | ---: | ---: | ---: | --- |
| 预训练256宽A28 | 94.0420 | 94.1422 | +0.0000 | [result](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_repeat_last/result.json) |
| 256宽随机DiT | 93.7497 | 93.6006 | -0.5416 | [result](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_new_completed_bf16_flash2_20261123/a28_no_dit_pretrain_last/result.json) |
| 1024宽预训练DiT | 93.8072 | 93.7115 | -0.4307 | [result](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_new_completed_bf16_flash2_20261123/a28_dit1024_pretrained_last/result.json) |

相同256宽结构下，保留DiT预训练高出随机初始化0.5416分，支持在当前配方中保留预训练。1024宽预训练未超过256宽主基线，低0.4307分；它同时扩大hidden、FFN和连接投影，不能解释成只改变单一维度。1024预训练比256随机高+0.1109分，同时跨初始化与容量，不能归因于容量本身。这些是单次训练、seed2测试的点估计，没有新增多种子显著性结论。

两项同权重从原FP32／10步到本次BF16／2步分别变化-0.1491、-0.0957分；精度、注意力与步数同时变化，不作为单独BF16误差。1024宽最终均值使用补齐35个失败Oracle评分后的[完整CSV](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_new_completed_bf16_flash2_20261123/a28_dit1024_pretrained_last/score_recovery/complete_navtest.csv)，原预测保持不变。

全部分项、原始CSV及checkpoint索引见[BF16消融汇总](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/PAPER_TABLE_ORDER_BF16_FLASH_2STEP_RESULTS_20261117.md)；[本地9组完成报告](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/REPORT.md)。
