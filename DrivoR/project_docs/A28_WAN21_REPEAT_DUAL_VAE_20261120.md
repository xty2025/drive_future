# Wan2.1 1.3B 重跑与同系列双端冻结 VAE

两组基于 A28，均使用原生 Wan2.1-T2V-1.3B DiT 预训练：hidden=1536、FFN=8960、30 层、12 头×128。
全量 navtrain 85,109 场景，独立 val 18,179 场景，25 epoch、33,250 optimizer updates，8 节点×8 GPU、每卡 batch 1、累计 1，训练及正式 navtest seed=2。
保留 H＋0.5D8 轨迹监督、H＋D8 未来监督、64 候选、continuous RoPE、Scorer 读取预测未来。
两组保持原 AdamW 学习率 2e-4：3325 步 warmup 后 cosine decay 至 0，梯度裁剪仍为 0。
从预训练初始化重新训练，不续训旧 checkpoint；训练后自动完整 FP32 navtest。2026-11-23追加同一最终权重的本地BF16复测，结果见下。

| 项目 | 原配置重跑 | 同系列双端冻结 VAE |
| --- | --- | --- |
| variant | `wan21_1p3b_repeat` | `a28_wan21_1p3b_vae_both_frozen_patch4` |
| 当前特征 | DINOv3 ViT-L16＋Q/V LoRA rank32 | 官方 Wan2.1 VAE，全冻结＋可训练 neck |
| 当前分辨率 | 672×1152 | 672×1152 |
| 当前网格 | 42×72＝3024 个原生 patch | 84×144＝12096 个原生 latent，16 通道；无池化 |
| 未来特征 | 当前 ViT 有效权重的 EMA，1024 维 | 官方 Wan2.1 VAE，全冻结，16 维 |
| 未来帧 | 8 帧，每帧 384×384 | 8 帧，每帧 384×384 |
| 未来读出 | 每帧 4 个原生 Register | 每帧 48×48 latent 网格平均池化至 2×2 |
| 未来目标 | `[B,K,8,4,1024]` | `[B,K,8,4,16]` |
| VAE 时间处理 | 不使用 VAE | 每帧独立 length-one 编码，不压缩／池化 8 个时间位置 |

VAE checkpoint 是 `/cpfs29jb/data/zhaozc/project/FastWam_re/checkpoints/Wan-AI/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth`。
实现文件虽然位于 FastWam 的 `models/wan22/wan_video_vae.py`，其中同时提供两代结构；
新组显式 `vae.version: wan21`，实例化 `WanVideoVAE`（16 通道、空间因子 8），严格加载 Wan2.1 权重。
旧 Wan2.2 路径仍默认 `WanVideoVAE38`（48 通道、空间因子 16）。两端使用同一 checkpoint 和官方缩放后的 posterior mean；不做 posterior sampling。
全冻结指两份 VAE；neck、DiT、新轨迹／未来输入输出适配层和 Scorer 正常训练。
当前保持 A28 GridMask；未来目标不做增强。

训练使用 DeepSpeed ZeRO stage 2、FP32 参数／优化器、显式 BF16 前向；验证与正式测试 FP32。
正式评测恢复完整训练 checkpoint，并关闭 DiT 初始化权重的再次加载。

```bash
DRIVOR_RUN_ID=gapfill_wan21_1p3b_repeat_seed2_run1 \
NNODES=8 NPROC_PER_NODE=8 \
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_wan21_1p3b_repeat_train_eval.sh

DRIVOR_RUN_ID=gapfill_a28_wan21_1p3b_vae_both_frozen_patch4_seed2_run1 \
NNODES=8 NPROC_PER_NODE=8 \
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_wan21_1p3b_vae_both_frozen_patch4_train_eval.sh
```

以上用于 DLC 8 节点分布式作业，由平台注入主节点地址和节点编号。
已提交任务使用独立 run_id 和固定源码快照，具体命令与 Job ID 见
[提交记录](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_wan21_repeat_dual_vae_20261120/README.md)。

## 最终权重结果：同骨干下的双端特征替换（2026-11-23）

两组均为第25轮完整checkpoint、12,146个唯一有效navtest场景、逐场景seed2、64候选；本次BF16 Flow为2步，DiT／Scorer使用Flash。

| 原生Wan2.1 1.3B配置 | 原FP32／10步 PDMS | 本次BF16 PDMS | NC | DAC | EP | TTC | Δ对同骨干DINO | 本次结果 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 原生Wan2.1 1.3B＋DINOv3 | 93.3512 | 93.5182 | 98.9256 | 98.8968 | 90.1061 | 96.2951 | +0.0000 | [result](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_new_completed_bf16_flash2_20261123/wan21_1p3b_repeat_last/result.json) |
| 原生Wan2.1 1.3B＋双端冻结VAE | 79.4953 | 79.5999 | 97.9788 | 92.8454 | 67.4524 | 93.4958 | -13.9183 | [result](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/retry_file_limits_20261123/a28_wan21_1p3b_vae_both_frozen_patch4_last/result.json) |

同一原生Wan2.1 DiT下，双端冻结VAE从DINO方案的93.5182降到79.5999，差值-13.9183分；EP从90.1061降到67.4524（-22.6537），DAC从98.8968降到92.8454（-6.0514），TTC也下降2.7993。这反映出推进和可行驶区域合规同时受损。

改动覆盖当前视觉与未来目标两端：DINO LoRA／EMA换为冻结VAE，当前网格3024→12096，未来原生Register换为2×2 latent池化，目标宽度1024→16。它检验整套双端VAE替换，不能把差值单独归因于未来Teacher。每个未来时间位置仍独立编码，没有时间池化。

Wan2.1 VAE保留官方**384维单头BF16 Math SDPA**；DiT和Scorer为BF16＋Flash，Flow去噪2步。BF16汇总中的Wan2.2双端VAE的官方例外是**640维**，两者不能混写。Wan2.2双端VAE的81.8099与本组79.5999同时跨DiT／VAE结构及目标几何，不能用作只切换VAE代际的对照。

DINO重跑与转换后Wan2.2预训练256宽A28的同口径94.1422相比低0.6239分；该比较同时改变DiT骨干与预训练来源。原生Wan首次历史训练与本次repeat属于不同训练记录，不能把两者差值作为BF16复测增益。

本次相对各自原FP32／10步分别变化+0.1671、+0.1046分，远小于双端替换的13.9183分差距。VAE引用减少CPU进程、提高文件句柄上限后的[完整重测CSV](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/retry_file_limits_20261123/a28_wan21_1p3b_vae_both_frozen_patch4_last/evaluation/2026.11.23.08.38.43.csv)，不使用原中断结果。完整原FP32／BF16对照及权重索引见[BF16消融汇总](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/PAPER_TABLE_ORDER_BF16_FLASH_2STEP_RESULTS_20261117.md)。
