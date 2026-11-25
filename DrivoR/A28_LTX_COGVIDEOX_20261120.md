# A28：原生 LTX-Video / CogVideoX DiT＋双端冻结 VAE

两组都使用完整原生 DiT，当前与未来特征均由该模型自己的冻结 VAE 提取。保留 A28 的全量 navtrain 85,109 场景、独立 val 18,179 场景、64 候选、人类轨迹 L1＋0.5×D8 L1、未来辅助监督及 register-conditioned Scorer。25 轮，64 GPU 总 batch 64，训练与 navtest seed 2；学习率峰值 2e-4，原 warmup/cosine 学习率计划不变。

| 设置 | LTX-Video | CogVideoX |
| --- | --- | --- |
| 原始模型 | LTX-Video 2B v0.9.5 | zai-org/CogVideoX-2b |
| DiT | 28 层，hidden 2048，FFN 8192，32×64 heads | 30 层，hidden 1920，FFN 7680，30×64 heads |
| 权重 | 原始 safetensors，严格加载，无插值 | 原始 Diffusers safetensors，完整加载，无插值 |
| VAE latent channels | 128 | 16 |
| 当前帧 | 672×1152 → VAE 21×36，共 756 token | 672×1152 → VAE 84×144 → 原生 patch2，共 3024 token |
| 当前特征进入位置 | 原生 cross-attention 的 K/V | 自注意力最前面的 Current 前缀 |
| 未来目标 | 每帧 384×384 → 12×12 → average pool 2×2×128 | 每帧 384×384 → 48×48 → average pool 2×2×16 |
| 位置编码 | 原生三轴 RoPE；动作与未来共享 0.5–4.0 秒的时间坐标 | 原生固定 3D sin-cos；2B 不使用 RoPE |
| 训练时间采样 | 官方 full-2B trainer 的 shifted logit-normal | 官方 trainer 的均匀整数 0–999 |
| 加噪 | Rectified flow，标准正态噪声 | VP 扩散，标准正态噪声，v-prediction |
| 推理调度 | v0.9.5 权重内的 LinearQuadratic＋Euler | 权重自带的 CogVideoXDDIMScheduler，eta=0 |

CogVideoX 当前帧的 patch2 是把四个原生潜变量拼成一个向量，**不做平均池化、不丢弃潜变量**。未来端才做 2×2 平均池化。八个未来帧分别作为长度为一的视频编码，保持 +0.5…+4.0 秒的一一对应，没有时间压缩。两端 VAE 都取冻结后验均值，并保留各自的原生 latent 缩放（LTX per-channel mean/std；CogVideoX ×1.15258426）。

LTX 自注意力顺序为 `[Action(8) | Future(32)]`，当前帧只从 cross-attention 进入。CogVideoX 顺序为 `[Current(3024) | Action(8) | Future(32)]`，可见性如下：

| query \ key | Current | Action | Future |
| --- | --- | --- | --- |
| Current | ✓ | ✗ | ✗ |
| Action | ✓ | ✓ | ✗ |
| Future | ✓ | ✓ | ✓ |

每条候选各自计算 Action/Future；候选间不互相注意。由于 Current 不读 Action/Future，每层 Current 只计算一次，与复制 64 份再施加上述 mask 的结果等价。候选以 4 条分块读取 Current K/V，避免复制巨大前缀的驻留开销。LTX 同样共享 cross-attention K/V。两组都保留原生 norm、调制、Q/K 归一化和完整 FFN，只替换输入适配并施加指定的信息流。

动作输入/输出为新建适配层。未来端复用原生 VAE-latent 投影：LTX 直接使用 128 维原生输入输出头；CogVideoX 将一个池化 cell 视作常量 2×2 原生 latent patch，复用原生 Conv2d 输入投影，并将原生输出头的 2×2 子格平均回 16 维。两端没有低维 DiT 插值或抽层。

训练噪声和监督换算：

- LTX：`t = sigmoid(N(mu(40), 1))`，`mu(n) = 0.95 + (n−1024)×1.1/3072`；这里 `n=8+32=40` 是每条候选的加噪 token 数，当前 cross-attention 条件不计入。`x_t=(1−t)x_0+tε`，原生 velocity 为 `ε−x_0`，输出换算 `x̂_0=x_t−t v̂`。
- CogVideoX：`t ~ Uniform{0,…,999}`，`x_t=√ᾱ_t x_0+√(1−ᾱ_t)ε`，`x̂_0=√ᾱ_t x_t−√(1−ᾱ_t)v̂`。完整保留权重自带的 scaled-linear beta、zero terminal SNR 和 `snr_shift_scale=3`。
- 每场景一个 t、候选间独立标准正态噪声，沿用 A28 的候选采样组织方式。原生预测转换到 clean X 后做人类/D8 轨迹匹配与物理 L1；未来端分别使用 LTX velocity MSE、CogVideoX 官方 `1/(1−ᾱ_t)` 加权 clean-X MSE。没有继承 Wan 的 shift=5、bell-shaped loss 权重或 sigma≥0.1 的损失截断。
- 训练用 FP32 参数和优化器、BF16 前向、ZeRO-2 与梯度重计算；验证和 navtest 用 FP32。DLC 沿用当前 A28 的 10 步推理对比预算，时间点和步进公式分别来自各自原生 scheduler。

权重目录：

```text
/cpfs29jb/data/zhaozc/weight/Lightricks/LTX-Video/ltx-video-2b-v0.9.5.safetensors
/cpfs29jb/data/zhaozc/weight/zai-org/CogVideoX-2b/
```

CogVideoX 下载固定到 revision `1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01`，下载时仅在该进程内关闭代理，经 `hf-mirror.com` 分段下载并验证官方 LFS SHA256。实际使用 transformer、vae、scheduler；视觉条件替代文本，不需要加载 T5。

单机 8 卡训练并自动评估的命令（完整 DLC 64 卡命令会另存于提交目录）：

```bash
cd /cpfs29jb/data/zhaozc/project/drive_future/DrivoR
export PYTHONPATH=/cpfs29jb/data/zhaozc/project/drive_future/DrivoR:/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/nuplan-devkit
export NPROC_PER_NODE=8 NNODES=1
export DRIVOR_PRECISION=32-true
export DRIVOR_RUN_ID=a28_ltx_2b_vae_both_frozen_patch4_seed2_local
bash scripts/training/run_drivor_a28_ltx_2b_vae_both_frozen_patch4_train_eval.sh agent.config.action_dit.num_inference_steps=10
```

```bash
cd /cpfs29jb/data/zhaozc/project/drive_future/DrivoR
export PYTHONPATH=/cpfs29jb/data/zhaozc/project/drive_future/DrivoR:/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/nuplan-devkit
export NPROC_PER_NODE=8 NNODES=1
export DRIVOR_PRECISION=32-true
export DRIVOR_RUN_ID=a28_cogvideox_2b_vae_both_frozen_patch4_seed2_local
bash scripts/training/run_drivor_a28_cogvideox_2b_vae_both_frozen_patch4_train_eval.sh agent.config.action_dit.num_inference_steps=10
```

启动配置分别为 `gapfill_a28_ltx_2b_vae_both_frozen_patch4.yaml` 和 `gapfill_a28_cogvideox_2b_vae_both_frozen_patch4.yaml`。本地 8 卡命令的总 batch/每轮步数会随卡数变化；DLC 才是与已有 A28 相同的 8 节点×8 卡对比配置。

官方参考源码已保存于 `artifacts/dlc_submissions/a28_ltx_cogvideox_20261120/upstream/`：LTX 的 `timestep_samplers.py`、`training_strategies.py`、`configs/ltxv_2b_full.yaml`；CogVideoX 的 `finetune/models/cogvideox_t2v/lora_trainer.py`。这里采用的是官方公开训练器的采样方案，不把未公开的完整预训练过程当作已验证事实。

DLC 提交目录：`artifacts/dlc_submissions/a28_ltx_cogvideox_20261120/`。提交使用冻结代码快照，包括用户指定 FastWam 下的 LTX 源码。任务完成或失败即退出，不留占卡程序。该目录同时记录权重校验、配置解析、测试和多卡预检结果；合成预检只证明形状、显存与更新，不代表 NAVSIM 性能。

已提交：LTX `dlcvyjmrvjcik30f`；CogVideoX `dlcwsiex7kbrsw82`。两组均为 8 节点×8 GPU。最新状态与实际冻结启动命令见[提交记录](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_ltx_cogvideox_20261120/README.md)。

配置与代码入口：

- [LTX 实验配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_a28_ltx_2b_vae_both_frozen_patch4.yaml)；[CogVideoX 实验配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_a28_cogvideox_2b_vae_both_frozen_patch4.yaml)。
- [完整原生 DiT 与分段注意力](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit_register/native_video_dit.py)。
- [双端冻结 VAE 与未来池化](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit_register/native_video_vae.py)。
- [原生加噪、时间采样与推理调度](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit_register/native_video_schedule.py)。
- [行为与数值对照测试](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/tests/test_a28_native_video.py)。
