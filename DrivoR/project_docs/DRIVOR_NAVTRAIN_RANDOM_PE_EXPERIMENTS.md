# 完整navtrain：原结构随机Action-DiT＋可学习PE的五组实验

五组均使用**完整navtrain的85,109个训练场景**，原18,179个val场景独立验证，入口为`run_training.py`。生成器全部为**随机初始化的原Action-DiT结构**：hidden256、30层、24 heads×128、FFN1024；DINOv3视觉与Wan VAE按各自设计使用预训练。默认25轮、8机×8卡、每卡batch1、累积1，合计33,250个optimizer step。

五组已经配置为**加速版**，训练结束自动运行**固定逐场景base seed=2、FP32 navtest**。已于2026-11-01按用户指定在五个既有DLC上续接；本次整理的第1–3组均已完成25轮训练与最终测试；具体DLC映射、输出RunID及两项旧补测的迁移见[本次启动记录](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/chain_20261101_014110/README.md)。

## 第1–3组已完成结果（2026-11-02更新）

本节只整理全量navtrain、随机初始化原Action-DiT的**原生DINO Register、DINO patch4、VAE patch4**三组。最终测试统一为`navsim_scene_seed_v1`：逐场景base seed=2、FP32、与rank无关，每组12,146/12,146场景有效且token集合相同。分数为逐场景`score×100`的均值；先计算未舍入均值之差，再保留四位小数，不按navtest挑选epoch。

| 实验 | 未来表征目标 | 最终navtest PDMS | 相对原生Register |
| --- | --- | ---: | ---: |
| 1／原生DINO Register | DINOv3 EMA，8帧×4×1024 | [93.4454](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_register/navtrain_random_pe_register_seed2_20261101_014110/2026.11.02.01.20.24.csv) | +0.0000 |
| 2／DINOv3 patch4 | DINOv3 EMA，原生patch每帧pool到4个，8×4×1024 | [93.4703](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_dino_patch4/navtrain_random_pe_dino_patch4_seed2_20261101_014110/2026.11.02.01.21.42.csv) | +0.0249 |
| 3／Wan VAE patch4 | 冻结预训练Wan2.2 VAE，每帧pool到4个，8×4×48 | [93.5978](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_vae_patch4/navtrain_random_pe_vae_patch4_seed2_20261101_014110/2026.11.02.03.03.16.csv) | +0.1524 |

| 实验 | PDMS | NC | DAC | EP | TTC | C | DDC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原生DINO Register | 93.4454 | 98.5839 | 98.4522 | 91.8545 | 95.0683 | 100.0000 | 96.5462 |
| DINOv3 patch4 | 93.4703 | 98.5757 | 98.4110 | 91.8501 | 95.2083 | 99.9835 | 96.6203 |
| Wan VAE patch4 | 93.5978 | 98.6415 | 98.5427 | 91.9998 | 95.1754 | 100.0000 | 96.6450 |

三个未来表征版本中，VAE本次得分最高：比原生Register高 **+0.1524**，比DINO patch4高 **+0.1275**；DINO patch4与原生Register只差 **+0.0249**。这些是同一训练seed、同一固定推理seed的观测排序，尚不能宣称跨训练seed稳定或统计显著。

VAE方案同时把目标宽度从1024改为48、EMA目标改为冻结预训练目标，并适配未来读写层与Scorer投影；因此不能将其差值全部解释成“VAE语义更好”。三组均保留当前帧DINOv3、H＋0.5×D8轨迹监督，以及预测未来进入Scorer的设计。

### 与原A28的94.2847、半量随机版的93.5916对齐

| 原Action-DiT实验 | 训练场景 | DiT初始化 | DiT位置编码 | 固定seed2 PDMS |
| --- | ---: | --- | --- | ---: |
| 原A28 | 85,109 | 预训练 | 原连续RoPE | [94.2847](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/eval_navtest_action_dit_dinov3_vitl_human_xl1_diverse8_l1_register_scorer/action_dit_human_xl1_diverse8_l1_register_scorer_seed2_20261022_210127/seed2_20261031_121442/2026.10.31.16.48.17.csv) |
| 半量原A28 | 42,555 | 预训练 | 原连续RoPE | [93.2904](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28/half_a28_seed2_after_dlcatlogbw4zbpn3_20261024_231341/seed2_20261031_121442/2026.10.31.20.38.39.csv) |
| 半量随机版，改动1 | 42,555 | 随机 | 原连续RoPE | [93.5916](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28_random_dit/half_a28_random_dit_seed2_after_dlc1aktix72nfi39_20261024_231341/seed2_20261031_121442/2026.10.31.15.27.17.csv) |
| 半量学习PE，改动19 | 42,555 | 预训练 | 无RoPE＋学习PE | [93.3307](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28_learned_pe_no_rope/half_a28_learned_pe_no_rope_seed2_after_dlc1aktix72nfi39_20261027_203336/seed2_20261031_121442/2026.10.31.15.23.38.csv) |
| 本次全量原生Register | 85,109 | 随机 | 无RoPE＋学习PE | [93.4454](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_register/navtrain_random_pe_register_seed2_20261101_014110/2026.11.02.01.20.24.csv) |

本次“原生DINO Register”只描述未来目标类型；完整配方是**随机初始化原Action-DiT＋无RoPE＋学习PE＋EMA原生Register**。它不是预训练原A28的原样复现。

本次93.4454比原A28的94.2847低 **0.8393** 分，但同时改变初始化、位置编码和加速设置；比半量随机版93.5916低 **0.1462** 分，也同时改变数据量、位置编码与加速设置。因此不能把前者直接称为“去掉预训练的损失”，也不能把后者直接称为“更多数据导致退化”。

半量随机版相对半量预训练版为+0.3013，半量预训练的学习PE相对原RoPE为+0.0403。这两项既不支持简单归罪于随机初始化或去RoPE，也不能排除它们与全量数据的交互。最缺的对照仍是“全量85,109＋随机原Action-DiT＋原连续RoPE＋同一加速实现”；严格判断数据量还要统一半量/全量的代码和加速设置，并重复独立训练seed。当前没有这项已完成的匹配对照。

配置和训练日志核对：三组均实际加载85,109个训练场景，独立val为18,179场景；完成25轮、33,250次更新，使用最后一轮`last.ckpt`。半量随机对照为42,555场景、16,625步。原DiT均为hidden256、30层、24×128 attention、FFN1024，时间采样参数及主要loss配置保持；本次Teacher batch为32、DiT关闭梯度重算、推理启用K/V缓存，半量旧版分别为4、开启重算及旧推理执行路径。

训练seed和最终测试seed都已固定。相比半量随机版，本次全量原生Register的EP从 **90.6479→91.8545**，TTC从 **96.3033→95.0683**；进度与安全项方向不同，不能概括为所有能力一起下降。最后5轮val均值为 **92.5675→92.6445**，仅作过程参考：训练全局seed已固定，但val未逐场景固定同一噪声，不能代替最终navtest。

### 原Action-DiT的VAE历史对照

原Action-DiT此前已做过预训练半量`a28_vae16`：**[93.3905](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28_vae16/half_a28_vae16_seed2_20261024_231341/seed2_20261031_121442/2026.10.31.20.52.22.csv)**，相对半量原A28为 **+0.1001**；每帧pool到16个token，8×16×48。本次随机全量`vae_patch4`为**93.5978**，每帧4个token，8×4×48。

两者都保留当前DINOv3，将未来目标换为冻结预训练Wan2.2 VAE；未来RGB384×384，共8帧，各帧独立编码。但token数量、初始化、位置方案及数据量不同，不能把两者分差当作纯数据量收益。

### 本次三组的原始证据

| 实验 | 实际训练、权重及测试记录 |
| --- | --- |
| 原生DINO Register | [训练配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/training_drivoR_navtrain_random_pe_register/navtrain_random_pe_register_seed2_20261101_014110/code/hydra/config.yaml) · [checkpoint](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/training_drivoR_navtrain_random_pe_register/navtrain_random_pe_register_seed2_20261101_014110/lightning_logs/version_0/checkpoints/last.ckpt) · [CSV](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_register/navtrain_random_pe_register_seed2_20261101_014110/2026.11.02.01.20.24.csv) · [评测配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_register/navtrain_random_pe_register_seed2_20261101_014110/code/hydra/config.yaml) · [seed记录](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_register/navtrain_random_pe_register_seed2_20261101_014110/seed_protocol.json) |
| DINOv3 patch4 | [训练配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/training_drivoR_navtrain_random_pe_dino_patch4/navtrain_random_pe_dino_patch4_seed2_20261101_014110/code/hydra/config.yaml) · [checkpoint](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/training_drivoR_navtrain_random_pe_dino_patch4/navtrain_random_pe_dino_patch4_seed2_20261101_014110/lightning_logs/version_0/checkpoints/last.ckpt) · [CSV](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_dino_patch4/navtrain_random_pe_dino_patch4_seed2_20261101_014110/2026.11.02.01.21.42.csv) · [评测配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_dino_patch4/navtrain_random_pe_dino_patch4_seed2_20261101_014110/code/hydra/config.yaml) · [seed记录](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_dino_patch4/navtrain_random_pe_dino_patch4_seed2_20261101_014110/seed_protocol.json) |
| Wan VAE patch4 | [训练配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/training_drivoR_navtrain_random_pe_vae_patch4/navtrain_random_pe_vae_patch4_seed2_20261101_014110/code/hydra/config.yaml) · [checkpoint](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/training_drivoR_navtrain_random_pe_vae_patch4/navtrain_random_pe_vae_patch4_seed2_20261101_014110/lightning_logs/version_0/checkpoints/last.ckpt) · [CSV](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_vae_patch4/navtrain_random_pe_vae_patch4_seed2_20261101_014110/2026.11.02.03.03.16.csv) · [评测配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_vae_patch4/navtrain_random_pe_vae_patch4_seed2_20261101_014110/code/hydra/config.yaml) · [seed记录](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_vae_patch4/navtrain_random_pe_vae_patch4_seed2_20261101_014110/seed_protocol.json) |

逐场景CSV均值、SHA256、seed协议和日志统计见[核验记录](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261102/evidence.json)；原A28/半量随机与本次全量的字段差异见[配置核对](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261102/configuration_checks.json)。上述结论只针对这三组与明确列出的历史对照。

## 五个配置

| 编号／入口参数 | 轨迹监督 | 每条候选的未来目标 | Scorer是否接收未来预测 |
| --- | --- | --- | --- |
| 1／`register` | human X-L1＋0.5×D8 L1 | EMA DINOv3原生register，8帧×4×1024 | 是 |
| 2／`dino_patch4` | 与1相同 | EMA DINOv3 patch，每帧2×2池化，8帧×4×1024 | 是 |
| 3／`vae_patch4` | 与1相同 | 冻结的预训练Wan VAE patch，每帧2×2池化，8帧×4×48 | 是 |
| 4／`human_only` | 仅human X-L1 | 不构造未来分支或Teacher | 否 |
| 5／`human_diverse8` | 在4上只加0.5×D8 L1 | 不构造未来分支或Teacher | 否 |

五组的Action均关闭DiT RoPE，并使用可学习的 `[8,256]` Action PE。1/2/3的未来token只使用现有两张表：`future_time_embedding [8,256]` 与 `register_slot_embedding [4,256]`；未来token同样不使用RoPE。DINOv3视觉自身的二维RoPE、diffusion时间编码及AdaLN保留。

1/2/3的序列均为`[Action8 | Future32]`，A不能读取未来token，未来token可读A；每条候选独立。4/5的序列只有8个Action token，使用原DrivoR轨迹Scorer。4与5的网络和相同seed下的初始权重、同噪声预测逐位一致；5只增加D8目标读取与辅助loss。

原无Register入口以前不支持关闭RoPE/可学习PE，本次已补齐 `action_dit.rope_mode=none`、`action_dit.action_pe=learned`，保证4/5不会退回原先的RoPE路径。旧配置默认行为、state-dict键、初始化随机数、默认前后向结果保持兼容。

## 训练与加速设置

- 当前前视图1152×672；DINOv3 ViT-L预训练基座冻结、Q/V LoRA rank32训练；3024个原生patch作为视觉条件，Scorer宽度256。
- 原Action-DiT随机初始化，`pretrained_path=null`；无阶段初始化checkpoint。默认从头训练，不自动接续其他实验。
- **关闭DiT梯度重算**，视觉骨干保留自己的梯度重算；**启用采样内部的GPU Scene K/V缓存**，每个场景重新构造缓存。
- 1/2/3的**Teacher batch统一为32**，使用共享D8未来RGB缓存与human未来RGB缓存；缓存保存像素，DINO未来特征仍由当前EMA编码。3的Wan VAE永久冻结，不使用DINO EMA作为目标。
- joint验证使用现有加速路径，跳过未用于规划验证的未来RGB目标构造，保留64候选及真实Oracle诊断。
- BF16训练、fused AdamW，global batch64时峰值学习率2e-4；预热＋cosine按实际85,109个训练场景计算，25轮33,250步。
- 轨迹human X-L1：物理坐标、best-of-64。D8：每条有效GT独立选最近候选，允许多个GT共享候选；覆盖项按有效GT平均、权重0.5。保留human监督，不改为只训D8。
- 1/2/3的未来loss沿用A28：与轨迹GT使用相同匹配索引，X→v MSE、sigma下界0.1、原时间权重、总权重1。VAE目标为原生48维latent，相关输入/输出及Scorer投影宽度自动适配。
- 未来帧维持384×384、+0.5…4.0s共8帧。VAE使用Wan2.2 TI2V-5B发布的预训练VAE，各帧独立编码后池化，不压缩8个监督时间位置。
- 每轮FP32 val，结束后独立FP32 navtest。最终测试入口显式固定seed2，不受训练seed覆盖；逐场景协议为 `(2 + int(scene_token,16)) mod 2**64`，与GPU rank无关。

## 补充对照：原A28预训练＋无RoPE＋Action学习PE

2026-11-02新增配置 `navtrain_a28_learned_pe_no_rope`。**保留原A28的Action-DiT预训练权重**，未来仍为DINOv3 EMA原生Register；训练数据为完整navtrain的85,109场景、独立val 18,179场景。

| 设置 | 本实验 |
| --- | --- |
| Action-DiT | 原结构256宽、30层、FFN1024、24×128 attention；加载原A28 FastWAM预训练 |
| 位置编码 | Action和Register均关闭DiT RoPE；Action为可学习8×256 PE；Register保留8×256帧embedding和4×256槽位embedding |
| 时间与视觉编码 | diffusion时间编码、AdaLN、当前DINOv3自身二维RoPE保留 |
| 当前视觉与未来目标 | 当前DINOv3-L＋QV LoRA32；未来384×384、8帧×4×1024原生Register、EMA decay0.999 |
| 监督与Scorer | H物理X-L1＋0.5×D8 L1＋未来vMSE；预测未来继续进入融合Scorer |
| 训练 | 全量85,109场景，25轮33,250步，8机×8卡，global batch64，默认训练seed2 |
| 加速 | DiT关闭梯度重算，Teacher batch32，human未来RGB缓存，推理K/V缓存 |
| 最终测试 | 第25轮last.ckpt，逐场景base seed2、FP32，与rank无关 |
| 执行状态 | 2026-11-02已按用户新指令续接到`dlcrd7vgruhrjp07`；当前DINOv3冻结组训练及最终测试全部完成后自动启动 |

本次续接RunID：`navtrain_a28_learned_pe_no_rope_seed2_20261102_151716`。八个节点均已核对到同一个后继命令，当前64个训练进程保持不变；新实验结束后仍保留24小时。[续接核验记录](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_a28_position/chain_20261102_151716/verification.json)。

配置继承已完成的A31，只恢复`action_dit.pretrained_path`，其它模型和训练参数一致。因此新结果可以和A31的93.4454直接对比DiT预训练初始化；与原A28的94.2847比较时还要保留加速执行设置、调度与D8 fallback的历史差异，不能称为跨时间完全相同执行条件的纯RoPE消融。此前半量的同类预训练无RoPE实验为93.3307，不能替代本次全量结果。

[Agent配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_navtrain_a28_learned_pe_no_rope.yaml) · [训练配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/navtrain_a28_learned_pe_no_rope.yaml)。

训练后自动固定seed测试，在DLC每个节点执行同一命令：

```bash
DRIVOR_RUN_ID=navtrain_a28_learned_pe_no_rope_seed2_run1 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_navtrain_a28_learned_pe_no_rope_train_eval.sh
```

只训练使用同名`_training.sh`；单独测试使用：

```bash
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/evaluation/run_drivor_navtrain_a28_learned_pe_no_rope_evaluation.sh /absolute/path/to/last.ckpt
```

训练输出在`DrivoR/exp/navtrain_a28_position/ke/training_drivoR_navtrain_a28_learned_pe_no_rope/<RunID>/`，最终测试在同根目录的`eval_navtest_drivoR_navtrain_a28_learned_pe_no_rope/<RunID>/`。训练入口固定加载原A28预训练文件，不能沿用随机版入口中强制`pretrained_path=null`的逻辑；测试时完整恢复已训练checkpoint，故不重复加载最初的预训练文件。

验证完成：32项配置、启动链及自动测试seed检查通过；在CPU实际加载原A28的816个兼容预训练张量，确认Action学习PE为8×256、Register帧/槽位PE保留且DiT RoPE关闭。正式训练和测试入口的配置解析已核对，测试固定seed2、FP32；配置查询使用已有A31权重路径作占位检查，没有执行本实验训练或NAVSIM测试。[验证记录](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/navtrain_a28_pe_setup_20261102/validation.json)。

## 训练后自动测试：五条命令

在DLC中配置PyTorch分布式任务，**8节点×每节点8卡**。每个实验分别提交一条命令，平台提供节点地址和rank。以下使用实验编号；也可以将编号替换为表中的入口参数。

```bash
# 1：A28随机初始化，关闭RoPE，Action可学习PE，原生DINO register
DRIVOR_RUN_ID=navtrain_random_pe_register_seed2_run1 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_navtrain_random_pe_train_eval.sh 1

# 2：在1上，将未来目标换为每帧4个DINOv3 pooled patch
DRIVOR_RUN_ID=navtrain_random_pe_dino_patch4_seed2_run1 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_navtrain_random_pe_train_eval.sh 2

# 3：在1上，将未来目标换为每帧4个预训练Wan VAE pooled patch
DRIVOR_RUN_ID=navtrain_random_pe_vae_patch4_seed2_run1 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_navtrain_random_pe_train_eval.sh 3

# 4：仅human，无未来分支，Scorer不接收register
DRIVOR_RUN_ID=navtrain_random_pe_human_only_seed2_run1 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_navtrain_random_pe_train_eval.sh 4

# 5：在4上只增加D8多轨迹监督
DRIVOR_RUN_ID=navtrain_random_pe_human_diverse8_seed2_run1 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_navtrain_random_pe_train_eval.sh 5
```

重跑同一实验时更换`DRIVOR_RUN_ID`。默认只由node0在训练完成后启动8卡navtest，其他节点结束各自训练进程；不会自动续接到这五组中的下一组。

只训练、查询配置或单独测试已有权重：

```bash
# 只训练：用1..5选择实验
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_navtrain_random_pe_training.sh 1

# 仅解析配置，不启动训练或测试
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_navtrain_random_pe_train_eval.sh 1 --cfg job --package agent --resolve

# 使用同编号的模型配置恢复权重；此入口也固定seed2、FP32
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/evaluation/run_drivor_navtrain_random_pe_evaluation.sh 1 /absolute/path/to/last.ckpt
```

## 配置文件与输出

| 编号 | 模型配置 | 训练配置 |
| --- | --- | --- |
| 1 | [register](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_navtrain_random_pe_register.yaml) | [navtrain register](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/navtrain_random_pe_register.yaml) |
| 2 | [DINO patch4](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_navtrain_random_pe_dino_patch4.yaml) | [navtrain DINO patch4](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/navtrain_random_pe_dino_patch4.yaml) |
| 3 | [VAE patch4](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_navtrain_random_pe_vae_patch4.yaml) | [navtrain VAE patch4](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/navtrain_random_pe_vae_patch4.yaml) |
| 4 | [human only](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_navtrain_random_pe_human_only.yaml) | [navtrain human only](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/navtrain_random_pe_human_only.yaml) |
| 5 | [human＋D8](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_navtrain_random_pe_human_diverse8.yaml) | [navtrain human＋D8](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/navtrain_random_pe_human_diverse8.yaml) |

共享训练设置在[navtrain_random_pe_defaults.yaml](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/navtrain_random_pe_defaults.yaml)。输出统一位于：

```text
/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/
  training_drivoR_navtrain_random_pe_<variant>/<RunID>/
  eval_navtest_drivoR_navtrain_random_pe_<variant>/<RunID>/
```

用`DRIVOR_NAVTRAIN_RANDOM_PE_OUTPUT_ROOT`覆盖输出根目录。训练cache默认使用`data/metric_cache_navtrain`，测试使用`data/metric_cache_navtest`；future RGB复用既有`DrivoR/exp/world4scorer_data/frames_diverse8`，没有继承半量token筛选或合并val的训练入口。

## 验证

配置/启动、位置编码、checkpoint兼容性与既有相关逻辑的329项回归通过；启动参数随后经过48项针对性复测。额外对真实训练/评测入口进行配置解析，检查5组的模型、scope、加速选项、精度和最终seed。

五组都在本地A100完成实际hidden256、30层、64候选、3024个Scene token、BF16前向／反向和fused AdamW一步更新。含未来的三组使用真实预训练DINO或Wan VAE，Teacher batch=32；验证用的是合成图像和目标，只证明执行、形状、梯度、PE更新与显存占用，**不是新的NAVSIM成绩，也不是完整DDP训练或端到端吞吐测试**。

| 组 | 未来输出形状 | 单卡测试峰值allocated / reserved |
| --- | --- | --- |
| 1 | `[1,64,8,4,1024]` | 18.40 / 18.95 GiB |
| 2 | `[1,64,8,4,1024]` | 18.38 / 18.87 GiB |
| 3 | `[1,64,8,4,48]` | 19.67 / 20.20 GiB |
| 4 | 无未来输出 | 8.53 / 8.79 GiB |
| 5 | 无未来输出 | 8.53 / 8.79 GiB |

[验证目录](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/navtrain_random_pe_setup_20261101)包含测试日志、解析后的配置、完整尺寸GPU记录和改动前备份。
