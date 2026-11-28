# 以改动 17 为新 baseline 的半量消融

全量navtrain / trainval扩展见 [DRIVOR_METHOD17_FULL_DATA.md](DRIVOR_METHOD17_FULL_DATA.md)，输出独立放在 `exp/method17_full_data/`。

2026-10-29 起，以历史改动 17 `a28_dit1024_24l_random_register_rope_reset` 作为最终方法的 baseline。新实验全部使用加速后的共用训练、推理实现，数据仍为 `navtrain_half` 的 42,555 个场景。历史改动 17 的 FP32 navtest PDMS 为 **93.7520**；本次重跑的分数必须独立测量，用于检查加速后的最终性能。

截至2026-10-31 10:20：本系列完成**7/13组FP32 navtest**；DINO patch4为**93.7725**，较加速baseline高0.2505。完整配置、分项和比较见[改动17半量表](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/method17_half_ablations/ke/EXPERIMENT_RESULTS_SUMMARY.md)。

## 实验与改动

| 实验 | 相对新 baseline 的改动 | self-attention | 状态 |
|---|---|---|---|
| **`method17_future576x336`** | **仅未来帧384×384→576×336，使用对应尺寸RGB缓存；仍取每帧4个原生register** | 沿用 baseline | **已完成，FP32 navtest 93.2542；原容器已续全量navtrain** |
| `method17_baseline` | 重跑历史改动17，只启用共用加速 | `[A8,R32]`；A 读 A，R 读 A＋R | 25轮完成，FP32 navtest **93.5220**；已续DINO patch4 |
| `method17_register_first` | 只交换顺序为 `[R32,A8]` | A 读 A，R 读 A＋R | 25轮完成，FP32 navtest **93.6261**；已续单human、无register |
| `method17_bidirectional` | 只把 mask 改成双向；保留 `[A8,R32]` | A、R 互相可读，组内全可见 | 25轮完成，FP32 navtest **93.5957**；已续单human＋register融合Scorer |
| `method17_dit384_12l_random` | DiT换为S尺寸：384宽、12层、6×64 heads、FFN1536；随机初始化 | 沿用 baseline | 25轮完成，FP32 navtest **93.1684**；已续VAE patch4 |
| `method17_dit768_12l_random` | DiT换为B尺寸：768宽、12层、12×64 heads、FFN3072；随机初始化 | 沿用 baseline | 25轮完成，FP32 navtest **93.2220**；已续仅human未来消融 |
| `method17_dino_patch4` | 未来帧保持384×384；EMA DINOv3 patch池化为每帧4×1024目标 | 沿用 baseline | 25轮完成，FP32 navtest **93.7725**；已续Register X-L1 |
| `method17_vae_patch4` | 未来帧保持384×384；每帧独立过冻结Wan2.2 VAE，池化为4×48目标 | 沿用 baseline | `dlcsbo8i3ld3ajoc`：18/25轮，400/665 batch；训练中 |

每个消融直接继承 `drivoR_half_method17_baseline`，互不叠加。Register 前置在架构上对应历史改动 18，本次是使用同一加速配置的新一次训练。

S/B尺寸实验仅覆盖DiT的hidden、FFN、heads和层数；`pretrained_path=null`。实际含register输入/输出分支的DiT参数分别为 **30,552,835（S）**、**119,792,131（B）**，L baseline为413,522,947。这里的S/B指DiT规模；当前及EMA未来视觉编码器仍为DINOv3 ViT-L，register目标仍为32×1024。两版保留 `[A8,R32]`，Action RoPE为0～7、Register RoPE独立为0～31，R读A、A不读R；未来图仍384×384。它们直接基于改动17加速版，不叠加Register前置、双向attention或576×336实验。

`method17_future576x336` 是纯未来分辨率对照：宽576=1152/2，高336=672/2，均为16的倍数；当前图像1152×672保持不变。未来DINO内部patch网格为宽36×高21，共756个，但监督读取的是其**原生4个storage/register tokens**，每帧仍为 `[4,1024]`。没有patch池化，不切换VAE。每个proposal仍预测8帧共32个register；轨迹GT、loss、匹配、EMA、Scorer及全部加速设置均与加速baseline相同。

2026-10-30重新启用第3、4组时，未来尺寸统一保持baseline的384×384，仅替换未来目标类型。此前576×336配置是未运行的旧草稿；当前两个patch4实验均基于L尺寸改动17。

## baseline 保留的设置

- DiT 随机初始化：hidden 1024，24 层，16 heads × 64，FFN 4096；含 register 分支的 DiT 为 413,522,947 参数。新 baseline 不加载历史改动 17 的训练权重。
- 当前帧仅前视：DINOv3 ViT-L，图像宽×高为 **1152×672**；冻结原生权重，训练 Q/V LoRA，rank 32；不加 scene query。3024 个原生 patch 经原 projection 给 DiT 和 Scorer 作视觉 K/V。
- 64 组候选；每组 8 个 action token、32 个 register token。Action RoPE 为 0～7，Register RoPE 独立为 0～31；Register 的帧 embedding 和槽位 embedding 保留。交换顺序不改变各自 RoPE 的位置编号。不同 proposal 之间不做 self-attention。
- human GT＋最多 8 个有效 diverse8 GT；轨迹 loss 为物理坐标 `L1(human) + 0.5 × L1 coverage(diverse8)`，每个 GT 独立找最近 proposal，允许多个 GT 选中同一个 proposal。没有旧 M4 GT，也没有长 GT。
- 未来目标来自对应轨迹的 +0.5～+4.0 秒 8 帧。每个 GT 用它轨迹选中的同一 proposal 的 registers 做对齐。Register 的 loss 为 X-prediction 转 v MSE，保留 sigma 下界 0.1，按有效帧、有效 GT 求平均。
- 加噪输入仍全部锚定原 human GT 和 human 未来目标，64 组独立噪声；t 采样保持原规则。训练只调用一次 DiT；推理仍为 10 步 Euler。
- 未来 DINO 教师跟随当前 LoRA 的有效权重做 EMA，decay 0.999；目标侧不反传。Scorer 沿用轨迹＋register 融合，二者输入都 detach，视觉 K/V 保持原梯度路径。
- 默认 8 机×8 卡，每卡 batch 1，累积 1，总 batch 64，seed 2，25 epoch。每轮保存 checkpoint、做 FP32 val，保留全部 64 条候选的评分诊断；训练后做 FP32 navtest。

## 未来帧尺寸与实测网格

旧改动 17 的训练快照中，`agent.config.image_size=[1152,672]`，而 `agent.config.future_register.image_size=[384,384]`。未来尺寸是旧目标分支的独立 resize 设置，不是本次加速改出来的，也不是编码器必须使用方图。Human 未来图在 `_human_future_targets` 中用 PIL bicubic 直接 resize；diverse8 在抽帧时按相同尺寸写入缓存，读取时校验几何尺寸。宽图直接 resize 成方图会改变纵横比例。

原始文件抽查：5 张不同场景的 NAVSIM 前视 JPEG 均为 **1920×1080**；3 个 diverse8 Cosmos `future.mp4` 均为 **832×464、10 fps、41 帧**。所以 human 未来图和生成未来图在目标分支分别经过 `1920×1080→384×384`、`832×464→384×384`。384 是旧实现的计算预算默认值，没有专门的分辨率消融证明它优于保留原比例；若按 Cosmos 原生 832×464 编码，DINOv3 和 Wan2.2 VAE 的空间网格按 stride 16 均为宽 52×高 29，共 1508 个位置。原文件尺寸证据：`artifacts/method17_ablations_20261029_205708/native_image_shapes.json`。

本地已用真实预训练权重、单张合成图完成 shape 检查；这些是张量尺寸，**不是 NAVSIM 性能测试**。

| 输入 | 图像宽×高 | 特征网格宽×高 | 空间位置数 | 通道数 | 若池化为 2×2 |
|---|---|---|---:|---:|---|
| 当前前视 DINOv3-L | 1152×672 | 72×42 | 3024 | 1024 | 当前分支不做此池化 |
| 当前优先：未来DINO原生register | 576×336 | 36×21 | 756 | 1024 | **不池化；读4个原生register，8帧共32个** |
| 原未来 DINOv3-L（尺寸核对） | 384×384 | 24×24 | 576 | 1024 | 每帧 `[4,1024]`，8 帧 `[32,1024]` |
| 原未来 Wan2.2 VAE（尺寸核对） | 384×384 | 24×24 | 576 | 48 | 每帧 `[4,48]`，8 帧 `[32,48]` |
| 第3组未来 DINOv3-L | 384×384 | 24×24 | 576 | 1024 | 每帧 `[4,1024]`，8 帧 `[32,1024]` |
| 第4组未来 Wan2.2 VAE | 384×384 | 24×24 | 576 | 48 | 每帧 `[4,48]`，8 帧 `[32,48]` |

VAE使用现有 `Wan2.2-TI2V-5B/Wan2.2_VAE.pth`，384×384单帧作为长度1的视频编码，latent为 `[B,48,1,24,24]`，随后直接做空间池化。DINO原生register是另外4个全局存储token；新DINO patch4读取原生patch并做2×2池化。两组使用 `adaptive_avg_pool2d(...,(2,2))`，24×24网格分成4个12×12区域。

baseline、第1/2组以及当前启用的第3/4组均保持384×384未来帧；独立分辨率对照 `method17_future576x336` 使用576×336。当前帧均为1152×672、3024个视觉K/V tokens。

576×336的RGB缓存目录为 `DrivoR/exp/world4scorer_data/frames_diverse8_576x336`，当前原生register实验直接使用它。缓存只有像素，不绑定DINO/VAE目标类型；从原视频直接抽取语义帧5、10、…、40并缩放，不通过旧384×384缓存放大。Human未来RGB也由原始相机图直接resize，使用独立的576×336无损缓存。新的D8缓存按需建立，首次训练含抽帧开销；完整数据缓存尚未预热，本地已验证一个真实场景。GT槽位、时间定义和无效mask保持原规则。

## 加速设置及对照

与历史改动 17 的实际 agent 配置逐项对比，新 baseline 只有以下四项配置差异：

| 配置 | 历史改动 17 | 新 baseline |
|---|---|---|
| `action_dit.gradient_checkpointing` | true | false |
| `action_dit.inference_kv_cache` | 无 | true |
| `future_register.teacher_batch_size` | 4 | 32 |
| `future_register.human_image_cache_root` | 无 | auto，共用无损 RGB 缓存 |

此外读取更新后的共用代码：joint 验证不构造未来 RGB 训练 targets，仍计算原来的 val PDMS 及全部 64 条候选诊断。K/V 缓存只在一次推理中驻留 GPU，不存盘、不跨样本。详细实现见 [DRIVOR_DIT_SPEED.md](DRIVOR_DIT_SPEED.md)。完整训练结果已得到：93.7520→93.5220，本次加速重跑低0.2300点。单次运行尚不能判定稳定影响，定向数值检查不能替代这个完整训练结果。

## 启动命令

**当前优先：只改变未来分辨率，半量训练后自动FP32 navtest。**默认8机×8卡、总batch64、25轮，每轮保存checkpoint并测FP32 val，保留全部64条候选评分诊断。当前这组已经完成，下面保留独立复现实验的入口。

```bash
cd /cpfs29jb/data/zhaozc/project/drive_future
bash DrivoR/scripts/training/run_drivor_half_method17_future576x336_train_eval.sh
```

对应的训练和测试目录：

```text
DrivoR/exp/method17_half_ablations/ke/training_drivoR_half_method17_future576x336/<RunID>/
DrivoR/exp/method17_half_ablations/ke/eval_navtest_drivoR_half_method17_future576x336/<RunID>/
```

之前准备的三个独立对照入口如下；DLC自动提供分布式环境变量，沿用现有脚本解析。

```bash
cd /cpfs29jb/data/zhaozc/project/drive_future

# 重跑改动 17：加速版 baseline，训练后自动 FP32 navtest
bash DrivoR/scripts/training/run_drivor_half_method17_baseline_train_eval.sh

# 第 1 组：Register 放前，仍只有 R 能读 A
bash DrivoR/scripts/training/run_drivor_half_method17_register_first_train_eval.sh

# 第 2 组：保留 Action 在前，self-attention 改成双向
bash DrivoR/scripts/training/run_drivor_half_method17_bidirectional_train_eval.sh
```

新增S/B尺寸对照，同样使用半量42,555个场景、25轮训练，并自动进行FP32 navtest：

```bash
cd /cpfs29jb/data/zhaozc/project/drive_future

# S尺寸：384宽、12层、6 heads、FFN1536，随机初始化
bash DrivoR/scripts/training/run_drivor_half_method17_dit384_12l_random_train_eval.sh

# B尺寸：768宽、12层、12 heads、FFN3072，随机初始化
bash DrivoR/scripts/training/run_drivor_half_method17_dit768_12l_random_train_eval.sh
```

| 版本 | Agent配置 | 训练配置 |
|---|---|---|
| S | [drivoR_half_method17_dit384_12l_random.yaml](../navsim/planning/script/config/common/agent/drivoR_half_method17_dit384_12l_random.yaml) | [half_method17_dit384_12l_random.yaml](../navsim/planning/script/config/training/half_method17_dit384_12l_random.yaml) |
| B | [drivoR_half_method17_dit768_12l_random.yaml](../navsim/planning/script/config/common/agent/drivoR_half_method17_dit768_12l_random.yaml) | [half_method17_dit768_12l_random.yaml](../navsim/planning/script/config/training/half_method17_dit768_12l_random.yaml) |

S/B本地验证：两个Hydra配置及六个训练/联跑/评测入口检查通过；实际S/B尺寸下，以64候选、3024个视觉K/V token完成BF16前向与反向，单向梯度隔离、候选隔离和FP32推理K/V缓存一致性均通过。这是定向smoke，不含NAVSIM性能指标。[验证记录](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/method17_half_ablations/validation_sb_20261030_143130/smoke_dit.json)。

仅训练时，使用同名 `_training.sh`；也可提前 `export DRIVOR_RUN_ID=...` 指定新 RunID。训练与测试目录分别为：

```text
DrivoR/exp/method17_half_ablations/ke/training_drivoR_half_<variant>/<RunID>/
DrivoR/exp/method17_half_ablations/ke/eval_navtest_drivoR_half_<variant>/<RunID>/
```

配置入口为 `navsim/planning/script/config/training/half_method17_*.yaml`；agent 配置为 `navsim/planning/script/config/common/agent/drivoR_half_method17_*.yaml`。新系列不会复用历史改动 17/18 的输出目录和默认 RunID。

本地验证：3 个新 Hydra 配置、9 个训练/联跑/测试入口 dry-run，通过输出目录、半量 split、分布式参数与 FP32 测试设置检查；单向/双向梯度、proposal 隔离、RoPE、推理 K/V 缓存及完整 val 评分共 28 项定向测试通过。证据位于 `artifacts/method17_ablations_20261029_205708/`。

此前576×336草稿的验证记录（与本次384×384验证分开）：5个配置、15个训练/联跑/测试入口均通过检查。一个真实场景的human＋8条D8轨迹未来RGB完成576×336抽帧、槽位/时刻核对和缓存复读；两组均用完整1024维24层DiT、64 proposals、真实DINO/VAE权重完成一次前向、反向、AdamW更新和10步FP32无GT推理。检查到输出分别为 `[1,64,8,4,1024]`、`[1,64,8,4,48]`，Scorer不向轨迹/Register生成器回传；DINO教师更新一次EMA，VAE保持冻结。此检查使用合成当前图及评分标签，没有产生NAVSIM指标。证据位于 `artifacts/method17_patch4_20261029_212148/`。

当前分辨率对照另完成独立smoke：真实576×336未来RGB输入，完整24层1024维DiT、64 proposals，一次训练前向/反向/AdamW/EMA更新和10步FP32无GT推理通过。对齐目标与教师 `x_storage_tokens` 逐值相同，确认没有换成池化patch。生成register形状仍为 `[1,64,8,4,1024]`，DiT参数仍为413,522,947；Scorer梯度截断保持。当前图和评分标签为合成输入，不代表NAVSIM性能。证据位于 `artifacts/method17_future576x336_20261029_213141/`。

2026-10-30 13:31结果同步：未来576×336的配置、分项、checkpoint及诊断已汇总到[Method17结果表](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/method17_half_ablations/ke/EXPERIMENT_RESULTS_SUMMARY.md)。同加速384×384对照现已完成；576×336相对它低0.2678点，完整比较已更新。

2026-10-30 14:58：S/B两组已分别新提交到DLC，当前等待资源。[任务与输出记录](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/method17_half_ablations/dlc_submission_sb_20261030_145736/README.md)。

2026-10-30：DINO/VAE patch4按384×384重新完成两份配置、六个入口和两次完整单步模型smoke，已分别挂接到`dlcqj93bfsea2kzc`、`dlcsbo8i3ld3ajoc`。[当前配置与命令](DRIVOR_METHOD17_PATCH4.md)。

新增单human、human未来及分组加噪四组半量实验，已挂好续接，见[监督消融说明](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/DRIVOR_METHOD17_SUPERVISION_ABLATIONS.md)。

新增Register直接X-L1半量对照，排在`dlcslntvvurid4mv`的human-only未来实验之后，见[Register L1说明](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/DRIVOR_METHOD17_REGISTER_L1.md)。

2026-10-30 22:42：加速重跑与分辨率对照结果已补齐；详见[Method17结果及结论](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/method17_half_ablations/ke/EXPERIMENT_RESULTS_SUMMARY.md)。
