# Method17 L 与原始 Action-DiT：AdaLN、时间、编码及训练更新核查

**补充对照：原结构也有不加载DiT预训练的版本。** 与它比较时应移除“预训练vs随机”的解释。相同半量数据下，原结构随机版93.5916、随机L连续RoPE版93.4440、Method17加速93.5212；更直接的配置对照及新增权重验证见[两个随机DiT的比较](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/METHOD17_RANDOM_DIT_COMPARISON.md)。原结构随机版尚无本批85k补测结果，不能用预训练A28的扩数据增益替代。

本次对照此前的 **A28**、**Method17 半量加速 baseline** 和 **Method17 完整 navtrain**。依据包括三次运行保存的配置与完整训练 checkpoint、当前实际调用代码，以及 FastWAM 上游 Action-DiT/Wan block 源码。

**没有发现 L 版漏接 AdaLN、时间倍率错误、错误分头、Register mask 反向或时间参数没有训练的问题。** L 版也并非仅将原模型放大：注意力投影反而缩窄、初始化及 RoPE 改变，视觉仍经过256维瓶颈，未来分支的瓶颈则放宽。这些是确定存在的结构差异，但本次检查尚未证明哪一项造成 navtrain 扩数据后没有增益。

本次新增7项行为回归，与相关既有测试合计 **77 passed**；另外加载三份已训练权重进行 GPU 检查，并检查 checkpoint 中实际保存的 Adam 状态。没有修改生产模型或运行中的训练任务。

## 1. 检查对象与调用路径

三个实验都实例化 `DrivoRActionDiverseRegisterAgent → DrivoRActionDiverseRegisterModel`，训练均调用 [同一个 forward_train](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit_register/diverse_gt.py:34)，没有一个独立的“L版 forward”绕过原始条件化代码。

共同路径为：当前图像/ego → Scene/Ego 编码 → EMA 提取 human/D8 未来目标 → 采样 diffusion t → Action/Register 加噪 → ActionRegisterDiT → 轨迹/未来监督与 Scorer。推理共同调用 [sample_joint](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit_register/model.py:176)，从两组高斯噪声开始，使用10步 Euler。

| 项目 | 原始 A28 | Method17 L |
| --- | --- | --- |
| 残差宽度 | 256 | 1024 |
| 层数 | 30 | 24 |
| heads × head_dim | 24 × 128 | 16 × 64 |
| 每个 Q/K/V 的投影宽度 | **3072** | **1024** |
| FFN 隐藏宽度 | 1024 | 4096 |
| 联合 Action/Register DiT 参数 | 206,565,891 | 413,522,947 |
| DiT 初始化 | FastWAM 准备的预训练权重 | 随机初始化 |
| AdaLN | 每层6组条件化，作用于 SA/FFN | 相同 |
| 时间正弦编码宽度 | 256 | 256，随后映射到1024 |
| Action RoPE | 0…7 | 0…7 |
| Register RoPE | 8…39 | 0…31 |
| 当前视觉进入 DiT 前 | DINO1024 → 256 | DINO1024 → 256 → 1024 |
| Register 输入/输出瓶颈 | 1024 → 256 → 1024 | 1024 → 1024 → 1024 |
| Scorer 隐藏宽度 | 256 | 256 |

“L”指套用 ViT-L 的残差宽度/层数/头数，并不意味着每个模块都比 A28 更宽，或者使用了 ViT-L 的完整网络定义。

## 2. AdaLN 确实存在，并且在实际训练中更新

时间条件的实际计算为：

```text
time = Linear(SiLU(Linear(sinusoidal_256(t))))
condition = time + projected_ego
time_projection(condition) → 6 × hidden_dim
每层条件 = time_projection(condition) + block.modulation
```

随后六组分别用于 `shift_sa, scale_sa, gate_sa, shift_ff, scale_ff, gate_ff`。自注意力前是 `LN(x)×(1+scale_sa)+shift_sa`，其残差乘 `gate_sa`；FFN同理。[原始 block](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit/action_dit.py:115) 和 [联合 block](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit_register/dit.py:37) 使用相同计算。

L 的矩阵实际尺寸是 `time_embedding.0.weight=[1024,256]`、`time_embedding.2.weight=[1024,1024]`、`time_projection.1.weight=[6144,1024]`，24层各有 `[1,6,1024]` modulation。`freq_dim=256` 是输入频率编码宽度，不要求等于1024；这里有正确的线性映射，不存在维度不匹配后默默丢失时间编码的问题。

做了三层核验：

1. **权重存在且严格加载。** 三份 generator checkpoint 全部 `strict=True` 通过；没有缺失时间层、额外未加载权重或尺寸不匹配。
2. **计算路径活跃。** 固定输入，仅将 t 从500改为700，A/R输出都变化；BF16前后向里，时间MLP、时间投影、全部24层 modulation，以及 L 新增 Scene/Ego 投影都有有限且非零梯度。另有回归逐组检查六个调制输出通道，避免只用总梯度掩盖某组未使用。
3. **实际 optimizer 确实更新过。** 将完整可训练参数顺序与 checkpoint 的 Adam 参数组及每个状态张量尺寸核对，A28为1040个参数张量、L为882个，全部匹配。完整 L 的时间 MLP、时间投影和24层 modulation 的 Adam step 都为 **33,250**，二阶矩非零；半量为16,625。它们不是“本地测试才有梯度、真正训练时漏进 optimizer”。

| 已训练权重 | t=500→700 的 Action 相对L2变化 | Register 相对L2变化 |
| --- | ---: | ---: |
| A28 navtrain | 2.94% | 9.13% |
| Method17 半量 | 7.29% | 12.55% |
| Method17 navtrain | 13.87% | 15.20% |

这里使用固定的合成 latent，特意只改变条件 t，用于证明条件路径生效；它不是分数评测，也不能根据这些百分比断言哪个模型更好或为何退化。

### 输出 head 为什么看不到 AdaLN

FastWAM 文件确实定义了带归一化与调制的 `ActionHead`，但 [实际构造器](/cpfs29jb/data/zhaozc/project/FastWam_re/src/fastwam/models/wan22/action_dit.py:98) 用的是 `self.head = nn.Linear(hidden_dim, action_dim)`，`post_dit` 直接调用这个 Linear。DrivoR 的原始 A28 和 L 均沿用它。

因此：**block 内有 AdaLN，最终 head 没有额外 AdaLN；两种主干都一样。** Cross-attention 同样沿用 `LN → cross-attention → residual`，不单独增加时间 gate。与标准 DiT 的 adaLN-Zero 初始化或带调制的最终 head 不同，不等于 L 实现时漏加了原 A28 的模块。随机 L 使用既有 Linear 默认初始化与 `randn/sqrt(hidden)` 层调制；是否换初始化属于新实验，不能称为已经定位的 bug 修复。

## 3. diffusion 时间采样、单位与加噪一致

两者共用 [ContinuousFlowSchedule](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit/flow.py:22)：

```text
u ~ Uniform(0,1)
sigma = 5u / (1+4u)
t = 1000 × sigma
x_sigma = (1−sigma) × x_clean + sigma × noise
```

- 每场景采一个 t，在64个候选间共享；候选各自的 Action/Register 高斯噪声独立。这样同场景 best-of-K 比较同一个噪声难度。
- 时间是连续FP32数，正弦编码读取 **0…1000范围的 t**；没有把 sigma=0…1直接当 t，也没有把 t 乘两遍1000或在编码前取整。
- `joint` 路径中 A/R 使用同一个 t；只有单独的 `future_only` 阶段会把 Action 条件改成0，本次三组配置均不走该阶段。
- 加噪轨迹都锚定 human GT；Register都锚定human未来。D8参与输出监督，baseline不会改用分组GT加噪。
- 轨迹归一化、反归一化常数完全相同，没有L专属的坐标尺度或heading编码。
- A28和Method17的轨迹目标都是物理坐标 `human X-L1 + 0.5×D8 L1 coverage`，没有额外时间权重；未来目标都用带 `sigma_min=0.1` 与时间权重的 X→v MSE。不能把早期其他A系列的vMSE轨迹目标误当成本次A28的设置。

在GPU上用相同seed采100,000个场景，与独立加载的FastWAM原始scheduler比较：**采样t逐位相同**；正弦编码逐位相同。训练权重公式只有不同FP32运算顺序造成的最大 `9.54e-7` 差异，A28与L之间连这项差异也没有，因为它们调用同一个本地函数。

采样得到的 sigma 均值约0.7478、中位数约0.8336；这符合 shift=5偏向高噪声的定义，不是L漏掉了低噪声采样。

### 推理时间表也没有被L版替换

10步的 t 为：

```text
1000, 978.261, 952.381, 921.053, 882.353,
833.333, 769.231, 681.818, 555.556, 357.143
```

之后最后一步到0。此表及Euler增量与FastWAM参考实现逐位一致。推理用真实sigma算 `(current−pred_x)/sigma`，不套用训练loss的0.1下界；最后一步返回 `pred_x` 与Euler代数一致。

**同样的10步是否足够适配L版，是可检验的采样质量问题，不是已发现的实现不一致。** 最后一步从sigma≈0.357到0，因此可用既有checkpoint在固定seed的val上比较10/20/30步；当前没有该对照的性能结果。

## 4. 位置编码与分头没有漏接，但有明确的设计变化

应区分三种“时间”：diffusion噪声时间t、轨迹的8个未来pose位置、Register的8帧×4个slot。代码没有将它们混用：

- diffusion t进时间MLP和AdaLN。
- Action 的8个位置用1D RoPE，原A28和L均为0…7，没有额外可学习Action PE。
- Register均保留8个可学习frame embedding及4个slot embedding，L中宽度随主干正确变为1024；梯度检查及checkpoint都确认存在。
- A28的Register旋转位置是8…39；Method17明确改为0…31。这会改变R读取A时的相对相位。当前每帧四个slot是四个不同RoPE位置，并非四个slot共享帧相位；这正是现有Method17配置的含义，不能混同另一种帧对齐RoPE设计。
- L的head_dim从128改为64，RoPE频率网格随之正确改变。attention使用SDPA的head_dim缩放，没有沿用硬编码的旧128维缩放。
- Q/K先按完整attention通道做RMSNorm，再按 `(token, head, channel)` reshape并transpose。不存在直接 `view(B,H,L,D)` 打乱token的问题。
- Scene作为各层cross-attention的K/V，两者都没有再对它施加Action的1D RoPE。视觉自己的DINOv3二维RoPE仍在视觉骨干内部；DINO保持eval以关闭其预训练随机位置缩放，LoRA仍可训练。

## 5. 用原始计算和上游源码核对联合路径

加载同一份权重，将联合模型的Action输出，与不带Register的裸 `ActionDiT.forward` 比较。输入使用**实际生产尺寸**：64候选、8个Action、32个Register、3024个Scene token；各主干使用完整30/24层。

| 权重 | 联合路径与裸Action路径相对L2差异 |
| --- | ---: |
| A28 navtrain | 2.96e-7 |
| Method17 半量 | 3.98e-7 |
| Method17 navtrain | 4.07e-7 |

差异是不同attention长度的浮点累加量级，支持联合封装没有漏掉原始Action的AdaLN、输入编码或输出head。另取每个已训练主干的首层、中层、末层，对照**直接从FastWAM源文件加载的DiTBlock**，使用同权重、mask、RoPE和逐token调制；9个对照最大相对L2差异为1.89e-7。

三份权重中，Register输入加100不会改变Action输出；`dAction/dRegister输入`为全零，`dRegister/dAction输入`非零。mask的SDPA布尔语义、candidate隔离和输出切片也由相关回归覆盖。缓存只作用于no-grad推理里的局部Scene K/V，训练不会用它绕过时间调制；既有缓存及梯度检查一并通过。

## 6. 真正值得隔离的结构差异

**第一，L的扩大不是单调扩大所有容量。** 残差/FFN变宽，但每个Q/K/V从3072缩到1024、层数从30减到24，且预训练变成随机。总参数翻倍不能推导它应按A28的规律获得同样的数据增益。

**第二，视觉仍有256维线性瓶颈。** L在DINO1024→256的neck之后又接256→1024，两层之间没有新非线性；两层合成映射的秩最多256。L扩大主干并未直接获得1024维视觉信息，Scorer也仍为256维。这是源码确认的结构，不是实测的失败原因。

**第三，未来输入/输出瓶颈变宽。** A28的Register经过1024→256→1024，L则是1024→1024→1024。未来噪声重建、对Action的依赖，以及Scorer使用未来特征的方式都可能改变；当前不能以维度变化直接证明“未来分支走捷径”，需要真实场景的条件依赖和候选排序对照。

**第四，条件分布改变而训练配方未专门重调。** 两者沿用相同学习率、监督权重和10步推理，但初始化、Scene/Ego投影及RoPE不同。可以按固定seed的val，先检验现有checkpoint的采样步数，再隔离视觉瓶颈与未来特征融合，而不是把额外模块直接当作修复加入现有baseline。

与[数据规模专项分析](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/METHOD17_NAVTRAIN_SCALING_AUDIT.md)合看：Method17扩数据后的EP提高、安全项下降；历史val候选均分提高而选择收益基本停滞。当前代码证据更适合继续调查这些行为与结构交互，**不足以宣称已找到了性能原因，也没有支持“漏AdaLN或time写错”的证据**。

## 证据与验证范围

- [完整已训练权重GPU探针、源码SHA256及快照](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_architecture_audit_20261031/probe_results.json)
- [可复现GPU探针脚本](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_architecture_audit_20261031/probe.py)
- [实际checkpoint的Adam状态核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_architecture_audit_20261031/optimizer_results.json)
- [Adam状态核验脚本](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_architecture_audit_20261031/optimizer_audit.py)
- [新增7项条件化行为回归](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/tests/test_action_dit_conditioning.py)
- [77项测试日志](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_architecture_audit_20261031/tests.log)

GPU探针使用A100、生产PyTorch 2.7.1+cu128。全尺寸前向对照为FP32；时间/ego敏感度、上游单层对照和梯度探针缩小为4候选/128 Scene token，但保留实际隐藏宽度、头数及完整层数；梯度探针使用BF16。所有输入latent均为合成，只检查函数及梯度，**没有产生新的NAVSIM分数**。

配置及checkpoint可以证明当时保存的网络形状、参数和训练更新；当前源码与新增快照不能反向证明每次历史运行的所有源码完全相同。本结论限定在已检查的实际权重、保存配置与当前执行路径。
