# Method17 与原 Action-DiT：消融差异及加速代码审计

> **当前性能结论已切换到固定seed补测。** 本文保留补测前的代码、数值和随机性诊断作历史证据，不再用其中旧分数建立当前排名。现行分数与结论见[主实验](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/EXPERIMENT_RESULTS_SUMMARY.md)、[原半量](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/EXPERIMENT_RESULTS_SUMMARY.md)、[Method17](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/method17_half_ablations/ke/EXPERIMENT_RESULTS_SUMMARY.md)及[综合分析](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/EXPERIMENT_RESULTS_COMPREHENSIVE_ANALYSIS.md)。

检查日期：2026-10-31。本文中的“原 Action-DiT”指原半量 A28：256维、30层、24×128 attention、FastWAM预训练；Method17为1024维、24层、16×64 attention、随机初始化、A/R分段RoPE。结果使用三份总结中2026-10-31 10:20已经确认的最终CSV。

**目前看到的不是三项结论都已稳定反转。** Patch的两次实验改变了不同的目标数量和网络尺寸；Register前置在原A28中改变跨段RoPE，在Method17中则是数学等价重排，但BF16下仍有可测的数值差异；双向attention在原A28中呈负趋势，在Method17中更接近中性。加速版最终navtest确实低0.2300点，但当前代码审计与定向试验没有找到对应的确定性功能错误，反而确认了训练反向非确定性和独立评测噪声未固定这两个干扰因素。

本次新增证据包括：10个实际运行的Hydra配置及完整25轮val曲线比较、30项定向测试、已训练完整A28/L DiT的数值探针、同一已训练EMA下的真实未来RGB目标测量。**新的合成latent探针只用于检查函数和梯度，不产生NAVSIM性能结论。** 详细配置差异、源码快照、脚本与原始结果在[本次审计目录]。

## 1. 先看验证曲线：多项“正负翻转”只出现在最终一次navtest

所有差值均为变体减去对应基线，单位为PDMS点。最后10轮指第16～25轮；其均值只描述曲线，不能当成10次独立训练的显著性检验。

| 对照 | 最终navtest差值 | 第25轮val差值 | 最后10轮val平均差值 | 最后10轮val胜出次数 |
|---|---:|---:|---:|---:|
| 原A28→patch16 | −0.0308 | **+0.0901** | −0.2062 | 4/10 |
| Method17加速→patch4 | **+0.2505** | +0.0517 | **−0.0006** | 3/10 |
| 原A28→Register前置 | −0.2295 | **+0.1809** | −0.0437 | 5/10 |
| 历史Method17→历史前置版18 | −0.3344 | −0.0688 | **+0.0160** | 6/10 |
| Method17加速→前置 | **+0.1041** | −0.0574 | **−0.0915** | 2/10 |
| 原A28→双向attention | −0.1297 | −0.3280 | **−0.2780** | 1/10 |
| Method17加速→双向attention | **+0.0737** | −0.0234 | **−0.0042** | 5/10 |
| 历史Method17→加速重跑 | **−0.2300** | −0.0618 | **−0.0034** | 5/10 |

这改变了对结果的表述：

- 原patch16的navtest只是近乎持平，不能先认定“patch在原Action-DiT上无效”，再把Method17的一次正分当作机制反转。
- Method17前置版在最后10轮val中8轮更低，不能根据navtest的+0.1041宣称前置已经更优。
- Method17双向attention的val尾段近乎持平，现有证据更像“原配方有负趋势，新配方接近中性”，还不是“从有害变成有益”。
- 加速版val没有持续落后。最后5轮均值甚至高0.0137点；最终navtest的−0.2300需要进一步拆分训练权重差异与测试采样差异。

![各自基线下的最后10轮val差值及最终navtest差值](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_ablation_code_audit_20261031/val_tail_deltas.png)

原始数据：[实际运行与曲线审计]。这是同一批18,179个独立val场景上的记录；navtest仍单独使用12,146个场景，不用val替换navtest。

## 2. Patch：两次实验不是同一个单变量，而且目标尺度也变了

### 2.1 原patch16同时改变了四件事

| 项目 | 原A28 baseline | 原A28 patch16 | Method17 baseline | Method17 patch4 |
|---|---:|---:|---:|---:|
| 每帧未来目标 | 4个原生register | 4×4池化的16个patch目标 | 4个原生register | 2×2池化的4个patch目标 |
| 每候选未来序列 | 32×1024 | **128×1024** | 32×1024 | 32×1024 |
| 每候选self-attention总长度 | 40 | **136** | 40 | 40 |
| R段RoPE索引 | 8～39 | **8～135** | 0～31 | 0～31 |
| Scorer未来投影输入宽度 | 32,768 | **131,072** | 32,768 | 32,768 |
| 未来图像 | 384×384 | 384×384 | 384×384 | 384×384 |

原patch16同时改变目标内容、序列/位置几何、Scorer投影层大小和随机数消耗；Method17 patch4主要改变目标内容，保持后面三个几何尺寸。实际配置只有`target_kind/pooling_grid`差异，不代表其运行中的结构只发生一个变化：这些配置会派生出新的register数量。

两个具体后果：

1. Scorer第一层未来投影的权重从`32768×256`增加到`131072×256`，约 **8.39M→33.55M**，并改变随后融合模块初始化所处的随机数位置。原patch16因此也包含评分器容量与初始化的变化。
2. R查询能够读取的8个Action key，占其self-attention允许key数量的比例，从`8/40=20%`变成`8/136≈5.88%`。这是**均匀注意力的参考比例，不是实测注意力质量**；它说明竞争结构变了，不能直接断言模型实际忽略了Action。

本次GPU随机流探针还确认：相同seed下，先生成相同t和Action噪声，再生成32或128个register的噪声，之后的随机数与CUDA RNG状态不再相同。因此相同seed并没有为原patch16提供与baseline相同的后续dropout/加噪随机流。Method17 patch4保持32个register，避免了这项由尺寸变化引入的差异。

代码依据：[目标读出]、[序列及位置构造]、[未来Scorer投影]、[训练加噪路径]。

### 2.2 Patch还改变了未来条件与loss的数值尺度

当前实现直接使用Teacher输出，不对不同目标类型做相同RMS的重新标定。未来输入是：

```text
R_input = (1 - sigma) * Teacher(human_future) + sigma * N(0, I)
L_future = weighted_mean(((R_pred - R_target) / sigma_safe)^2)
```

所以替换目标不只改变“携带什么语义”，也改变干净目标相对于单位高斯噪声的幅度，以及未来loss的有效量级。

本次使用**同一份Method17加速last的EMA权重**，对两个相邻真实场景的128张D8未来RGB，在同一次编码后提取三种目标：

| 目标 | 每维平方均值，两个场景平均 | 相对原生register |
|---|---:|---:|
| 原生register4 | 0.255450 | 1.000 |
| patch4 | 0.019659 | 约0.077 |
| patch16 | 0.030456 | 约0.119 |

该样本上原生register的平方均值约为patch4的 **13.0倍**；patch16约为patch4的1.55倍。2×2池化也是4×4池化结果进一步做局部平均，实测两种构造的相对L2差异约2.1e−7。这说明粗池化确实减少了细粒度变化，并显著改变目标幅度。

真实训练日志也有对应现象：Method17 baseline与patch4第一步的human/D8合计轨迹loss同为 **34.7518**，但未来loss为 **0.680872→0.251585**。这发生在任何optimizer更新前，不能解释成patch4“已经学得更好”。

由此更合理的候选解释包括：粗池化目标更容易拟合，或较弱的未来监督减少了与轨迹任务的干扰，也可能保留了更适合评分的空间信息。**这些解释尚未被分离。** 两个相邻场景的目标统计不是整个数据集的质量结论，13倍目标能量也不等于梯度或loss恰好相差13倍。

若要找出patch收益的来源，下一步应在同一Method17主干上做“原生register / patch4 / patch16”，并增加目标尺度匹配或未来loss权重匹配对照。当前不能用两套主干上的patch16和patch4给出“patch方法结论反转”。

原始数值：[已训练权重探针]；第一步日志见[实际运行与曲线审计]。

## 3. Register前置：原A28改变了函数，Method17主要改变了浮点执行路径

### 3.1 原A28的前置不是纯排列

令Action位置为`a=0…7`，Register位置在其分支内为`r=0…31`：

- 原A28 `[A,R]`：`p_A=a`，`p_R=8+r`。
- 原A28前置 `[R,A]`：`p_A=32+a`，`p_R=r`。

R读A时，跨段相对位置从`8+r-a`变成`r-32-a`，整体改变 **−40**。各分支内部的相对位置没变，但跨分支的RoPE相位变了。因而它是一个真正的轨迹条件化函数变化。

本次加载已训练A28权重、固定同一组合成latent输入，只改排列与对应位置：FP32下Register输出相对L2变化 **6.78%**，Action变化只有约3.87e−7。后者符合A只读A、内部RoPE公共平移在理想点积中抵消的性质；不能把这种变化解释为Action读取了Register。

### 3.2 Method17保持分支位置，但BF16并不保证数值等价

Method17无论`[A,R]`或`[R,A]`，都保持`A=0…7，R=0…31`，mask、调制量和输出切片跟随token重排。数学上是同一个函数。

本次对已训练完整Method17 L模型的同权重、同输入比较如下。误差针对模型输出，不是PDMS，也不是新训练结果。

| 模型与精度 | Action输出 | Register相对L2差异 | Register最大绝对差 |
|---|---|---:|---:|
| A28，FP32，连续RoPE前置 | 约3.87e−7相对差异 | **6.78e−2** | 1.3404 |
| Method17，FP32，分段RoPE前置 | **逐位相同** | 4.16e−7 | 6.68e−6 |
| Method17，BF16，分段RoPE前置 | **逐位相同** | **5.07e−3，约0.51%** | 0.1250 |

相同排列重复forward的A/R输出均逐位相同。因此这里实测到的BF16差异来自**改变排列后的浮点计算路径**，并非这次forward自己随机变化。注意力softmax与value归约在重排后会受到有限精度和算子分块的影响；数学等价不等于BF16逐位等价。

这条差异可以通过未来loss更新共享DiT，也可以通过未来特征改变Scorer训练，随后被离散匹配和优化过程放大。它为“同一分段位置、同一seed，独立训练仍不同”提供了具体数值机制；但没有定量证明它解释了最终−0.3344或+0.1041的全部差值。

同时，Register前置在新Method17的最后10轮val中只有2轮高于baseline。**当前没有证据支持把前置作为稳定有效的结构改进。**

代码依据：[序列及位置构造]；实测：[已训练权重探针]。

## 4. 双向attention：原配方有负趋势，Method17尚未证明正收益

配置审计确认，在各自系列内部，双向版只改变`future_register.attention_mode`；mask方向和分头实现没有发生反转或误用。加载已训练权重后，给Register输入加100，单向模式的Action输出逐位不变；开放A读R后，Action出现明显变化，说明开关确实控制了预期通路。

但两套基线不同：原A28有预训练Action权重、hidden256、30层、24×128 attention、连续RoPE；Method17为随机hidden1024、24层、16×64 attention、分段RoPE。同样打开一条边，会在不同的条件分布与参数状态上起作用。

第一步日志可以看到这种敏感性差别：

| 配方 | 单向轨迹loss | 双向轨迹loss | 差值 |
|---|---:|---:|---:|
| 原A28 | 92.0803 | 98.6580 | +6.5777 |
| Method17 | 34.7518 | 35.0621 | +0.3103 |

这与“新加的未来输入更强地扰动原预训练动作通路”相容，但一批日志不足以归因最终成绩。训练中的R输入含带噪human未来目标，双向后A可以利用它；推理则从纯噪声开始联合去噪。这是该joint diffusion配方的机制变化，需要按sigma与训练阶段检查，不能仅因存在这条路径就定性为测试读取了真实未来。

更直接的结果仍是曲线：原A28双向版最后10轮val平均低 **0.2780**；Method17双向版只低 **0.0042**，且第25轮val也未超过baseline。因而现阶段应记录“原配方存在负趋势，Method17近乎持平”，不应写成“双向在大模型上已经有效”。

## 5. 加速版代码到底改了什么

### 5.1 实际配置与生效路径

历史Method17与加速baseline的**实际训练agent配置只有四处差异**。训练token及log配置、DataLoader配置、Trainer配置均相同；42,555场景、25轮、16,625步、seed2、BF16训练/FP32验证测试不变。

| 变动 | 历史→加速 | 当前代码作用 | 对训练数值的判断 |
|---|---|---|---|
| DiT梯度重算 | `true→false` | [DiT循环]在checkpoint重算与直接block调用之间切换 | 公式与参数相同，但执行/反向路径不同；本次重点复验 |
| Teacher batch | `4→32` | [目标读出]按不同chunk大小编码有效未来帧 | Teacher仍eval、no-grad，同帧数量与配对顺序保留；不是缓存EMA特征 |
| Human未来RGB缓存 | 未配置→`auto` | [Human RGB读取]缓存resize后的uint8 `.npy` | 缓存像素，不改为JPEG二次压缩；Teacher仍每步重新编码 |
| 推理K/V缓存 | 未配置→`true` | [K/V投影]、[推理上下文]每次采样内预投影并复用视觉K/V | 只在no-grad采样使用；训练联合forward不进入此缓存路径 |
| Joint验证target构造，共用代码变化 | 完整训练targets→原DrivoR验证targets | [验证targets选择]、[agent验证接口]跳过未用于规划验证的未来RGB | 仍保留最终轨迹及64候选评分；future-only验证仍读取完整targets |

另外有`runtime.deepspeed_grad_count_cache`的配置差异，但两次都使用普通DDP，不是DeepSpeed，这项不作用于这两次训练。通用`runtime.dit_gradient_checkpointing=null`表示沿用agent配置，没有另一次隐式覆盖。

**以下当前工作树改动不应误算成“加速改动”：** 分段RoPE、Action可学习PE等支持在历史Method17/18/20中已存在；直接register X-L1与单human监督是后续新增的可选实验路径。Method17 baseline仍使用H＋D8、`loss_type=velocity`，没有因加速切换未来loss、token顺序、可见性或RoPE。

本次也对比了10组保存的训练/评测DiT与future配置：RoPE、mask、目标类型与尺寸均对应。原A28系列评测只将初始`pretrained_path`置空，再加载训练checkpoint；Method17系列的这些配置完全一致，未发现测试错用了另一种mask或patch数量。证据见[训练/评测配置核对]。

### 5.2 当前代码没有出现“缓存错误地跨场景复用”或“训练K/V被detach”

`prepare_inference_context`返回本次采样局部持有的tuple，不存到模型成员；每层有自己的投影K/V。`sample_joint`每次调用都会重建，10个Euler步骤才共享这一份。缓存只包含不随噪声步变化的scene/ego与cross-attention K/V，自注意力与动态Q/K/V仍每步重算。

训练的`forward_train`直接调用DiT，未传`inference_context`；模型在开启梯度时收到该缓存还会报错。因此不存在从这条加速路径把正常视觉训练梯度切断的证据。

本次直接调用**生产`sample_joint`函数**，使用加速版已训练完整L权重、64候选、10步、FP32和固定两类输入噪声：开关K/V缓存的最终Action与Register输出均 **逐位相同**。条件为固定合成latent，不是全navtest重测。

已有真实RGB检查还覆盖Teacher batch4/32的128张未来图，BF16/FP32目标逐位一致；Human缓存与原resize逐像素一致。这些检查支持当前缓存实现的局部等价性，但不能保证两个完整训练运行得到相同权重。

### 5.3 新增的关键对照：确定性算法下，完整L模型的重算开/关梯度一致

此前只在单attention算子上确认过非确定性。本次进一步加载已训练完整Method17 L DiT，在生产2.7.1环境、A100上，对同一输入重复BF16反向；分别检查scene输入、ego输入、scene projection和第一层cross-K权重的梯度。

下面展示scene输入梯度的相对L2差异，百分数越低表示越接近：

| 比较 | 默认CUDA算法 | 开启确定性算法 |
|---|---:|---:|
| checkpoint始终开，重复两次 | 0.1760% | **0，逐位相同** |
| checkpoint始终关，重复两次 | 0.1824% | **0，逐位相同** |
| checkpoint开与关 | 0.1584% | **0，逐位相同** |

其余三组抽查梯度也都在确定性模式下逐位一致；默认模式下相对差异约0.20%～0.25%。本次采用`CUBLAS_WORKSPACE_CONFIG=:4096:8`，再切换`torch.use_deterministic_algorithms`；既有单算子探针还记录了FlashAttention backward的非确定性。

这提供了比“前向一样”更强的证据：**当前重算开关没有在该完整DiT探针中表现出必然的梯度偏差；默认算子的非确定性本身就能制造同量级差异。** 但该探针没有覆盖64卡通信、优化器长期演化、整网所有参数或真实训练数据，不能据此把最终−0.2300全部归因于FlashAttention。

原始结果：[已训练权重探针]；既有算子及Teacher/RGB证据：[前次加速诊断]。

### 5.4 训练在第一次验证前已经分开，最终navtest另有未固定噪声

| rank0训练日志 | 历史Method17 | 加速baseline |
|---|---:|---:|
| 第1步总loss | 39.7257 | 39.7257 |
| 第1步轨迹loss | 34.7518 | 34.7518 |
| 第1步未来loss | 0.680872 | 0.680872 |
| 第25步总loss | 12.0083 | 12.3086 |
| 第25步轨迹loss | 7.25336 | 7.57924 |

第25步时尚未进行首次val，sanity validation为0。因此，“验证少读未来RGB”和“只在推理使用的K/V缓存”不能解释这次最早被日志记录到的训练分歧。反向数值/并行执行差异更符合目前证据；但没有保存逐步权重与随机状态，尚未复现两次线上训练第一次分歧发生在哪个具体算子。

加速版最后10轮val仅低0.0034点，5轮高、5轮低；它并没有持续表现为低0.23点。两组最后权重之间仍可能有真实泛化差异，但不能只看一个navtest标量判断其稳定性。

独立navtest入口[run_pdm_score_multi_gpu.py]没有显式设置推理seed，也不会执行`on_train_start`的训练随机种子设置；[生产采样器]未收到指定噪声时会调用两次`torch.randn`生成Action和Register起点。**训练seed=2不保证两个独立测试进程使用相同的64组候选噪声。** 这是原评测协议已有的局限，并非本次加速新增。

故−0.2300当前包含至少两个未分离部分：两次独立训练产生的权重差异，以及独立测试的采样差异。未经固定噪声成对评测，不能把它全部算到加速开关上，也不能反过来称它全部都是测试噪声。

### 5.5 历史代码证据的边界

10个运行目录的`code/`下都只保存了Hydra配置，没有完整源码快照。Git中有关文件还混有历史位置编码和之后新增的未提交改动，所以不能将当前`git diff`整段当成“历史Method17→加速”的精确代码差分。

本文能够确认的是实际配置差异、当前各加速路径的实现、已有验证记录以及本次同权重行为。**尚不能证明两个线上进程除了列出的变化外绝对没有任何代码或依赖差异。** 本次已保存被审查文件的源码及SHA256，后续可明确对应这一次探针的实现版本。

## 6. 应怎样更新实验结论与后续归因顺序

| 问题 | 当前最准确的判断 | 最直接的下一项验证 |
|---|---|---|
| Patch结论为何不同？ | 原实验混合了目标类型、token数量、Scorer容量和随机流变化；新patch4还显著改变目标尺度 | 同主干固定token数比较目标类型，再单独控制目标尺度/未来loss强度 |
| Register前置为何正负反转？ | 原A28改变跨段RoPE；Method17数学等价，但BF16未来输出实测有约0.51%差异，独立训练结果不保证相同 | 固定权重/噪声与数值模式验证，再做匹配seed重复训练；不将排列当作已证实的方法贡献 |
| 双向attention为何不同？ | 原A28有较一致负趋势；Method17目前接近中性，未证明稳定正增益 | 同主干、同初始化配方重复单/双向；按sigma记录轨迹误差与未来依赖性 |
| 加速为何低0.23？ | 已确认最终数值差异；未发现对应的确定性功能错误，训练非确定性与测试噪声未控制 | 两个已有checkpoint先做相同场景、相同逐场景噪声、多个推理seed的成对FP32评测 |

归因顺序应先固定测试，再拆训练：

1. 对历史17与加速17的两个现有checkpoint，在同一评测代码下使用按scene token和推理seed固定的Action/Register噪声。再在同一checkpoint上切换K/V缓存，分离权重差异、测试采样差异和推理实现差异。
2. 若固定评测后仍存在稳定差距，再对“checkpoint重算开/关”做匹配训练对照；控制数值确定性与DataLoader/模型随机流。仅把重算重新打开不会消除默认FlashAttention反向的非确定性。
3. 在同一Method17环境下拆patch内容、数量与尺度；单独复验双向。Register前置可作为数值敏感性对照，不宜据当前小幅navtest差值优先推广。

这些是后续实验建议。本次完成的是配置、代码、曲线及局部行为审计，没有启动25轮训练或全navtest重复评测。生产训练/评测默认值未修改，原最终成绩仍按各自已完成运行记录。

## 7. 复现与证据

本次使用 `/cpfs29jb/data/zhaozc/miniconda3/envs/drive_future/bin/python`，Python3.10、PyTorch **2.7.1+cu128**；GPU探针使用空闲GPU0。现有速度/位置/RoPE定向测试 **30 passed**，见[测试日志]。

核心脚本：[运行配置及曲线核对]、[已训练模型探针脚本]、[曲线绘图脚本]。`probe_trained.py`使用`weights_only=True, mmap=True`加载可信的本地训练checkpoint，逐个模型处理；不读取其它运行的优化器状态来恢复训练。

可用以下命令复现已保存的组件探针（代码中的路径指向本次记录的checkpoint）：

```bash
CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
PYTHONPATH=/cpfs29jb/data/zhaozc/project/drive_future/DrivoR:/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/nuplan-devkit \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
/cpfs29jb/data/zhaozc/miniconda3/envs/drive_future/bin/python \
/cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_ablation_code_audit_20261031/probe_trained.py
```

## 8. 随机种子补查：当前实现与上游原版DrivoR

直接读取本地`DrivoR/.git`中的上游提交 **fc6e5aa144bbcb5a046e22c18f1bd5cf3af8634a**（origin为`valeoai/DrivoR`，提交日期2026-08-27），不将本地修改后的训练代码当作上游代码。已保存[上游源码及来源记录]。

| 环节 | 上游原版DrivoR | 当前Action-DiT / Method17 |
|---|---|---|
| 模型初始化与训练全局种子 | 两个训练入口均调用`pl.seed_everything(cfg.seed, workers=True)`；配置默认0，README的NAVSIM-v1训练命令传`seed=2` | 同样调用该函数；本次检查的6个实际运行均为seed2 |
| DDP模型随机流 | 没有本地新增的`seed_model_randomness`钩子 | `on_train_start`按`seed+global_rank`设置Python、NumPy、Torch CPU/CUDA种子；6组日志均记录了全部64个rank，逐项符合2+rank |
| 训练/验证DataLoader | 依赖全局seed及Lightning的worker处理 | 额外使用独立Generator：train为2，val为3，数据随机流与模型随机流分开 |
| 每轮val候选噪声 | 没有单独按场景设种子；原模型也不采样扩散起点 | 没有按场景固定Action/Register噪声，也没有在常规val前后隔离并恢复模型RNG |
| 独立NAVSIM-v1测试 | `run_pdm_score_multi_gpu.py`不调用种子设置，README测试命令也不传seed | 沿用同一入口；检查的6份测试配置均没有seed字段，未控制逐场景扩散噪声 |
| 算法确定性 | 标准配置未显式启用 | 6份实际训练/测试Trainer配置均未显式启用；固定seed不等于确定性CUDA反向 |

**当前训练没有漏设seed。** 实际日志而不只是配置中，A28、历史17、加速17、patch4、前置和双向六组都能找到全局seed2及64条rank种子记录；六组均为从头训练。记录见[当前种子与日志核对]。

**原版测试不设seed，与当前扩散测试不设seed的影响不同。** 上游[原版query构造]使用`nn.Embedding`，forward从`ego_token + init_feature.weight`开始，经普通Transformer和Scorer选轨迹；query属于checkpoint参数，并非每次测试随机生成。[原版predict钩子]会调用`eval()`与`no_grad()`，关闭dropout等训练行为。因此，固定完整权重、输入和配置后，原版标准推理没有当前这种重新采样高斯候选的随机过程；这不等于对所有CUDA算子作逐位确定性承诺。

当前[生产采样器]则在每次forward中分别调用`torch.randn`生成64组Action与Register噪声。训练seed设置在训练Python子进程内，不会自动替后续独立测试子进程设置种子。Lightning的DDP `reset_seed()`只在环境已有`PL_GLOBAL_SEED`时起作用，不会凭测试配置中一个未被读取的字段自动设种子。因此只给现有测试命令追加一个`seed=2`字段，也不足以修复这条调用链。

**val也需要区分“DataLoader固定”与“模型采样固定”。** 当前val loader的seed3只控制数据加载相关随机流，不能控制`sample_joint`使用的全局CUDA随机流。常规val既不按scene token生成固定噪声，也不保存/恢复训练RNG；原版GridMask还会在eval分支返回前消耗一次NumPy随机数，虽然不修改图像。已核对当前Lightning只有sanity validation使用`isolate_rng()`，常规epoch val没有该隔离；这些运行的sanity步数为0。

本次检查支持的结论是：**训练种子已设置，测试采样噪声没有被明确控制，常规val采样也没有独立固定。** 这能造成候选集合变化，是当前小幅性能比较的干扰因素；仍需同checkpoint、固定逐场景噪声的重复评测，才能量化其对0.2300点差异的贡献。

上游原始行号：[训练入口97行]、[全量训练入口100行]、[官方NAVSIM-v1命令88行]。README另一个NAVSIM-v2命令片段在`seed=2`前少了续行反斜杠，直接照抄不一定传入2；入口仍会固定配置默认的0。这与本次六组已由实际日志确认的seed2运行无关。

## 9. 历史扩散实验覆盖范围核对

进一步逐份检查三份总结引用的**全部65份已完成扩散实验结果**：train-only A01～A30共30份、full的A21/A23/A27/A28共4份、原半量24份、Method17新半量7份。每份都有实际评测配置和`run_pdm_score_multi_gpu.log`；检查配置中的seed/noise-seed字段、保存的命令覆盖项和日志中的显式种子设置，**未发现固定推理种子的例外**。现有对应launcher也统一进入没有设种子的`run_pdm_score_multi_gpu.py`。

因此，在这65份独立navtest范围内，测试的Action/Register初始噪声没有被显式固定。表中RunID的`seed2`描述的是训练种子，不是测试采样种子。本结论不扩展到未收录的其它仓库实验、临时手工运行或已经显式传入固定噪声的局部诊断，也不将普通Transformer/原DrivoR的无扩散结果算入65份。

这些分数仍是各checkpoint的一次随机采样评测，并非全部无效；但小幅差值混入了未量化的测试波动。可以直接使用现有checkpoint，在统一逐场景噪声和多组推理seed下重测，先分离测试波动，再判断哪些训练结论需要复验。[65份逐运行核对清单]保存了每个CSV、评测配置、日志及检查结果。

[65份逐运行核对清单]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_ablation_code_audit_20261031/all_diffusion_seed_inventory.json
[上游源码及来源记录]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_ablation_code_audit_20261031/upstream_seed_provenance.json
[当前种子与日志核对]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_ablation_code_audit_20261031/seed_audit.json
[原版query构造]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_ablation_code_audit_20261031/upstream_fc6e5aa/navsim/agents/drivoR/drivor_model.py:117
[原版predict钩子]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_ablation_code_audit_20261031/upstream_fc6e5aa/navsim/planning/training/agent_lightning_module.py:127
[训练入口97行]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_ablation_code_audit_20261031/upstream_fc6e5aa/navsim/planning/script/run_training.py:97
[全量训练入口100行]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_ablation_code_audit_20261031/upstream_fc6e5aa/navsim/planning/script/run_training_full.py:100
[官方NAVSIM-v1命令88行]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_ablation_code_audit_20261031/upstream_fc6e5aa/README.md:88
[本次审计目录]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_ablation_code_audit_20261031
[实际运行与曲线审计]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_ablation_code_audit_20261031/records.json
[已训练权重探针]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_ablation_code_audit_20261031/trained_probes.json
[训练/评测配置核对]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_ablation_code_audit_20261031/evaluation_configs.json
[前次加速诊断]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_speed_accuracy_20261031_001004/README.md
[目标读出]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit_register/teacher.py:76
[序列及位置构造]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit_register/dit.py:47
[未来Scorer投影]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit_register/model.py:53
[训练加噪路径]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit_register/diverse_gt.py:34
[DiT循环]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit_register/dit.py:132
[Human RGB读取]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit_register/targets.py:44
[K/V投影]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit/action_dit.py:84
[推理上下文]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit/action_dit.py:104
[验证targets选择]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/run_training.py:77
[agent验证接口]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit_register/agent.py:55
[run_pdm_score_multi_gpu.py]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/run_pdm_score_multi_gpu.py:119
[生产采样器]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit_register/model.py:176
[测试日志]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_ablation_code_audit_20261031/regression.log
[运行配置及曲线核对]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_ablation_code_audit_20261031/audit_records.py
[已训练模型探针脚本]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_ablation_code_audit_20261031/probe_trained.py
[曲线绘图脚本]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_ablation_code_audit_20261031/plot_curves.py
