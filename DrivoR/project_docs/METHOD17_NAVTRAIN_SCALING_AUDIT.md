# Method17 扩大 navtrain 后没有增益：固定 seed 结果与训练过程核查

对照边界补充：本页A23/A27/A28的原结构扩数据结果使用预训练DiT。原结构随机版半量为93.5916，但现有补测清单缺少其85k结果；因此不能将本页增益趋势直接推广到“两个随机架构”的比较，见[原结构随机版与L的对照](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/METHOD17_RANDOM_DIT_COMPARISON.md)。

核查日期：2026-10-31。主结果使用 `seed2_20261031_121442` 补测：逐场景 base seed=2、FP32、相同的 12,146 个有效 navtest 场景。训练日志中的 val 仅作为过程诊断，**不是固定逐场景 seed 补测结果**。本次没有重新训练或启动新的模型评测。

**当前证据支持“Method17 没有复现原始 Action-DiT 扩大训练集的增益”，尚不能认定“更多数据稳定地使 L 版变差”。更具体的表现是：进度提高，但碰撞与 TTC 项恶化；历史 val 中候选质量提高，最终选择收益却基本停滞。**

## 1. 反差确实存在

分数、差值均为百分制分数点，差值由未四舍五入的逐场景均值计算。

| 方法 | 半量 navtrain：42,555 | 完整 navtrain：85,109 | 完整减半量 |
| --- | ---: | ---: | ---: |
| 原始 Action-DiT A23，无未来分支 | 92.8978 | 93.9745 | +1.0766 |
| 原始 Action-DiT A27，仅未来对齐 | 92.7001 | 93.7682 | +1.0681 |
| 原始 Action-DiT A28，未来融合 Scorer | 93.2904 | 94.2847 | +0.9943 |
| Method17 L，加速 baseline | 93.5212 | 93.3987 | −0.1225 |

Method17 半量比原始 A28 高 0.2308，完整 navtrain 却低 0.8860。这里的“完整 navtrain”是 85,109 个训练场景，不是合并 val 后的 103,288 个 trainval 场景。

## 2. 总分持平背后是进度与安全项的抵消

| 完整 navtrain 减半量 | ΔPDMS | ΔNC | ΔDAC | ΔEP | ΔTTC | ΔDDC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原始 A28 | +0.9943 | −0.0123 | +0.0576 | +2.4478 | −0.1482 | +0.1770 |
| Method17 | −0.1225 | −0.5393 | −0.1400 | +1.3428 | −1.2597 | +0.2799 |

原始 A28 的 EP 增益较大，NC、DAC 基本保持；Method17 的 EP 也提高，但 NC、DAC、TTC 同时下降。**不能把 Method17 解释成各方面都没有学到东西；当前选出轨迹的指标组合变了。** “更激进”可以作为待验证的行为假设，单凭 EP/TTC 均值不能认定具体驾驶行为或错误原因。

逐场景核验了 NAVSIM-v1 的计算式：`PDMS = NC × DAC × (5×EP + 5×TTC + 2×C) / 12`，DDC 权重为 0。不能直接用表中各项均值相乘来复原 PDMS。按逐场景的对称乘积拆分，Method17 的总分差可以精确记账为：

| 分数贡献 | PDMS 分数点 |
| --- | ---: |
| EP 变化 | +0.6748 |
| TTC 变化 | −0.4554 |
| NC×DAC 乘法项变化 | −0.3433 |
| Comfort 变化 | +0.0014 |
| 合计 | −0.1225 |

拆分公式为 `Δ(gq) = Δg×(q新+q旧)/2 + Δq×(g新+g旧)/2`，其中 `g=NC×DAC`。这是分数记账，不是把故障归因到某个网络模块的因果实验。

逐场景比较还有 4,467 个场景提高、1,970 个下降、5,709 个不变；下降场景的损失幅度足以抵消更多场景的小幅改善，因此不能只看胜出的场景数。

## 3. 检查了数据、调度和测试配置，没有发现明显的漏改

对比两次 Method17 实际保存的训练 Hydra 配置，而不只检查当前启动脚本：

- 模型、loss、GT 来源、未来分辨率、EMA decay、Scorer、加速选项一致。除运行名称与数据范围标记外，配置差异只有场景 token 集合和 scheduler 的 dataset_size。
- 两次均为训练 seed=2、8机×8卡、每卡 batch=1、累积1、AdamW、基础学习率 2e-4、BF16、25轮。测试均为本次固定 seed 的 FP32 补测，并使用各自 `last.ckpt`。
- 半量实际 665 step/轮，合计 16,625；完整 navtrain 为 1,330 step/轮，合计 33,250。完整运行日志明确记录 scheduler 使用实际 85,109 场景，末步学习率为 0，未沿用半量周期，也没有提前停止。
- 学习率预热与 cosine 周期随总步数翻倍，所以这同时改变数据量和优化更新预算，不能当作严格的等计算量数据规模实验。
- 半量数据按每个训练 log 的时间交替取样，保留全部 978 个训练 log；已有完整 human GT 分布检查显示速度、轨迹、城市、指令比例接近。这不保证所有罕见交互以及 D8 质量分布相同。

原始 A28 的跨规模对照也有两项历史配置差异：85k 版本 scheduler 记录的是 85,000，未按数据集长度同步；半量版本增加了 hist3 D8 fallback 路径。85k 实际训练仍为 33,250 步，调度设定为 33,225 步，末尾只有 25 步偏差。这些差异应留档，当前没有证据把约 1 分的增益归因于它们，也不能宣称跨时间代码与环境完全一致。

## 4. 历史 val 更值得关注的是选择收益停滞

以下是**最后5轮历史 val 的均值**，用于减小只盯最后一轮的影响。它们不使用新的逐场景补测 seed，不能替代主表 navtest 或作为严格的模块因果结论。

| 方法与数据量 | 64个候选平均 oracle 分 | 候选最佳 oracle 分 | 最终选中 PDMS | 选择损失：best−selected |
| --- | ---: | ---: | ---: | ---: |
| 原始 A28 半量 | 74.2805 | 99.2645 | 92.5787 | 6.6798 |
| 原始 A28 完整 navtrain | 78.5194 | 99.2637 | 92.9996 | 6.2555 |
| Method17 半量 | 76.2303 | 99.3178 | 92.8037 | 6.5098 |
| Method17 完整 navtrain | 79.0695 | 99.3542 | 92.8324 | 6.5140 |

候选均分在两种主干上都提高了。原始 A28 的选择损失缩小约 0.4243 分，而 Method17 基本不变。Method17 的训练轨迹 loss、未来 loss、Scorer loss 也下降，训练 selected score 从约 96.37 升到 97.46。

这些记录提示：**生成分布有改善，但 Method17 的最终轨迹选择或其泛化没有体现同等收益。** 这比“训练没成功”更符合已有数据。还不能断言 Scorer 有代码错误：候选多样性、可排序性、未来特征、视觉共享梯度和安全偏移都会影响选择。最佳候选分已经接近上限，均分提高也不保证最终驾驶行为更好。

注意：val/pdms 按唯一 token 去重，其余候选诊断来自 DDP batch 聚合，少量 padding 会使 `best−lost` 与去重后的 selected 并非完全相等；这里不将这种细小差值解释为模型现象。

完整 Method17 的历史最高 val 出现在第15轮（93.0234），最后一轮为92.7419；半量最后5轮和全量最后5轮则接近。应检查固定 seed 的 val checkpoint 曲线，而不能仅据这些旧 val 数字宣布过拟合，更不能在 navtest 上挑最优 epoch。

## 5. −0.12 分是否足以证明退化

从真实 metric cache 的路径提取测试 log，将相同 token 的差值配对，以 136 个 log 为单位进行 10,000 次 bootstrap，保留同一 log 内的时间相关性；每次仍按场景数计算总均分。

| 对照：完整减半量 | 实际差值 | 按 log 配对 bootstrap 95%区间 |
| --- | ---: | ---: |
| 原始 A28 | +0.9943 | [+0.5867, +1.4281] |
| Method17 | −0.1225 | [−0.5482, +0.2731] |

Method17 的区间跨0，当前不能据此宣称数据翻倍造成稳定负收益。这个区间只描述**固定权重、固定推理 seed 下的测试 log 重采样不确定性**，不包含训练 seed、推理 seed 或跨数据集不确定性。完整 navtest 上的观测差值仍确实是 −0.1225，不会因重采样而被“修正”。

## 6. 为什么不能直接套用原始 Action-DiT 的规律

原始 A28 是预训练的 hidden256、30层、attention投影宽3072；Method17 是随机初始化的 hidden1024、24层、attention投影宽1024，同时使用分段 RoPE，并改变未来分支的瓶颈宽度。这不是只放大一个 hidden_dim。两者使用相同学习率和监督权重，不代表它们的最合适训练配方相同；当前还没有实验分离这些因素。

之前 patch、Register 前置、双向注意力的对照也有同样边界：原 patch16 扩大未来 token 数，L版 patch4 保持数量；分段 RoPE 下的前置与原连续 RoPE 下的前置不是同一种位置变化。这些机制解释了为何不能直接移植结论，但不是本次全量没有增益的已证实原因。

建议的诊断顺序是：先固定逐场景 seed，在同一批场景记录完整64候选的 oracle、Scorer 各头、selected、regret，以及 NC/TTC 失败交集；再以固定 seed 的 val 检查中后期 checkpoint；最后才用匹配优化步数和独立训练 seed 的对照区分训练预算、配方与架构因素。当前没有依据仅因本次总分就修改训练代码或重新定义架构。

## 证据与复核

- [本次逐场景、配置、日志与 bootstrap 证据](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_navtrain_scaling_audit_20261031/evidence.json)
- [可复现的只读分析脚本](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_navtrain_scaling_audit_20261031/analyze.py)
- [99组补测的已有核验记录](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/seed2_summary_rewrite_20261031_211517/evidence.json)
- [半量场景分布检查](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half/REPORT.md)
- [三组固定 seed 综合分析](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/EXPERIMENT_RESULTS_COMPREHENSIVE_ANALYSIS.md)
- [AdaLN、时间采样、编码和实际optimizer更新的代码专项核查](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/METHOD17_ARCHITECTURE_AUDIT.md)

本次对四份原始 CSV 校验 SHA256、唯一 token 集合、有效性及逐场景 PDMS 公式，提取各25轮日志，并比较保存的实际训练配置。没有读取大 checkpoint 张量，没有以合成输入生成任何 NAVSIM 指标。
