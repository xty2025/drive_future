# RoPE影响有多大：固定seed实验综合分析

核查日期：2026-11-01。以下主分数均来自已完成的逐场景base seed=2、FP32 navtest补测，测试集为相同的12,146个有效场景；所列位置消融均用42,555个训练场景、25轮。

**目前未观察到RoPE方案带来大的、稳定的收益。** 直接的位置方案对照差异约0.02～0.11个PDMS点；它不是当前证据中明确的主要性能决定因素。这不等于证明位置编码无用，也不能据此保证扩大数据后的交互效应为零。

## 直接可比的位置方案

括号为相对各自主干连续RoPE基线的差值。

| 位置方案 | 原结构A28，预训练 | L结构，随机初始化 |
| --- | ---: | ---: |
| 连续RoPE：A 0…7，R 8…39 | 93.2904 | 93.4440 |
| 分段RoPE：A 0…7，R 0…31 | 93.2545（−0.0359） | 93.5333（+0.0892） |
| 关闭DiT RoPE，改用可学习PE | 93.3307（+0.0403） | 93.5503（+0.1063） |

原A28三种方案的最大分差为0.0762，随机L为0.1063。L中分段RoPE与可学习PE只差 **+0.0171**，不能据这一差值认定可学习PE更优；分段重置在两种主干上的差值虽然正负不同，幅度都很小。

这里必须在每一列内部比较：原结构的随机版虽然达到93.5916，但现有补测只有连续RoPE，没有它自己的分段/可学习PE对照。不能拿预训练A28的RoPE变化规律代替原结构随机版的规律。

## 这些差异有多稳定

对相同scene token的分数差进行配对，以136个真实测试log为单位重采样10,000次，保持同一log内的场景相关性；每次按场景数量加权。

| 对照 | PDMS差值 | 按log配对bootstrap 95%区间 |
| --- | ---: | --- |
| 原A28：连续→分段 | −0.0359 | [−0.3148, +0.2383] |
| 原A28：连续→可学习PE | +0.0403 | [−0.2604, +0.3489] |
| 随机L：连续→分段 | +0.0892 | [−0.1882, +0.3709] |
| 随机L：连续→可学习PE | +0.1063 | [−0.1633, +0.3607] |
| 随机L：分段→可学习PE | +0.0171 | [−0.2563, +0.2819] |

区间全部跨0，当前未证明有稳定差别，也不是已经证明各方案严格等效。这只衡量固定权重/固定推理seed下的测试log重采样不确定性，尚未包含独立训练seed的波动。

## Register前置单独判断

| Register前置对照 | 基线→前置PDMS | 差值 |
| --- | --- | ---: |
| 原A28，连续RoPE | 93.2904→93.2239 | −0.0665 |
| 历史L，分段RoPE | 93.5333→93.2853 | −0.2479 |
| 加速L，分段RoPE | 93.5212→93.7342 | +0.2130 |

原A28前置会改变跨段相对RoPE相位，因此包含真实的位置变化。L已经让两段位置各自从0开始，前置时mask、调制量和输出切片同步重排，数学上保持同一函数；此前同权重探针验证了这种等价性，以及BF16下约0.51%的Register输出数值差异。

因此不能把前置版的+0.2130全解释为“RoPE更合理”，也不能挑旧版−0.2479认定前置有害。它在不同训练执行配方下方向相反，三组前置差值的按log重采样区间也均跨0。浮点计算路径、训练非确定性和独立训练结果的差异仍需区分。

## 机制与结论边界

1. **仅重置Register位置，固定权重下不直接改变Action函数。** A只能读A，A仍为0…7；R读A时的相对相位改变，未来输出及融合Scorer可能变化。联合训练里未来loss也能通过共享DiT影响Action。因此存在影响通路，但当前指标没有显示明显增益。
2. **“关闭RoPE”不是删除全部位置编码。** Action新增可学习的8个位置embedding，R仍有帧/slot embedding；当前视觉DINOv3的二维RoPE未关闭。结果说明这些位置方案在当前设置下可以取得接近的分数，不能推出完全无位置编码也一样。
3. **diffusion时间与token位置是两回事。** 本次所有位置消融均保留时间正弦编码、time MLP与AdaLN，没有将它们关闭。
4. **patch与双向attention不是纯RoPE实验。** patch还改变未来目标，部分版本改变token数量；双向attention改变可见性。它们的分数差不能并入“RoPE收益”统计。
5. **没有完整navtrain的RoPE成套对照。** Method17半量和完整navtrain都使用相同分段RoPE，扩数据没有偷偷换位置方案；但缺少85k的连续RoPE/可学习PE对照，仍不能排除位置方案与数据规模的交互。

当前适合继续将Method17的分段RoPE作为固定设置。比继续细调RoPE更有信息价值的对照，是原结构随机DiT的完整navtrain结果、同checkpoint采样步数，以及候选质量与Scorer选择损失；若要宣布位置方案改进，应补独立训练seed，而不是只依据当前0.02～0.11分的排序。

## 证据

- [逐场景CSV、差值及配对重采样结果](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/rope_analysis_20261101/evidence.json)
- [原半量固定seed总结](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/EXPERIMENT_RESULTS_SUMMARY.md)
- [Method17固定seed总结](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/method17_half_ablations/ke/EXPERIMENT_RESULTS_SUMMARY.md)
- [架构、AdaLN和时间路径核查](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/METHOD17_ARCHITECTURE_AUDIT.md)
- [两个随机DiT的比较](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/METHOD17_RANDOM_DIT_COMPARISON.md)
