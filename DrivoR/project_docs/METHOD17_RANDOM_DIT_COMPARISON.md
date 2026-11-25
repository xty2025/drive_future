# 原结构随机 Action-DiT 与随机 L：固定 seed 对照

**比较这两个版本时，预训练差异应从解释中移除：两者都不加载 DiT 预训练权重。** 原结构的随机版是半量消融“改动1”，`H-a28_random_dit`；视觉DINOv3仍使用预训练，两者相同。

本页核对实际保存的训练配置、固定逐场景seed=2/FP32补测CSV、训练日志，并为原结构随机版补做了完整已训练权重及Adam状态检查。没有启动新训练或新的NAVSIM评测。

## 相同数据与训练预算下的结果

以下均为42,555个训练场景、25轮、16,625步、global batch64、训练seed2、BF16训练；补测均为同一批12,146个有效navtest场景、逐场景base seed2、FP32。

| 方法 | 初始化 | RoPE | PDMS | 相对原结构随机版 |
| --- | --- | --- | ---: | ---: |
| 原结构随机版，改动1 | 随机 | 连续 | **93.5916** | — |
| 随机L，改动14 | 随机 | 连续 | 93.4440 | −0.1476 |
| 历史Method17，改动17 | 随机 | 分段 | 93.5333 | −0.0583 |
| Method17加速baseline | 随机 | 分段 | 93.5212 | −0.0705 |

作为单独的初始化参考，原结构预训练A28-half为93.2904，随机版比它高0.3013。因此，不能将L相对这个随机版的差距归因于“L没有预训练”；也不能只与93.2904对照就声称L已经体现容量优势。

最直接的对照是 **改动1 → 改动14**：实际训练配置除运行名称外，只有hidden、FFN、层数、head数、head_dim五个结构字段不同。GT、loss、时间采样、连续RoPE、数据列表、学习率、batch、epoch、teacher batch及梯度重算设置均相同。两次历史配置的梯度重算都为true；不能拿后来修改过的默认YAML代替当时配置。

从改动14切换分段RoPE的历史Method17，观测增量为+0.0892；随后加速重跑为−0.0121。它们是独立训练结果之间的差值，不是同一权重逐步变换后的因果分解。

## 去掉预训练差异，还剩什么

| 项目 | 原结构随机版 | 随机L连续RoPE版 |
| --- | --- | --- |
| hidden／层数 | 256／30 | 1024／24 |
| heads × head_dim | 24 × 128 | 16 × 64 |
| 每个Q/K/V宽度 | **3072** | **1024** |
| FFN宽度 | 1024 | 4096 |
| 联合DiT参数 | 206.57M | 413.52M |
| 视觉条件 | DINO1024→256 | DINO1024→256→1024 |
| Ego条件 | 11→256 | 11→256→1024 |
| Register输入/输出瓶颈 | 1024→256→1024 | 1024→1024→1024 |
| Scorer宽度 | 256 | 256 |
| AdaLN、diffusion时间采样、轨迹归一化 | 相同实现 | 相同实现 |
| A/R位置编码、mask和训练目标 | 连续RoPE、单向mask、H+D8 | 相同 |

新增Scene/Ego投影及Register瓶颈变化由hidden字段派生；不是另一个未记入配置的实验开关。L的参数更多，但注意力投影缩窄、深度减少，视觉条件仍有256维瓶颈。因此这是两种容量分配不同的随机网络，不是单纯把原网络每个部分都加大。

二者的初始化算法相同，但模型形状改变会改变初始化的随机数消耗，所以同一个seed不保证随后Scorer等共享形状模块的初始权重相同。单次独立训练仍无法把所有小差异都归因于一个结构字段。

## 分项与稳定性

| 新版减原结构随机版 | ΔPDMS | ΔNC | ΔDAC | ΔEP | ΔTTC | ΔDDC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 随机L连续RoPE | −0.1476 | −0.1482 | +0.0165 | +0.0312 | −0.3129 | −0.4940 |
| Method17加速 | −0.0705 | −0.0700 | +0.0247 | +0.0321 | −0.1811 | −0.3170 |

这里EP几乎相同，主要观测差异在NC/TTC，而不是L无法生成有进度的轨迹。DDC按当前NAVSIM-v1权重不直接计入PDMS。

按136个测试log配对重采样10,000次，随机L连续RoPE差值的95%区间为 **[−0.5463,+0.2218]**，Method17加速为 **[−0.4237,+0.2694]**，均跨0。只能说当前没有观察到L的精度优势，不宜把−0.07或−0.15称为稳定退化。该区间针对固定权重/推理seed的测试log重采样，不包括跨训练seed波动。

历史val最后5轮的selected PDMS反而是原结构随机版92.5675、随机L连续RoPE92.7696、Method17加速92.8037；这些val未采用新的逐场景固定seed协议，只能作为过程参考，但也提醒不能只用一次navtest排名断言架构优劣。

## 原结构随机版的代码与权重补查

本次为 `H-a28_random_dit` 重新加载实际last checkpoint，补做了与之前L版相同的检查：

- 30层、64候选、3024个Scene token的全尺寸联合路径与裸Action-DiT对照，相对L2误差为 **2.92e-7**。
- 首层、中层、末层与独立加载的FastWAM block对照，相对L2误差最大 **4.98e-8**。
- 时间MLP、6组调制、全部30层modulation梯度有限且非零；Register不能影响Action，Action能影响Register。
- checkpoint中全部1040个可训练参数张量与Adam状态尺寸匹配；36个时间/调制参数张量都有非零二阶矩，step均为 **16,625**。

因此“两个随机版一个有AdaLN、另一个没有”或“时间分支只在预训练模型上工作”不符合这些检查。这里的GPU输入为合成latent，仅验证计算，不产生NAVSIM指标。

## 扩大数据量：目前缺少关键对照

| 同为随机初始化 | 半量42,555 | 完整navtrain 85,109 | 可计算的扩数据增量 |
| --- | ---: | ---: | ---: |
| 原结构随机版 | 93.5916 | **现有99项补测清单中无此结果** | — |
| Method17加速 | 93.5212 | 93.3987 | −0.1225 |

此前“原A28扩数据+0.9943”来自**预训练A28**，不能替代原结构随机版的完整navtrain实验。当前不能断言“同为随机初始化，原结构随数据增长而L不增长”，因为这个比较缺一端。

现阶段更准确的结论是：**同数据、同预算、都随机初始化时，L精度与原结构接近，尚未体现参数增加带来的优势；解释两者的数据规模响应，仍缺原结构随机版的完整navtrain对照。**

## 证据

- [CSV、训练配置差异、历史val与重采样结果](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_architecture_audit_20261031/random_comparison.json)
- [可复现比较脚本](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_architecture_audit_20261031/compare_random.py)
- [原结构随机版完整权重探针](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_architecture_audit_20261031/random_original_probe_results.json)
- [原结构随机版Adam状态](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_architecture_audit_20261031/random_original_optimizer_results.json)
- [此前AdaLN、时间、编码专项核查](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/METHOD17_ARCHITECTURE_AUDIT.md)
