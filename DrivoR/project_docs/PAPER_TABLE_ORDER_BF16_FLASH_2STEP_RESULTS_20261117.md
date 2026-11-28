# 论文表序复测结果：BF16＋FlashAttention＋2步去噪

原始数据快照：2026-11-17 14:47:18（北京时间）；2026-11-23补入9项及6项loss完整本地复测，累计75项测试记录。论文：[main.tex](</cpfs29jb/data/zhaozc/overleaf/SA-WAM (CVPR27 submit)/main.tex>)。

**结果选用规则：Table 4、5、6、7 全部使用 last checkpoint 的结果；Table 8 使用原始论文各行对应 checkpoint 的结果。**

按论文的 Table 1—9、Fig. 5 和附录 Table 10 的编号及行序整理本文的复测行；Fig. 5 按源文件位置放在 Table 8 与 Table 9 之间。指标以百分数表示，保留4位小数。论文对照方法的文献成绩不属于此次复测。

统一性能配置为 **BF16 autocast＋FlashAttention＋2步去噪，测试 seed＝2**；使用各实验自己的完整 checkpoint。已完成的NAVSIM-v1成绩均覆盖12,146个场景、全部valid；未完成的复测留空并标明状态。Flow分支使用2步；双Query为1次直接前向、0步去噪。双端Wan2.2／Wan2.1 VAE分别保留官方640／384维单头BF16 Math SDPA，DiT与Scorer使用Flash，详见Table 5。训练范围逐组标注：M17未来loss为半量，数据规模消融含1/4与1/2 navtrain；其余主要消融为全量navtrain。Table 1另有trainval，NAVSIM-v2模型单独训练10轮并采用其排名系数。

论文对应权重与 last 权重分别列出。第N轮对应 checkpoint 中从0计数的 epoch=N−1；本批 navtrain/trainval 的 last 均为第25轮，Table 2 的 last 为第10轮。A28主基线在各张表复用同一份 last。

**5个 Proposal DLC 的性能测试已成功完成。DLC Failed 来自随后测时等待 START 信号超时，其已核验的 PDMS 在本文件中正常保留。按用户要求不再补跑 DLC 测时。**

**11月17日新增21项复测已全部完成并回填**：ViT-S第19–24轮、trainval第21–25轮、navhard第6–10轮、K＝16的last、Register前置、双向可见、双向隔离，以及双端冻结VAE。

**2026-11-23新增9项已全部完成**：256宽随机DiT、1024宽预训练DiT、原生Wan2.1＋DINO重跑、同骨干双端冻结VAE、三组Flow／Query监督、1/4与1/2 navtrain。下文按消融问题汇总，统一对BF16主基线94.1422计算差值；原FP32对照另表列出。S61—S69是已有最终权重的新增复测记录，不是9次新增训练。

**同日追加6项loss复测已完成**：历史A22／A21／A23、M17半量vMSE基线与Register X-L1、全量A28 D8权重1.0。按轨迹loss、未来Register loss和辅助项权重分组，见下方loss补充消融；S70—S75为新增测试记录。

## Table 1：NAVSIM-v1 navtest 主结果

保留论文中本文两行的顺序与指标列顺序。

| Method | 训练数据 | Checkpoint | NC | DAC | TTC | Comf. | EP | PDMS | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SA-WAM | navtrain | last | 98.8474 | 98.7980 | 96.0728 | 100.0000 | 91.9610 | 94.1422 | [S01][r-a28_repeat_last] |
| SA-WAM | trainval | last | 98.9997 | 99.2508 | 96.1963 | 99.9918 | 92.5823 | 94.7288 | [S02][r-a28_trainval_last] |

### 新增：trainval第21–25轮逐checkpoint复测

主表保留此前已完成的last结果；下表为这次独立提交的后五轮测试，包含last再次测试。

| 训练轮次 | Checkpoint | NC | DAC | TTC | Comf. | EP | PDMS | 状态 | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 第21轮 | 第21轮 | 98.9956 | 98.9709 | 95.7599 | 99.9753 | 92.2434 | 94.2537 | 已完成 | [S03][r-trainval_epoch21] |
| 第22轮 | 第22轮 | 99.0244 | 99.2672 | 95.9987 | 99.9918 | 92.3049 | 94.5261 | 已完成 | [S04][r-trainval_epoch22] |
| 第23轮 | 第23轮 | 99.0161 | 99.2261 | 96.2868 | 100.0000 | 92.4373 | 94.6903 | 已完成 | [S05][r-trainval_epoch23] |
| 第24轮 | 第24轮 | 98.9914 | 99.2096 | 96.1551 | 99.9835 | 92.5583 | 94.6714 | 已完成 | [S06][r-trainval_epoch24] |
| 第25轮 | last | 98.9997 | 99.2508 | 96.1963 | 99.9918 | 92.5823 | 94.7288 | 已完成 | [S07][r-trainval_last] |

## Table 2：NAVSIM-v2 navhard，两阶段 EPDMS

使用单独训练10轮的 `a28_nav2_seed2_64gpu_run1` 的 last（第10轮），遵循官方两阶段测试协议。S1、S2共5,912个有效场景条目；EPDMS是最终合并成绩。训练和测试的候选轨迹排名系数均为 NC/DAC/DDC/TTC/EP/Comfort＝10/13/6/14/15/2。训练仍沿用原PDMS六子指标的Oracle标签和Scorer loss，这些排名系数没有改写训练监督；因此这组是PDMS子指标监督＋新排名系数，不能描述为EPDMS标签监督训练。

实际配置核验：[10轮训练配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/a28_navsim_v2/ke/training_drivoR_a28_nav2_official_10epochs/a28_nav2_seed2_64gpu_run1/code/hydra/config.yaml)；[本次navhard测试配置](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/navhard_last/config.yaml)。附录Table 10另用原PDMS配方A28的checkpoint，测试时再切换到上述排名系数，两者训练运行不同。

| Method | Stage | NC | DAC | DDC | TLC | EP | TTC | LK | HC | EC | EPDMS（合并） | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SA-WAM | S1 | 99.1111 | 98.4444 | 100.0000 | 100.0000 | 69.5491 | 99.1111 | 94.2222 | 97.5556 | 44.4444 | 49.3475 | [S08][r-a28_nav2_official_last] |
| SA-WAM | S2 | 91.1589 | 91.7307 | 94.1167 | 98.1331 | 70.7518 | 88.9257 | 58.4811 | 97.7525 | 58.4527 | 同S1合并值 | [S08][r-a28_nav2_official_last] |

### 新增：navhard第6–10轮两阶段EPDMS复测

同一10轮训练运行的五份权重，均采用新排名系数和官方两阶段测试协议；这些成绩是测试EPDMS。第10轮last与主表是同一份权重，本次独立测试CSV另列。

| 训练轮次 | Checkpoint | EPDMS | 状态 | 来源 |
| --- | --- | --- | --- | --- |
| 第6轮 | 第6轮 | 46.8738 | 已完成 | [S09][r-navhard_epoch06] |
| 第7轮 | 第7轮 | 46.5020 | 已完成 | [S10][r-navhard_epoch07] |
| 第8轮 | 第8轮 | 48.9635 | 已完成 | [S11][r-navhard_epoch08] |
| 第9轮 | 第9轮 | 48.5152 | 已完成 | [S12][r-navhard_epoch09] |
| 第10轮 | last | 49.3475 | 已完成 | [S13][r-navhard_last] |

| 训练轮次 | Stage | NC | DAC | DDC | TLC | EP | TTC | LK | HC | EC | EPDMS（合并） | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 第6轮 | S1 | 98.0000 | 98.4444 | 99.6667 | 100.0000 | 63.6802 | 98.4444 | 91.3333 | 97.5556 | 35.1111 | 46.8738 | [S09][r-navhard_epoch06] |
| 第6轮 | S2 | 91.2871 | 91.8678 | 95.6999 | 98.4747 | 66.2884 | 90.0129 | 58.4081 | 98.0999 | 52.8440 | 同S1合并值 | [S09][r-navhard_epoch06] |
| 第7轮 | S1 | 98.6667 | 97.3333 | 99.8889 | 99.7778 | 66.7182 | 98.6667 | 90.6667 | 97.5556 | 40.0000 | 46.5020 | [S10][r-navhard_epoch07] |
| 第7轮 | S2 | 91.3951 | 92.1662 | 93.8118 | 98.1712 | 68.1473 | 89.8095 | 55.0933 | 97.9903 | 54.4638 | 同S1合并值 | [S10][r-navhard_epoch07] |
| 第8轮 | S1 | 99.1111 | 97.7778 | 99.7778 | 100.0000 | 68.6814 | 99.1111 | 93.3333 | 97.5556 | 46.2222 | 48.9635 | [S11][r-navhard_epoch08] |
| 第8轮 | S2 | 90.6763 | 91.0930 | 94.4221 | 98.4235 | 71.1319 | 88.8304 | 57.3472 | 98.0671 | 56.6565 | 同S1合并值 | [S11][r-navhard_epoch08] |
| 第9轮 | S1 | 98.8889 | 97.5556 | 100.0000 | 100.0000 | 68.4796 | 98.8889 | 92.8889 | 97.5556 | 44.8889 | 48.5152 | [S12][r-navhard_epoch09] |
| 第9轮 | S2 | 91.2773 | 90.1573 | 94.8735 | 98.3185 | 71.3671 | 89.1027 | 57.7601 | 97.9001 | 54.0167 | 同S1合并值 | [S12][r-navhard_epoch09] |
| 第10轮 | S1 | 99.1111 | 98.4444 | 100.0000 | 100.0000 | 69.5491 | 99.1111 | 94.2222 | 97.5556 | 44.4444 | 49.3475 | [S13][r-navhard_last] |
| 第10轮 | S2 | 91.1589 | 91.7307 | 94.1167 | 98.1331 | 70.7518 | 88.9257 | 58.4811 | 97.7525 | 58.4527 | 同S1合并值 | [S13][r-navhard_last] |

五份权重中，第10轮最高，为49.3475。

第10轮last再次测试为49.3475，与此前同权重、同配置的49.3475一致。

## Table 3：HUGSIM 闭环结果

本次为 NAVSIM 复测，Table 3 没有新增 HUGSIM 复测成绩。

## Table 4：多轨迹／多未来监督与 Future-aware Scorer

### 论文对应 checkpoint

A23、A29按论文对应的第17轮列出；其余行使用 last。Multi 为 human GT＋D8，Single future 为仅 human 对应未来。

| Trajectory supervision | Future supervision | Future-aware scorer | Checkpoint | NC | DAC | EP | TTC | PDMS | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Single | — | — | last | 98.8391 | 98.6909 | 88.4318 | 96.2210 | 92.6523 | [S14][r-a28_human_only_no_future_last] |
| Multi（A23） | — | — | 第17轮 | 99.0985 | 99.0203 | 89.2369 | 96.6079 | 93.3794 | [S15][r-a23_epoch17] |
| Multi（A29） | Single | — | 第17轮 | 98.9297 | 98.8391 | 88.8756 | 96.9373 | 93.2371 | [S16][r-a29_epoch17] |
| Multi（A30） | Single | ✓ | last | 98.8021 | 98.8144 | 91.7344 | 95.8258 | 93.9609 | [S17][r-a30_last] |
| Multi（A27重跑） | Multi (Aligned) | — | last | 98.9338 | 98.8474 | 90.5955 | 96.7067 | 93.8554 | [S18][r-a27_repeat_last] |
| Multi（A28） | Multi (Aligned) | ✓ | last | 98.8474 | 98.7980 | 91.9610 | 96.0728 | 94.1422 | [S01][r-a28_repeat_last] |

### 全部使用 last 的对照

| Trajectory supervision | Future supervision | Future-aware scorer | Checkpoint | NC | DAC | EP | TTC | PDMS | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Single | — | — | last | 98.8391 | 98.6909 | 88.4318 | 96.2210 | 92.6523 | [S14][r-a28_human_only_no_future_last] |
| Multi（A23） | — | — | last | 98.7527 | 98.8885 | 90.8486 | 96.2704 | 93.7828 | [S19][r-a23_last] |
| Multi（A29） | Single | — | last | 98.8185 | 98.8474 | 90.7524 | 96.7150 | 93.9091 | [S20][r-a29_last] |
| Multi（A30） | Single | ✓ | last | 98.8021 | 98.8144 | 91.7344 | 95.8258 | 93.9609 | [S17][r-a30_last] |
| Multi（A27重跑） | Multi (Aligned) | — | last | 98.9338 | 98.8474 | 90.5955 | 96.7067 | 93.8554 | [S18][r-a27_repeat_last] |
| Multi（A28） | Multi (Aligned) | ✓ | last | 98.8474 | 98.7980 | 91.9610 | 96.0728 | 94.1422 | [S01][r-a28_repeat_last] |

### 补充消融：Flow生成与Query直接L1对齐（2026-11-23）

| Action分支 | Register分支 | 未来监督 | 实际DiT前向次数 | NC | DAC | EP | TTC | PDMS | Δ对BF16 A28 | 来源 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Flow | Flow | vMSE | 2 | 98.8474 | 98.7980 | 91.9610 | 96.0728 | 94.1422 | +0.0000 | [S01][r-a28_repeat_last] |
| Flow | Query L1 | 干净特征L1 | 2 | 98.6004 | 98.6580 | 91.6034 | 95.5788 | 93.6782 | -0.4639 | [S65][r-a28_register_query_l1_last] |
| Query L1 | Flow | vMSE | 2 | 98.6827 | 98.6827 | 92.2813 | 95.2659 | 93.8543 | -0.2878 | [S66][r-a28_action_query_l1_last] |
| Query L1 | Query L1 | 干净特征L1 | 1 | 98.5510 | 98.7897 | 92.4949 | 94.9860 | 93.8525 | -0.2897 | [S67][r-a28_both_query_l1_last] |

三组Query的PDMS点估计均低于Flow／Flow基线：Register Query、Action Query、双Query分别为93.6782、93.8543、93.8525。Action Query与双Query只差+0.0018分；本批是单份最终权重、seed2的复测，没有新增多训练种子或配对置信区间，不能据此建立稳定排名，也不沿用历史FP32的区间。

Query支路使用可学习query、timestep＝0与直接读出；Register Query还将未来监督由vMSE改为干净特征L1。因此这组检验的是生成方式与适用监督的组合。混合模式仍由Flow支路执行2次DiT前向；**双Query仅1次直接前向、0步去噪**，配置中的`num_inference_steps: 2`对它不产生两次调用。尚无本批Query配置的实际时延测量，调用次数不能直接换算为倍数加速。

## 补充消融：轨迹loss、未来Register loss与D8权重（2026-11-23）

此前三组Flow／Query L1已完成BF16复测。本节补齐更早的loss消融及必要的同范围基线：已有第25轮完整权重，本地单机8张A100 80GB，BF16＋Flash、2步Flow、逐场景seed2、64候选，12,146个相同且全部有效的navtest场景。各行训练loss保持原配置，仅复测推理。

### 轨迹loss：human与D8的vMSE／物理X-L1

三行均为历史全量navtrain训练、无未来预测、原Scorer；A23使用与历史A21／A22链条对应的原始权重，和S19的`new-A23`重训权重分列。

| 实验 | Human主项 | D8辅助项 | NC | DAC | EP | TTC | PDMS | Δ对历史A22 | 来源 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 历史A22 | vMSE | 0.5×vMSE | 98.9379 | 98.9379 | 87.9639 | 96.2868 | 92.6237 | +0.0000 | [A22][r-loss-a22_last] |
| 历史A21 | vMSE | 0.5×物理X-L1 | 98.0981 | 98.5757 | 90.6962 | 95.5623 | 93.1265 | +0.5028 | [A21][r-loss-a21_last] |
| 历史A23 | 物理X-L1 | 0.5×物理X-L1 | 98.9791 | 99.0614 | 90.2180 | 97.0443 | 93.9607 | +1.3370 | [A23][r-loss-a23_last] |

A22→A21只把D8辅助项由vMSE改为物理X-L1，本次PDMS变化+0.5028分；A21→A23再把human主项改为物理X-L1，变化+0.8342分。比较依次使用相同未来分支／Scorer设置，避免把新增未来预测的A25／A26当作单独换loss的对照。数值为这些既有训练权重、seed2测试的点估计，本批未新增训练种子或统计区间。

### 未来Register loss：M17半量vMSE与X-L1

两行均为半量42,555场景、M17-L随机DiT、25轮／16,625次更新、当前DINOv3 LoRA＋未来EMA、H＋0.5D8轨迹L1，预测Register进入Scorer。只切换未来loss；输入仍加噪，推理仍为Flow，和同时改变生成路径的Query直接对齐分开。

| 未来Register监督 | NC | DAC | EP | TTC | PDMS | Δ对同范围M17 vMSE | 来源 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| vMSE（基线） | 98.9956 | 98.7403 | 90.7990 | 96.1222 | 93.6594 | +0.0000 | [M17-baseline][r-loss-m17_baseline_last] |
| 直接X-L1 | 98.9420 | 98.6827 | 90.6429 | 96.1716 | 93.5564 | -0.1029 | [M17-register_l1][r-loss-m17_register_l1_last] |

M17未来vMSE→X-L1的本次总分差为-0.1029分。直接X-L1去掉X→v转换中的sigma除法和原时间权重，未来loss系数仍为1；不能把两种训练loss的原始数值直接比较。该对照为半量训练，不与全量A28的94.1422相减解释loss效应。

### D8轨迹loss权重：全量A28的0.5与1.0

两行保持human轨迹X-L1、H＋D8未来监督及预测Register输入Scorer。基线复用S01已完成的同口径测试，不重复跑。

| D8轨迹权重 | NC | DAC | EP | TTC | PDMS | Δ对BF16 A28 | 来源 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0.5（A28主基线） | 98.8474 | 98.7980 | 91.9610 | 96.0728 | 94.1422 | +0.0000 | [S01][r-a28_repeat_last] |
| 1.0 | 98.6415 | 98.7156 | 91.7500 | 95.8505 | 93.8752 | -0.2669 | [GF-a28_d8_weight1][r-loss-gf_a28_d8_weight1_last] |

将D8轨迹项权重从0.5改为1.0，本次PDMS变化-0.2669分；未来loss范围和权重保持原样。它检验辅助轨迹项的相对权重，不是增加GT数量。

### 同一权重：原FP32／10步与BF16／2步

Δ＝本次−原FP32，单位为PDMS百分点。精度、注意力实现和去噪步数同时改变，不将此差值归为单独BF16误差；上面的loss效应使用同一种BF16推理配置计算。

| 实验 | 原FP32 PDMS | 本次BF16 PDMS | Δ本次−原FP32 | 原FP32 CSV | 本次结果 |
| --- | ---: | ---: | ---: | --- | --- |
| H vMSE＋0.5 D8 vMSE | 92.6680 | 92.6237 | -0.0442 | [CSV][fp32-loss-a22_last] | [A22][r-loss-a22_last] |
| H vMSE＋0.5 D8 X-L1 | 93.3375 | 93.1265 | -0.2110 | [CSV][fp32-loss-a21_last] | [A21][r-loss-a21_last] |
| H X-L1＋0.5 D8 X-L1（历史A23同一权重） | 93.9745 | 93.9607 | -0.0138 | [CSV][fp32-loss-a23_last] | [A23][r-loss-a23_last] |
| M17半量基线：Register vMSE | 93.5212 | 93.6594 | +0.1382 | [CSV][fp32-loss-m17_baseline_last] | [M17-baseline][r-loss-m17_baseline_last] |
| M17半量：Register X-L1 | 93.6052 | 93.5564 | -0.0487 | [CSV][fp32-loss-m17_register_l1_last] | [M17-register_l1][r-loss-m17_register_l1_last] |
| A28 D8轨迹权重1.0 | 93.9214 | 93.8752 | -0.0462 | [CSV][fp32-loss-gf_a28_d8_weight1_last] | [GF-a28_d8_weight1][r-loss-gf_a28_d8_weight1_last] |

每组保留8卡严格权重恢复记录、首个真实场景的BF16／Flash／2次DiT调用验证、seed协议和完整CSV。本次使用已完成论文复测的冻结兼容源码；测试禁止调用未来GT教师编码。A22保留完整预测，将耗时的线程评分切换为8个独立CPU进程；3个真实场景的所有评分分项与串行结果差异均不超过1e-12，最终只引用完整并行CSV。后续组也使用8个CPU评分进程，权重、预测与NAVSIM评分逻辑保持相同。原始配置与成绩见[本地完成报告](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/loss_bf16_flash2_local_20261123/REPORT.md)和[最终核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/loss_bf16_flash2_local_20261123/final_audit.json)。新增的是6项既有checkpoint的推理记录，不是6次训练。

## 补充消融：DiT预训练、容量与原生Wan骨干（2026-11-23）

| 消融配置 | DiT初始化 | hidden／FFN | 层数／heads×head_dim | NC | DAC | EP | TTC | PDMS | Δ对BF16 A28 | 来源 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A28主基线 | 转换后Wan2.2预训练 | 256／1024 | 30／24×128 | 98.8474 | 98.7980 | 91.9610 | 96.0728 | 94.1422 | +0.0000 | [S01][r-a28_repeat_last] |
| 256宽随机DiT | 随机 | 256／1024 | 30／24×128 | 98.5345 | 98.4851 | 91.7743 | 95.5294 | 93.6006 | -0.5416 | [S61][r-a28_no_dit_pretrain_last] |
| 1024宽预训练DiT | 对应的转换后Wan2.2预训练 | 1024／4096 | 30／24×128 | 98.7239 | 98.7156 | 91.5353 | 95.6364 | 93.7115 | -0.4307 | [S62][r-a28_dit1024_pretrained_last] |
| 原生Wan2.1 1.3B＋DINOv3 | 原生Wan2.1-T2V-1.3B预训练 | 1536／8960 | 30／12×128 | 98.9256 | 98.8968 | 90.1061 | 96.2951 | 93.5182 | -0.6239 | [S63][r-wan21_1p3b_repeat_last] |

256宽随机组只取消DiT预训练，DINOv3视觉预训练仍保留。在这份训练与测试下，预训练256宽A28高出随机组0.5416分。1024宽预训练组仍低于256宽主基线0.4307分，当前结果没有显示扩大hidden／FFN带来总分收益；1024宽组比随机256宽组高+0.1109分，但同时改变初始化与容量，不能作为纯宽度增益。

原生Wan2.1＋DINOv3为93.5182，较转换后Wan2.2的A28低0.6239分。其NC／DAC／TTC分别为98.9256／98.8968／96.2951，EP为90.1061，比A28低1.8548；总分下降伴随进度下降，安全子指标没有一致下降。这一行同时更换预训练来源、骨干维度与适配层，不是单独改变参数量的对照。它是11月20日独立重训的repeat，历史首次原生Wan实验仍单独保留。

## Table 5：视觉编码器／未来表征空间

以下顺序与论文一致。Patch均按相应配置池化为每帧4个未来token。

| Encoder（论文行名） | Future representation | Checkpoint | NC | DAC | EP | TTC | PDMS | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V-JEPA2 | Patch | last | 98.9914 | 98.6333 | 85.2915 | 96.1880 | 91.3431 | [S21][r-a28_vjepa2_both_ema_patch4_last] |
| SAM1 | Patch | last | 98.9667 | 98.5427 | 88.2142 | 96.1139 | 92.5078 | [S22][r-a28_sam1_both_ema_patch4_last] |
| SAM3 | Patch | last | 98.9997 | 98.6909 | 89.5316 | 96.2127 | 93.1371 | [S23][r-a28_sam3_both_ema_patch4_last] |
| Wan2.2 VAE | Patch | last | 98.6950 | 98.7239 | 91.6895 | 95.6364 | 93.7734 | [S24][r-a28_vae_patch4_last] |
| Wan2.2 VAE（双端冻结） | Patch | last | 97.6865 | 94.0227 | 71.7972 | 93.1665 | 81.8099 | [S25][r-a28_vae_both_frozen_patch4_last] |
| DINOv2 | Patch | last | 98.8844 | 98.5427 | 91.8109 | 95.6611 | 93.7718 | [S26][r-a28_dinov2_ema_patch4_last] |
| DINOv2 | Register | last | 98.9503 | 98.6909 | 92.0106 | 95.6529 | 93.9046 | [S27][r-a28_dinov2_ema_repeat_last] |
| DINOv3 | Patch | last | 98.7774 | 98.7650 | 91.7688 | 95.7023 | 93.8517 | [S28][r-a28_dino_patch4_last] |
| DINOv3 | Register | last | 98.8474 | 98.7980 | 91.9610 | 96.0728 | 94.1422 | [S01][r-a28_repeat_last] |

VAE行的实际配置为**当前端 DINOv3 LoRA＋未来端冻结 Wan2.2 VAE**，与论文源文件中的 TODO 备注一致。其余相应双端视觉替换行沿用各自训练配置；未来原生Register与Patch池化分别标明。

双端冻结VAE补测保留官方640维单头Math SDPA；Joint DiT的Self/Cross Attention与Scorer使用BF16＋Flash，去噪2步、seed2。

### 补充消融：同一Wan2.1骨干下，DINO与双端冻结VAE（2026-11-23）

| 相同原生Wan2.1 DiT下的配置 | 当前编码／更新 | 未来目标／更新 | NC | DAC | EP | TTC | PDMS | Δ对同骨干DINO | 来源 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| DINOv3方案 | ViT-L Q/V LoRA32 | EMA原生Register，1024维 | 98.9256 | 98.8968 | 90.1061 | 96.2951 | 93.5182 | +0.0000 | [S63][r-wan21_1p3b_repeat_last] |
| 双端Wan2.1 VAE | 冻结VAE＋可训练neck | 冻结VAE、2×2 patch读出，16维 | 97.9788 | 92.8454 | 67.4524 | 93.4958 | 79.5999 | -13.9183 | [S64][r-a28_wan21_1p3b_vae_both_frozen_patch4_last] |

同一原生Wan2.1 DiT下，双端冻结VAE从DINO方案的93.5182降到79.5999，差值-13.9183分；EP从90.1061降到67.4524（-22.6537），DAC从98.8968降到92.8454（-6.0514），TTC也下降2.7993。这反映出推进和可行驶区域合规同时受损。

改动覆盖当前视觉与未来目标两端：DINO LoRA／EMA换为冻结VAE，当前网格3024→12096，未来原生Register换为2×2 latent池化，目标宽度1024→16。它检验整套双端VAE替换，不能把差值单独归因于未来Teacher。每个未来时间位置仍独立编码，没有时间池化。

Wan2.1 VAE保留官方**384维单头BF16 Math SDPA**；DiT和Scorer为BF16＋Flash，Flow去噪2步。上表已有Wan2.2双端VAE的官方例外是**640维**，两者不能混写。Wan2.2双端VAE的81.8099与本组79.5999同时跨DiT／VAE结构及目标几何，不能用作只切换VAE代际的对照。

## Table 6：当前／未来编码器更新策略

### 论文对应 checkpoint

LoRA＋Frozen使用论文对应的最新重跑第16轮；Shared为当前ViT实时权重编码未来，未来编码不回传梯度。

| Semantic encoder | Teacher encoder | Checkpoint | NC | DAC | EP | TTC | PDMS | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LoRA | Frozen | 第16轮 | 98.9420 | 98.7733 | 89.9701 | 95.9987 | 93.2831 | [S29][r-a28_frozen_future_repeat_epoch16] |
| LoRA | Shared | last | 98.8721 | 98.7897 | 91.9336 | 95.9493 | 94.0793 | [S30][r-a28_shared_vit_last] |
| LoRA | EMA | last | 98.8474 | 98.7980 | 91.9610 | 96.0728 | 94.1422 | [S01][r-a28_repeat_last] |
| Full | Frozen | last | 97.4395 | 96.7314 | 87.4218 | 92.2032 | 89.3075 | [S31][r-a28_full_vit_frozen_future_last] |
| Full | EMA | last | 96.8920 | 97.9335 | 92.0899 | 91.4622 | 91.5121 | [S32][r-a28_full_vit_ema_last] |

### 全部使用 last 的对照

| Semantic encoder | Teacher encoder | Checkpoint | NC | DAC | EP | TTC | PDMS | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LoRA | Frozen | last | 98.7815 | 98.7074 | 91.8225 | 95.6858 | 93.8578 | [S33][r-a28_frozen_future_repeat_last] |
| LoRA | Shared | last | 98.8721 | 98.7897 | 91.9336 | 95.9493 | 94.0793 | [S30][r-a28_shared_vit_last] |
| LoRA | EMA | last | 98.8474 | 98.7980 | 91.9610 | 96.0728 | 94.1422 | [S01][r-a28_repeat_last] |
| Full | Frozen | last | 97.4395 | 96.7314 | 87.4218 | 92.2032 | 89.3075 | [S31][r-a28_full_vit_frozen_future_last] |
| Full | EMA | last | 96.8920 | 97.9335 | 92.0899 | 91.4622 | 91.5121 | [S32][r-a28_full_vit_ema_last] |

## Table 7：DINOv3 编码器大小

### 论文对应 checkpoint

ViT-S、ViT-B按论文对应第18轮列出；当前端与未来端同时替换编码器。

| Encoder | Checkpoint | NC | DAC | EP | TTC | PDMS | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ViT-S/16 | 第18轮 | 99.0614 | 98.7650 | 88.9560 | 95.9081 | 92.8378 | [S34][r-a28_dinov3_vits_ema_epoch18] |
| ViT-B/16 | 第18轮 | 98.9709 | 98.5921 | 89.0234 | 96.7067 | 93.0561 | [S35][r-a28_dinov3_vitb_ema_epoch18] |
| ViT-L/16 | last | 98.8474 | 98.7980 | 91.9610 | 96.0728 | 94.1422 | [S01][r-a28_repeat_last] |

### 全部使用 last 的对照

| Encoder | Checkpoint | NC | DAC | EP | TTC | PDMS | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ViT-S/16 | last | 98.9132 | 98.8474 | 90.1975 | 96.0316 | 93.4145 | [S36][r-a28_dinov3_vits_ema_last] |
| ViT-B/16 | last | 98.8474 | 98.6333 | 90.6793 | 95.9081 | 93.4511 | [S37][r-a28_dinov3_vitb_ema_last] |
| ViT-L/16 | last | 98.8474 | 98.7980 | 91.9610 | 96.0728 | 94.1422 | [S01][r-a28_repeat_last] |

### 新增：ViT-S第19–24轮逐checkpoint复测

按用户确认测19、20、21、22、23、24轮，共六份；与上面的论文第18轮及last（第25轮）分列。

| 训练轮次 | Checkpoint | NC | DAC | EP | TTC | PDMS | 状态 | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 第19轮 | 第19轮 | 98.9544 | 98.7156 | 89.3246 | 96.3115 | 93.1073 | 已完成 | [S38][r-vits_epoch19] |
| 第20轮 | 第20轮 | 98.9173 | 98.9544 | 89.2701 | 96.2292 | 93.1946 | 已完成 | [S39][r-vits_epoch20] |
| 第21轮 | 第21轮 | 99.0203 | 98.9132 | 89.9207 | 96.4680 | 93.5522 | 已完成 | [S40][r-vits_epoch21] |
| 第22轮 | 第22轮 | 98.8721 | 99.0038 | 90.5459 | 95.6776 | 93.4848 | 已完成 | [S41][r-vits_epoch22] |
| 第23轮 | 第23轮 | 98.9914 | 98.9791 | 89.9423 | 96.4186 | 93.5508 | 已完成 | [S42][r-vits_epoch23] |
| 第24轮 | 第24轮 | 98.9667 | 98.8803 | 90.2393 | 95.9822 | 93.4459 | 已完成 | [S43][r-vits_epoch24] |

## Table 8：每帧未来 Register 个数

### 按用户确认的论文行对应 checkpoint

Register＝1按之前确认使用**最新重跑第18轮**。原论文93.4／TTC97.0没有对应正式CSV，此处使用该权重的实际复测值。未来8帧，Tokens为未来分支总token数。

| Registers / frame | Future tokens | Checkpoint | NC | DAC | EP | TTC | PDMS | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 8 | 第18轮 | 98.8762 | 98.9626 | 91.4037 | 95.7188 | 93.8417 | [S44][r-a28_register_avg1_repeat_epoch18] |
| 2 | 16 | last | 98.7568 | 98.7486 | 91.8500 | 95.7846 | 93.9208 | [S45][r-a28_register_avg2_last] |
| 4 | 32 | last | 98.8474 | 98.7980 | 91.9610 | 96.0728 | 94.1422 | [S01][r-a28_repeat_last] |

### 全部使用 last 的对照

| Registers / frame | Future tokens | Checkpoint | NC | DAC | EP | TTC | PDMS | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 8 | last | 98.7691 | 98.9050 | 91.9954 | 95.4388 | 93.9350 | [S46][r-a28_register_avg1_repeat_last] |
| 2 | 16 | last | 98.7568 | 98.7486 | 91.8500 | 95.7846 | 93.9208 | [S45][r-a28_register_avg2_last] |
| 4 | 32 | last | 98.8474 | 98.7980 | 91.9610 | 96.0728 | 94.1422 | [S01][r-a28_repeat_last] |

### 补充消融：Register顺序与Action/Register Self-attention mask

这三组属于全量navtrain、预训练A28＋原continuous RoPE消融；都保留未来预测和Scorer读取预测Register。BF16＋Flash分组计算保持各自原mask。原论文没有单独的mask表，因此放在Table 8的token消融之后。

| 顺序／mask | Action读Register | Register读Action | Checkpoint | NC | DAC | EP | TTC | PDMS | 状态 | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Action前置（A28默认） | 否 | 是 | last | 98.8474 | 98.7980 | 91.9610 | 96.0728 | 94.1422 | 已完成 | [S01][r-a28_repeat_last] |
| Register前置 | 否 | 是 | last | 98.7239 | 98.7486 | 91.8870 | 95.3977 | 93.7869 | 已完成 | [S47][r-a28_register_first_last] |
| 双向可见 | 是 | 是 | last | 98.9215 | 98.9297 | 91.9718 | 95.9822 | 94.1961 | 已完成 | [S48][r-a28_bidirectional_last] |
| 双向隔离 | 否 | 否 | last | 98.8762 | 98.7897 | 92.0220 | 95.8917 | 94.0952 | 已完成 | [S49][r-a28_block_diagonal_last] |

Register前置仍保留Register读Action的单向通路；原连续RoPE相位随token顺序改变。双向可见与双向隔离仅改变两类token间可见性。这三组不能当成Scorer不读Register的A27。

## Fig. 5(a)：Proposal 个数 M

下列PDMS来自各组自己的 last checkpoint，保持论文16、32、64、128、256的顺序。

| M | Checkpoint | NC | DAC | EP | TTC | PDMS | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | last | 98.7980 | 98.2463 | 89.9750 | 95.5870 | 92.8056 | [S50][r-a28_proposals16_last] |
| 32 | last | 98.7527 | 98.4769 | 90.8993 | 95.6117 | 93.3080 | [S51][r-a28_proposals32_last] |
| 64 | last | 98.8474 | 98.7980 | 91.9610 | 96.0728 | 94.1422 | [S01][r-a28_repeat_last] |
| 128 | last | 98.7527 | 98.8968 | 92.4727 | 95.6035 | 94.2027 | [S52][r-a28_proposals128_last] |
| 256 | last | 98.9338 | 98.9462 | 92.7456 | 95.9740 | 94.5210 | [S53][r-a28_proposals256_last] |

### 已完成的本地组合优化时延

时延来自独立的本地A100测试：BF16＋Flash＋权重缓存/预转换＋原精度RoPE缓存＋QKV合并＋CUDA Graph。每组预热20次后测100次。上表PDMS使用BF16＋Flash＋2步配置；额外组合优化在每组10个真实样本上验证所有输出逐位一致。

| M | 整模型 ms | ViT ms | Joint采样（2步）ms | Scorer ms | FPS |
| --- | --- | --- | --- | --- | --- |
| 16 | 94.1992 | 32.1171 | 56.3190 | 5.7773 | 10.6158 |
| 32 | 125.3162 | 31.9504 | 87.1640 | 5.6107 | 7.9798 |
| 64 | 187.1890 | 31.8031 | 149.2464 | 5.7519 | 5.3422 |
| 128 | 303.6758 | 31.8661 | 264.8337 | 5.7613 | 3.2930 |
| 256 | 537.8004 | 31.9045 | 499.2727 | 5.9866 | 1.8594 |

模块为独立插桩轮次，有少量开销。Joint采样含图外噪声、输入复制、图内K/V构建及两步DiT。完整记录：[本地时延报告](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_proposal_exact_graph_flash2_local_20261117_124811/TIMING_RESULTS.md)。

## Fig. 5(b)：监督的额外轨迹数 K

按论文K＝2、4、8的顺序列出；每组另有human GT。D32放在附加行，K与Proposal数M分别表示监督数量和候选数量。

| K | Checkpoint | NC | DAC | EP | TTC | PDMS | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | last | 98.8432 | 98.8803 | 89.9681 | 95.7270 | 93.2079 | [S54][r-a28_diverse2_last] |
| 4 | last | 98.8021 | 98.7486 | 91.8426 | 95.6611 | 93.8881 | [S55][r-a28_diverse4_last] |
| 8 | last | 98.8474 | 98.7980 | 91.9610 | 96.0728 | 94.1422 | [S01][r-a28_repeat_last] |

### 扩展监督数量：K＝16、32

K＝16为本次新提交的last；K＝32保留此前已完成的统一配置复测。每组仍有human GT，M＝64。

| K | Checkpoint | NC | DAC | EP | TTC | PDMS | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | last | 98.8268 | 98.8556 | 92.2108 | 95.6364 | 94.1017 | [S56][r-diverse16_last] |
| 32 | last | 98.8474 | 98.7156 | 91.8306 | 95.7846 | 93.9314 | [S57][r-a28_diverse32_last] |

## Table 9：未来帧时间网格

动作轨迹始终为4秒、2Hz、8个pose；此处变化的是未来预测分支帧数与时域。

| Future grid | Checkpoint | NC | DAC | EP | TTC | PDMS | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4f, 2s, 2Hz | last | 98.6539 | 98.6827 | 91.6894 | 95.3977 | 93.6379 | [S58][r-a28_future_2s2hz_last] |
| 4f, 4s, 1Hz | last | 98.7980 | 98.6745 | 92.0144 | 95.5788 | 93.8653 | [S59][r-a28_future_4s1hz_last] |
| 8f, 4s, 2Hz | last | 98.8474 | 98.7980 | 91.9610 | 96.0728 | 94.1422 | [S01][r-a28_repeat_last] |

## 附录 Table 10：NAVSIM-v2 navtest，单阶段 EPDMS

附录使用首轮A28复现的 last，加原有NAVSIM-v2后处理排名权重（NC/DAC/DDC/TTC/EP/Comfort＝10/13/6/14/15/2）。这份checkpoint与Table 1及主要消融的A28重跑last分别记录。

| Method | NC | DAC | DDC | TLC | EP | TTC | LK | HC | EC | EPDMS | 状态 | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SA-WAM | 98.3287 | 99.3496 | 99.8189 | 99.4154 | 90.8476 | 98.2381 | 95.7929 | 98.1558 | 71.6833 | 90.3553 | 已完成 | [S60][r-a28_nav1_nav2ranking_last] |

## 补充消融：A28训练数据量，1/4／1/2／全量（2026-11-23）

| A28训练数据 | 训练场景 | 独立val场景 | 训练轮数 | Optimizer updates | NC | DAC | EP | TTC | PDMS | Δ对BF16全量 | 来源 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1/4 navtrain | 21,278 | 18,179 | 25 | 8,325 | 98.8844 | 98.4522 | 85.6872 | 95.8258 | 91.2172 | -2.9250 | [S68][r-quarter_a28_last] |
| 1/2 navtrain | 42,555 | 18,179 | 25 | 16,625 | 98.9379 | 98.6992 | 89.5119 | 96.2292 | 93.1452 | -0.9969 | [S69][r-half_a28_last] |
| 全量navtrain | 85,109 | 18,179 | 25 | 33,250 | 98.8474 | 98.7980 | 91.9610 | 96.0728 | 94.1422 | +0.0000 | [S01][r-a28_repeat_last] |

同一A28配方与BF16测试口径下，1/4→1/2→全量的PDMS为91.2172→93.1452→94.1422，增量分别为+1.9280、+0.9969分。EP同步从85.6872→89.5119→91.9610，而NC／DAC／TTC均保持较高水平，数据规模差异主要体现为推进能力提升。

1/4是既有半量的嵌套子集，保持978个训练log；三组使用相同18,179个独立val场景及完整navtest。固定25轮时，训练数据量、优化器与EMA更新次数、warmup和LR日程长度一起增加，因此这是同epoch预算的规模对照，不能分离纯数据效应与更多优化步骤。没有1/8 navtrain训练／复测记录；trainval的原val已参加训练，仍在Table 1单列。

## 新增9项：同权重原FP32与本次BF16推理对照

以下是同一最终checkpoint的两次推理结果，Δ＝本次−原FP32，单位为PDMS百分点。原Flow评测为FP32／10步，本次为BF16＋Flash／2步；双Query两次均仅一次直接前向。精度、注意力实现与Flow步数一起改变，表中差值不能单独称为“BF16误差”。

| 消融方向 | 实验 | 原FP32 PDMS | 本次BF16 PDMS | Δ本次−原FP32 | 实际DiT前向次数 | 原FP32 CSV | 本次结果 |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| DiT初始化 | 256宽随机DiT | 93.7497 | 93.6006 | -0.1491 | 2 | [CSV][fp32-a28_no_dit_pretrain_last] | [S61][r-a28_no_dit_pretrain_last] |
| DiT容量 | 1024宽预训练DiT | 93.8072 | 93.7115 | -0.0957 | 2 | [CSV][fp32-a28_dit1024_pretrained_last] | [S62][r-a28_dit1024_pretrained_last] |
| DiT骨干 | 原生Wan2.1 1.3B＋DINOv3 | 93.3512 | 93.5182 | +0.1671 | 2 | [CSV][fp32-wan21_1p3b_repeat_last] | [S63][r-wan21_1p3b_repeat_last] |
| 双端视觉／未来表征 | 原生Wan2.1 1.3B＋双端冻结VAE | 79.4953 | 79.5999 | +0.1046 | 2 | [CSV][fp32-a28_wan21_1p3b_vae_both_frozen_patch4_last] | [S64][r-a28_wan21_1p3b_vae_both_frozen_patch4_last] |
| 生成／Query监督 | Action Flow＋Register Query L1 | 93.8044 | 93.6782 | -0.1261 | 2 | [CSV][fp32-a28_register_query_l1_last] | [S65][r-a28_register_query_l1_last] |
| 生成／Query监督 | Action Query L1＋Register Flow | 93.8881 | 93.8543 | -0.0338 | 2 | [CSV][fp32-a28_action_query_l1_last] | [S66][r-a28_action_query_l1_last] |
| 生成／Query监督 | Action／Register双Query L1 | 93.8164 | 93.8525 | +0.0361 | 1 | [CSV][fp32-a28_both_query_l1_last] | [S67][r-a28_both_query_l1_last] |
| 训练数据量 | 1/4 navtrain A28 | 91.2330 | 91.2172 | -0.0158 | 2 | [CSV][fp32-quarter_a28_last] | [S68][r-quarter_a28_last] |
| 训练数据量 | 1/2 navtrain A28 | 93.2537 | 93.1452 | -0.1085 | 2 | [CSV][fp32-half_a28_last] | [S69][r-half_a28_last] |

九组变化范围为-0.1491至+0.1671分；本批没有出现与双端VAE替换、1/4数据量消融同量级的推理成绩变化。

原先排队的9个DLC已停止，以上使用本地单机8张A100 80GB完成。每组恢复自己的第25轮完整权重，保持冻结源码、逐场景seed2和64候选；九组CSV与原FP32、S01基线的12,146个场景集合完全相同，全部唯一、valid且指标有限。原始证据见[本地完成报告](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/REPORT.md)、[逐组核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/final_audit.json)；各行完整权重和CSV在S61—S69索引中列出。

1024宽组仅对完整预测中因文件句柄不足而失败的35个Oracle评分重新计算，保留原12,111个成功评分，最终引用`score_recovery/complete_navtest.csv`。Wan2.1双端VAE使用提高文件句柄上限、减少CPU加载／评分进程后的完整重测CSV；这些恢复调整不改变权重、候选或模型计算。原失败／不完整CSV不进入均值。

## 已完成的75项复测与原始结果索引

指标列区分NAVSIM-v1 PDMS与NAVSIM-v2 EPDMS。独立重复测试的同一checkpoint分别列出测试CSV；未完成任务的链接见各表。

| 编号 | 论文位置 | 实验标识 | Checkpoint角色 | 指标 | 成绩 | 权重 | 原始结果 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S01 | Table1, Table4, Table5, Table6, Table7, Table8, Table9, Fig5a, Fig5b | `a28_repeat_last` | last | NAVSIM-v1 PDMS | 94.1422 | [checkpoint][k-a28_repeat_last] | [CSV][csv-a28_repeat_last] |
| S02 | Table1 | `a28_trainval_last` | last | NAVSIM-v1 PDMS | 94.7288 | [checkpoint][k-a28_trainval_last] | [CSV][csv-a28_trainval_last] |
| S03 | Table1 | `trainval_epoch21` | 第21轮 | NAVSIM-v1 PDMS | 94.2537 | [checkpoint][k-trainval_epoch21] | [CSV][csv-trainval_epoch21] |
| S04 | Table1 | `trainval_epoch22` | 第22轮 | NAVSIM-v1 PDMS | 94.5261 | [checkpoint][k-trainval_epoch22] | [CSV][csv-trainval_epoch22] |
| S05 | Table1 | `trainval_epoch23` | 第23轮 | NAVSIM-v1 PDMS | 94.6903 | [checkpoint][k-trainval_epoch23] | [CSV][csv-trainval_epoch23] |
| S06 | Table1 | `trainval_epoch24` | 第24轮 | NAVSIM-v1 PDMS | 94.6714 | [checkpoint][k-trainval_epoch24] | [CSV][csv-trainval_epoch24] |
| S07 | Table1 | `trainval_last` | last | NAVSIM-v1 PDMS | 94.7288 | [checkpoint][k-trainval_last] | [CSV][csv-trainval_last] |
| S08 | Table2 | `a28_nav2_official_last` | last | NAVSIM-v1 PDMS | 90.3347 | [checkpoint][k-a28_nav2_official_last] | [CSV][csv-a28_nav2_official_last] |
| S09 | Table2 | `navhard_epoch06` | 第6轮 | NAVSIM-v2 EPDMS | 46.8738 | [checkpoint][k-navhard_epoch06] | [CSV][csv-navhard_epoch06] |
| S10 | Table2 | `navhard_epoch07` | 第7轮 | NAVSIM-v2 EPDMS | 46.5020 | [checkpoint][k-navhard_epoch07] | [CSV][csv-navhard_epoch07] |
| S11 | Table2 | `navhard_epoch08` | 第8轮 | NAVSIM-v2 EPDMS | 48.9635 | [checkpoint][k-navhard_epoch08] | [CSV][csv-navhard_epoch08] |
| S12 | Table2 | `navhard_epoch09` | 第9轮 | NAVSIM-v2 EPDMS | 48.5152 | [checkpoint][k-navhard_epoch09] | [CSV][csv-navhard_epoch09] |
| S13 | Table2 | `navhard_last` | last | NAVSIM-v2 EPDMS | 49.3475 | [checkpoint][k-navhard_last] | [CSV][csv-navhard_last] |
| S14 | Table4 | `a28_human_only_no_future_last` | last | NAVSIM-v1 PDMS | 92.6523 | [checkpoint][k-a28_human_only_no_future_last] | [CSV][csv-a28_human_only_no_future_last] |
| S15 | Table4 | `a23_epoch17` | 第17轮 | NAVSIM-v1 PDMS | 93.3794 | [checkpoint][k-a23_epoch17] | [CSV][csv-a23_epoch17] |
| S16 | Table4 | `a29_epoch17` | 第17轮 | NAVSIM-v1 PDMS | 93.2371 | [checkpoint][k-a29_epoch17] | [CSV][csv-a29_epoch17] |
| S17 | Table4 | `a30_last` | last | NAVSIM-v1 PDMS | 93.9609 | [checkpoint][k-a30_last] | [CSV][csv-a30_last] |
| S18 | Table4 | `a27_repeat_last` | last | NAVSIM-v1 PDMS | 93.8554 | [checkpoint][k-a27_repeat_last] | [CSV][csv-a27_repeat_last] |
| S19 | Table4 | `a23_last` | last | NAVSIM-v1 PDMS | 93.7828 | [checkpoint][k-a23_last] | [CSV][csv-a23_last] |
| S20 | Table4 | `a29_last` | last | NAVSIM-v1 PDMS | 93.9091 | [checkpoint][k-a29_last] | [CSV][csv-a29_last] |
| S21 | Table5 | `a28_vjepa2_both_ema_patch4_last` | last | NAVSIM-v1 PDMS | 91.3431 | [checkpoint][k-a28_vjepa2_both_ema_patch4_last] | [CSV][csv-a28_vjepa2_both_ema_patch4_last] |
| S22 | Table5 | `a28_sam1_both_ema_patch4_last` | last | NAVSIM-v1 PDMS | 92.5078 | [checkpoint][k-a28_sam1_both_ema_patch4_last] | [CSV][csv-a28_sam1_both_ema_patch4_last] |
| S23 | Table5 | `a28_sam3_both_ema_patch4_last` | last | NAVSIM-v1 PDMS | 93.1371 | [checkpoint][k-a28_sam3_both_ema_patch4_last] | [CSV][csv-a28_sam3_both_ema_patch4_last] |
| S24 | Table5 | `a28_vae_patch4_last` | last | NAVSIM-v1 PDMS | 93.7734 | [checkpoint][k-a28_vae_patch4_last] | [CSV][csv-a28_vae_patch4_last] |
| S25 | Table5 | `a28_vae_both_frozen_patch4_last` | last | NAVSIM-v1 PDMS | 81.8099 | [checkpoint][k-a28_vae_both_frozen_patch4_last] | [CSV][csv-a28_vae_both_frozen_patch4_last] |
| S26 | Table5 | `a28_dinov2_ema_patch4_last` | last | NAVSIM-v1 PDMS | 93.7718 | [checkpoint][k-a28_dinov2_ema_patch4_last] | [CSV][csv-a28_dinov2_ema_patch4_last] |
| S27 | Table5 | `a28_dinov2_ema_repeat_last` | last | NAVSIM-v1 PDMS | 93.9046 | [checkpoint][k-a28_dinov2_ema_repeat_last] | [CSV][csv-a28_dinov2_ema_repeat_last] |
| S28 | Table5 | `a28_dino_patch4_last` | last | NAVSIM-v1 PDMS | 93.8517 | [checkpoint][k-a28_dino_patch4_last] | [CSV][csv-a28_dino_patch4_last] |
| S29 | Table6 | `a28_frozen_future_repeat_epoch16` | 第16轮 | NAVSIM-v1 PDMS | 93.2831 | [checkpoint][k-a28_frozen_future_repeat_epoch16] | [CSV][csv-a28_frozen_future_repeat_epoch16] |
| S30 | Table6 | `a28_shared_vit_last` | last | NAVSIM-v1 PDMS | 94.0793 | [checkpoint][k-a28_shared_vit_last] | [CSV][csv-a28_shared_vit_last] |
| S31 | Table6 | `a28_full_vit_frozen_future_last` | last | NAVSIM-v1 PDMS | 89.3075 | [checkpoint][k-a28_full_vit_frozen_future_last] | [CSV][csv-a28_full_vit_frozen_future_last] |
| S32 | Table6 | `a28_full_vit_ema_last` | last | NAVSIM-v1 PDMS | 91.5121 | [checkpoint][k-a28_full_vit_ema_last] | [CSV][csv-a28_full_vit_ema_last] |
| S33 | Table6 | `a28_frozen_future_repeat_last` | last | NAVSIM-v1 PDMS | 93.8578 | [checkpoint][k-a28_frozen_future_repeat_last] | [CSV][csv-a28_frozen_future_repeat_last] |
| S34 | Table7 | `a28_dinov3_vits_ema_epoch18` | 第18轮 | NAVSIM-v1 PDMS | 92.8378 | [checkpoint][k-a28_dinov3_vits_ema_epoch18] | [CSV][csv-a28_dinov3_vits_ema_epoch18] |
| S35 | Table7 | `a28_dinov3_vitb_ema_epoch18` | 第18轮 | NAVSIM-v1 PDMS | 93.0561 | [checkpoint][k-a28_dinov3_vitb_ema_epoch18] | [CSV][csv-a28_dinov3_vitb_ema_epoch18] |
| S36 | Table7 | `a28_dinov3_vits_ema_last` | last | NAVSIM-v1 PDMS | 93.4145 | [checkpoint][k-a28_dinov3_vits_ema_last] | [CSV][csv-a28_dinov3_vits_ema_last] |
| S37 | Table7 | `a28_dinov3_vitb_ema_last` | last | NAVSIM-v1 PDMS | 93.4511 | [checkpoint][k-a28_dinov3_vitb_ema_last] | [CSV][csv-a28_dinov3_vitb_ema_last] |
| S38 | Table7 | `vits_epoch19` | 第19轮 | NAVSIM-v1 PDMS | 93.1073 | [checkpoint][k-vits_epoch19] | [CSV][csv-vits_epoch19] |
| S39 | Table7 | `vits_epoch20` | 第20轮 | NAVSIM-v1 PDMS | 93.1946 | [checkpoint][k-vits_epoch20] | [CSV][csv-vits_epoch20] |
| S40 | Table7 | `vits_epoch21` | 第21轮 | NAVSIM-v1 PDMS | 93.5522 | [checkpoint][k-vits_epoch21] | [CSV][csv-vits_epoch21] |
| S41 | Table7 | `vits_epoch22` | 第22轮 | NAVSIM-v1 PDMS | 93.4848 | [checkpoint][k-vits_epoch22] | [CSV][csv-vits_epoch22] |
| S42 | Table7 | `vits_epoch23` | 第23轮 | NAVSIM-v1 PDMS | 93.5508 | [checkpoint][k-vits_epoch23] | [CSV][csv-vits_epoch23] |
| S43 | Table7 | `vits_epoch24` | 第24轮 | NAVSIM-v1 PDMS | 93.4459 | [checkpoint][k-vits_epoch24] | [CSV][csv-vits_epoch24] |
| S44 | Table8 | `a28_register_avg1_repeat_epoch18` | 第18轮 | NAVSIM-v1 PDMS | 93.8417 | [checkpoint][k-a28_register_avg1_repeat_epoch18] | [CSV][csv-a28_register_avg1_repeat_epoch18] |
| S45 | Table8 | `a28_register_avg2_last` | last | NAVSIM-v1 PDMS | 93.9208 | [checkpoint][k-a28_register_avg2_last] | [CSV][csv-a28_register_avg2_last] |
| S46 | Table8 | `a28_register_avg1_repeat_last` | last | NAVSIM-v1 PDMS | 93.9350 | [checkpoint][k-a28_register_avg1_repeat_last] | [CSV][csv-a28_register_avg1_repeat_last] |
| S47 | A28 token order / mask | `a28_register_first_last` | last | NAVSIM-v1 PDMS | 93.7869 | [checkpoint][k-a28_register_first_last] | [CSV][csv-a28_register_first_last] |
| S48 | A28 token order / mask | `a28_bidirectional_last` | last | NAVSIM-v1 PDMS | 94.1961 | [checkpoint][k-a28_bidirectional_last] | [CSV][csv-a28_bidirectional_last] |
| S49 | A28 token order / mask | `a28_block_diagonal_last` | last | NAVSIM-v1 PDMS | 94.0952 | [checkpoint][k-a28_block_diagonal_last] | [CSV][csv-a28_block_diagonal_last] |
| S50 | Fig5a | `a28_proposals16_last` | last | NAVSIM-v1 PDMS | 92.8056 | [checkpoint][k-a28_proposals16_last] | [CSV][csv-a28_proposals16_last] |
| S51 | Fig5a | `a28_proposals32_last` | last | NAVSIM-v1 PDMS | 93.3080 | [checkpoint][k-a28_proposals32_last] | [CSV][csv-a28_proposals32_last] |
| S52 | Fig5a | `a28_proposals128_last` | last | NAVSIM-v1 PDMS | 94.2027 | [checkpoint][k-a28_proposals128_last] | [CSV][csv-a28_proposals128_last] |
| S53 | Fig5a | `a28_proposals256_last` | last | NAVSIM-v1 PDMS | 94.5210 | [checkpoint][k-a28_proposals256_last] | [CSV][csv-a28_proposals256_last] |
| S54 | Fig5b | `a28_diverse2_last` | last | NAVSIM-v1 PDMS | 93.2079 | [checkpoint][k-a28_diverse2_last] | [CSV][csv-a28_diverse2_last] |
| S55 | Fig5b | `a28_diverse4_last` | last | NAVSIM-v1 PDMS | 93.8881 | [checkpoint][k-a28_diverse4_last] | [CSV][csv-a28_diverse4_last] |
| S56 | Fig5b K16 | `diverse16_last` | last | NAVSIM-v1 PDMS | 94.1017 | [checkpoint][k-diverse16_last] | [CSV][csv-diverse16_last] |
| S57 | D32 additional | `a28_diverse32_last` | last | NAVSIM-v1 PDMS | 93.9314 | [checkpoint][k-a28_diverse32_last] | [CSV][csv-a28_diverse32_last] |
| S58 | Table9 | `a28_future_2s2hz_last` | last | NAVSIM-v1 PDMS | 93.6379 | [checkpoint][k-a28_future_2s2hz_last] | [CSV][csv-a28_future_2s2hz_last] |
| S59 | Table9 | `a28_future_4s1hz_last` | last | NAVSIM-v1 PDMS | 93.8653 | [checkpoint][k-a28_future_4s1hz_last] | [CSV][csv-a28_future_4s1hz_last] |
| S60 | Appendix Table10 | `a28_nav1_nav2ranking_last` | last | NAVSIM-v1 PDMS | 93.9900 | [checkpoint][k-a28_nav1_nav2ranking_last] | [CSV][csv-a28_nav1_nav2ranking_last] |
| S61 | DiT初始化补充消融 | `a28_no_dit_pretrain_last` | last（第25轮） | NAVSIM-v1 PDMS | 93.6006 | [checkpoint][k-a28_no_dit_pretrain_last] | [CSV][csv-a28_no_dit_pretrain_last] |
| S62 | DiT容量补充消融 | `a28_dit1024_pretrained_last` | last（第25轮） | NAVSIM-v1 PDMS | 93.7115 | [checkpoint][k-a28_dit1024_pretrained_last] | [CSV][csv-a28_dit1024_pretrained_last] |
| S63 | DiT骨干补充消融 | `wan21_1p3b_repeat_last` | last（第25轮） | NAVSIM-v1 PDMS | 93.5182 | [checkpoint][k-wan21_1p3b_repeat_last] | [CSV][csv-wan21_1p3b_repeat_last] |
| S64 | 双端视觉／未来表征补充消融 | `a28_wan21_1p3b_vae_both_frozen_patch4_last` | last（第25轮） | NAVSIM-v1 PDMS | 79.5999 | [checkpoint][k-a28_wan21_1p3b_vae_both_frozen_patch4_last] | [CSV][csv-a28_wan21_1p3b_vae_both_frozen_patch4_last] |
| S65 | 生成／Query监督补充消融 | `a28_register_query_l1_last` | last（第25轮） | NAVSIM-v1 PDMS | 93.6782 | [checkpoint][k-a28_register_query_l1_last] | [CSV][csv-a28_register_query_l1_last] |
| S66 | 生成／Query监督补充消融 | `a28_action_query_l1_last` | last（第25轮） | NAVSIM-v1 PDMS | 93.8543 | [checkpoint][k-a28_action_query_l1_last] | [CSV][csv-a28_action_query_l1_last] |
| S67 | 生成／Query监督补充消融 | `a28_both_query_l1_last` | last（第25轮） | NAVSIM-v1 PDMS | 93.8525 | [checkpoint][k-a28_both_query_l1_last] | [CSV][csv-a28_both_query_l1_last] |
| S68 | 训练数据量补充消融 | `quarter_a28_last` | last（第25轮） | NAVSIM-v1 PDMS | 91.2172 | [checkpoint][k-quarter_a28_last] | [CSV][csv-quarter_a28_last] |
| S69 | 训练数据量补充消融 | `half_a28_last` | last（第25轮） | NAVSIM-v1 PDMS | 93.1452 | [checkpoint][k-half_a28_last] | [CSV][csv-half_a28_last] |
| S70 | loss补充消融 | `a22_last` | last（第25轮） | NAVSIM-v1 PDMS | 92.6237 | [checkpoint][k-loss-a22_last] | [CSV][csv-loss-a22_last] |
| S71 | loss补充消融 | `a21_last` | last（第25轮） | NAVSIM-v1 PDMS | 93.1265 | [checkpoint][k-loss-a21_last] | [CSV][csv-loss-a21_last] |
| S72 | loss补充消融 | `historical_a23_last` | last（第25轮） | NAVSIM-v1 PDMS | 93.9607 | [checkpoint][k-loss-a23_last] | [CSV][csv-loss-a23_last] |
| S73 | loss补充消融 | `m17_baseline_last` | last（第25轮） | NAVSIM-v1 PDMS | 93.6594 | [checkpoint][k-loss-m17_baseline_last] | [CSV][csv-loss-m17_baseline_last] |
| S74 | loss补充消融 | `m17_register_l1_last` | last（第25轮） | NAVSIM-v1 PDMS | 93.5564 | [checkpoint][k-loss-m17_register_l1_last] | [CSV][csv-loss-m17_register_l1_last] |
| S75 | loss补充消融 | `gf_a28_d8_weight1_last` | last（第25轮） | NAVSIM-v1 PDMS | 93.8752 | [checkpoint][k-loss-gf_a28_d8_weight1_last] | [CSV][csv-loss-gf_a28_d8_weight1_last] |

NAVSIM-v2原始结果：[Table 2 navhard CSV](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_nav2_official_last/evaluation_v2_navhard/2026.11.17.13.05.41.csv)；[附录 navtest CSV](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_nav1_nav2ranking_last/evaluation_v2_navtest/2026.11.17.13.55.21.csv)

[r-a28_repeat_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_repeat_last/result.json
[k-a28_repeat_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_repeat/gapfill_a28_repeat_seed2_20261106_123415/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_repeat_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_repeat_last/evaluation/2026.11.17.12.43.58.csv
[r-a28_trainval_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_trainval_last/result.json
[k-a28_trainval_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_trainval/gapfill_a28_trainval_seed2_20261105_083126/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_trainval_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_trainval_last/evaluation/2026.11.17.12.42.31.csv
[r-trainval_epoch21]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/trainval_epoch21/result.json
[k-trainval_epoch21]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_trainval/gapfill_a28_trainval_seed2_20261105_083126/lightning_logs/version_0/checkpoints/epoch=20-step=33894.ckpt
[csv-trainval_epoch21]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/trainval_epoch21/evaluation/2026.11.17.14.42.52.csv
[r-trainval_epoch22]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/trainval_epoch22/result.json
[k-trainval_epoch22]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_trainval/gapfill_a28_trainval_seed2_20261105_083126/lightning_logs/version_0/checkpoints/epoch=21-step=35508.ckpt
[csv-trainval_epoch22]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/trainval_epoch22/evaluation/2026.11.17.14.43.40.csv
[r-trainval_epoch23]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/trainval_epoch23/result.json
[k-trainval_epoch23]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_trainval/gapfill_a28_trainval_seed2_20261105_083126/lightning_logs/version_0/checkpoints/epoch=22-step=37122.ckpt
[csv-trainval_epoch23]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/trainval_epoch23/evaluation/2026.11.17.14.43.21.csv
[r-trainval_epoch24]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/trainval_epoch24/result.json
[k-trainval_epoch24]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_trainval/gapfill_a28_trainval_seed2_20261105_083126/lightning_logs/version_0/checkpoints/epoch=23-step=38736.ckpt
[csv-trainval_epoch24]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/trainval_epoch24/evaluation/2026.11.17.14.42.03.csv
[r-trainval_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/trainval_last/result.json
[k-trainval_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_trainval/gapfill_a28_trainval_seed2_20261105_083126/lightning_logs/version_0/checkpoints/last.ckpt
[csv-trainval_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/trainval_last/evaluation/2026.11.17.14.41.58.csv
[r-a28_nav2_official_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_nav2_official_last/result.json
[k-a28_nav2_official_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/a28_navsim_v2/ke/training_drivoR_a28_nav2_official_10epochs/a28_nav2_seed2_64gpu_run1/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_nav2_official_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_nav2_official_last/evaluation/2026.11.17.12.44.34.csv
[r-navhard_epoch06]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/navhard_epoch06/result.json
[k-navhard_epoch06]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/a28_navsim_v2/ke/training_drivoR_a28_nav2_official_10epochs/a28_nav2_seed2_64gpu_run1/lightning_logs/version_0/checkpoints/epoch=5-step=7980.ckpt
[csv-navhard_epoch06]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/navhard_epoch06/evaluation_v2_navhard/2026.11.17.14.30.22.csv
[r-navhard_epoch07]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/navhard_epoch07/result.json
[k-navhard_epoch07]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/a28_navsim_v2/ke/training_drivoR_a28_nav2_official_10epochs/a28_nav2_seed2_64gpu_run1/lightning_logs/version_0/checkpoints/epoch=6-step=9310.ckpt
[csv-navhard_epoch07]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/navhard_epoch07/evaluation_v2_navhard/2026.11.17.14.30.12.csv
[r-navhard_epoch08]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/navhard_epoch08/result.json
[k-navhard_epoch08]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/a28_navsim_v2/ke/training_drivoR_a28_nav2_official_10epochs/a28_nav2_seed2_64gpu_run1/lightning_logs/version_0/checkpoints/epoch=7-step=10640.ckpt
[csv-navhard_epoch08]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/navhard_epoch08/evaluation_v2_navhard/2026.11.17.14.30.08.csv
[r-navhard_epoch09]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/navhard_epoch09/result.json
[k-navhard_epoch09]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/a28_navsim_v2/ke/training_drivoR_a28_nav2_official_10epochs/a28_nav2_seed2_64gpu_run1/lightning_logs/version_0/checkpoints/epoch=8-step=11970.ckpt
[csv-navhard_epoch09]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/navhard_epoch09/evaluation_v2_navhard/2026.11.17.14.30.27.csv
[r-navhard_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/navhard_last/result.json
[k-navhard_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/a28_navsim_v2/ke/training_drivoR_a28_nav2_official_10epochs/a28_nav2_seed2_64gpu_run1/lightning_logs/version_0/checkpoints/last.ckpt
[csv-navhard_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/navhard_last/evaluation_v2_navhard/2026.11.17.14.30.14.csv
[r-a28_human_only_no_future_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_human_only_no_future_last/result.json
[k-a28_human_only_no_future_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_human_only_no_future/gapfill_a28_human_only_no_future_seed2_20261108_205240/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_human_only_no_future_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_human_only_no_future_last/evaluation/2026.11.17.12.38.35.csv
[r-a23_epoch17]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a23_epoch17/result.json
[k-a23_epoch17]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_original_pretrained_a23/gapfill_original_pretrained_a23_seed2_20261104_013857/lightning_logs/version_0/checkpoints/epoch=16-step=22610.ckpt
[csv-a23_epoch17]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a23_epoch17/evaluation/2026.11.17.12.41.43.csv
[r-a29_epoch17]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a29_epoch17/result.json
[k-a29_epoch17]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_original_pretrained_a29/gapfill_original_pretrained_a29_seed2_20261104_013857/lightning_logs/version_0/checkpoints/epoch=16-step=22610.ckpt
[csv-a29_epoch17]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a29_epoch17/evaluation/2026.11.17.12.39.19.csv
[r-a30_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a30_last/result.json
[k-a30_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_original_pretrained_a30/gapfill_original_pretrained_a30_seed2_20261104_013857/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a30_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a30_last/evaluation/2026.11.17.12.40.55.csv
[r-a27_repeat_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a27_repeat_last/result.json
[k-a27_repeat_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a27_repeat/gapfill_a27_repeat_seed2_20261107_162126/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a27_repeat_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a27_repeat_last/evaluation/2026.11.17.12.39.30.csv
[r-a23_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a23_last/result.json
[k-a23_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_original_pretrained_a23/gapfill_original_pretrained_a23_seed2_20261104_013857/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a23_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a23_last/evaluation/2026.11.17.12.41.11.csv
[r-a29_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a29_last/result.json
[k-a29_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_original_pretrained_a29/gapfill_original_pretrained_a29_seed2_20261104_013857/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a29_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a29_last/evaluation/2026.11.17.12.40.58.csv
[r-a28_vjepa2_both_ema_patch4_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_vjepa2_both_ema_patch4_last/result.json
[k-a28_vjepa2_both_ema_patch4_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vjepa2_both_ema_patch4/gapfill_a28_vjepa2_both_ema_patch4_seed2_20261107_203537/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_vjepa2_both_ema_patch4_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_vjepa2_both_ema_patch4_last/evaluation/2026.11.17.12.40.00.csv
[r-a28_sam1_both_ema_patch4_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_sam1_both_ema_patch4_last/result.json
[k-a28_sam1_both_ema_patch4_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_sam1_both_ema_patch4/gapfill_a28_sam1_both_ema_patch4_seed2_20261107_203537/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_sam1_both_ema_patch4_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_sam1_both_ema_patch4_last/evaluation/2026.11.17.12.45.16.csv
[r-a28_sam3_both_ema_patch4_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_sam3_both_ema_patch4_last/result.json
[k-a28_sam3_both_ema_patch4_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_sam3_both_ema_patch4/gapfill_a28_sam3_both_ema_patch4_seed2_20261107_203537/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_sam3_both_ema_patch4_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_sam3_both_ema_patch4_last/evaluation/2026.11.17.12.47.23.csv
[r-a28_vae_patch4_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_vae_patch4_last/result.json
[k-a28_vae_patch4_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vae_patch4/gapfill_a28_vae_patch4_seed2_20261105_083126/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_vae_patch4_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_vae_patch4_last/evaluation/2026.11.17.12.40.55.csv
[r-a28_vae_both_frozen_patch4_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vae_both_bf16_flash2_navtest_20261117_135532/a28_vae_both_frozen_patch4_last/result.json
[k-a28_vae_both_frozen_patch4_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vae_both_frozen_patch4/gapfill_a28_vae_both_frozen_patch4_seed2_20261115_140743/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_vae_both_frozen_patch4_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vae_both_bf16_flash2_navtest_20261117_135532/a28_vae_both_frozen_patch4_last/evaluation/2026.11.17.14.36.42.csv
[r-a28_dinov2_ema_patch4_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_dinov2_ema_patch4_last/result.json
[k-a28_dinov2_ema_patch4_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov2_ema_patch4/gapfill_a28_dinov2_ema_patch4_seed2_20261107_162126/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_dinov2_ema_patch4_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_dinov2_ema_patch4_last/evaluation/2026.11.17.12.41.28.csv
[r-a28_dinov2_ema_repeat_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_dinov2_ema_repeat_last/result.json
[k-a28_dinov2_ema_repeat_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov2_ema_repeat/gapfill_a28_dinov2_ema_repeat_seed2_20261112_160049/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_dinov2_ema_repeat_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_dinov2_ema_repeat_last/evaluation/2026.11.17.12.39.09.csv
[r-a28_dino_patch4_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_dino_patch4_last/result.json
[k-a28_dino_patch4_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dino_patch4/gapfill_a28_dino_patch4_seed2_20261105_083126/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_dino_patch4_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_dino_patch4_last/evaluation/2026.11.17.12.40.10.csv
[r-a28_frozen_future_repeat_epoch16]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_frozen_future_repeat_epoch16/result.json
[k-a28_frozen_future_repeat_epoch16]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_frozen_future/gapfill_a28_frozen_future_repeat_seed2_20261109_002556/lightning_logs/version_0/checkpoints/epoch=15-step=21280.ckpt
[csv-a28_frozen_future_repeat_epoch16]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_frozen_future_repeat_epoch16/evaluation/2026.11.17.12.39.08.csv
[r-a28_shared_vit_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_shared_vit_last/result.json
[k-a28_shared_vit_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_shared_vit/gapfill_a28_shared_vit_seed2_20261106_123415/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_shared_vit_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_shared_vit_last/evaluation/2026.11.17.12.42.58.csv
[r-a28_full_vit_frozen_future_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_full_vit_frozen_future_last/result.json
[k-a28_full_vit_frozen_future_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_full_vit_frozen_future/gapfill_a28_full_vit_frozen_future_seed2_20261110_115035/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_full_vit_frozen_future_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_full_vit_frozen_future_last/evaluation/2026.11.17.12.45.15.csv
[r-a28_full_vit_ema_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_full_vit_ema_last/result.json
[k-a28_full_vit_ema_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_full_vit_ema/gapfill_a28_full_vit_ema_seed2_20261110_115035/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_full_vit_ema_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_full_vit_ema_last/evaluation/2026.11.17.12.40.13.csv
[r-a28_frozen_future_repeat_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_frozen_future_repeat_last/result.json
[k-a28_frozen_future_repeat_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_frozen_future/gapfill_a28_frozen_future_repeat_seed2_20261109_002556/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_frozen_future_repeat_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_frozen_future_repeat_last/evaluation/2026.11.17.12.43.26.csv
[r-a28_dinov3_vits_ema_epoch18]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_dinov3_vits_ema_epoch18/result.json
[k-a28_dinov3_vits_ema_epoch18]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov3_vits_ema/gapfill_a28_dinov3_vits_ema_seed2_20261113_125109/lightning_logs/version_0/checkpoints/epoch=17-step=23940.ckpt
[csv-a28_dinov3_vits_ema_epoch18]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_dinov3_vits_ema_epoch18/evaluation/2026.11.17.12.38.30.csv
[r-a28_dinov3_vitb_ema_epoch18]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_dinov3_vitb_ema_epoch18/result.json
[k-a28_dinov3_vitb_ema_epoch18]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov3_vitb_ema/gapfill_a28_dinov3_vitb_ema_seed2_20261113_125109/lightning_logs/version_0/checkpoints/epoch=17-step=23940.ckpt
[csv-a28_dinov3_vitb_ema_epoch18]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_dinov3_vitb_ema_epoch18/evaluation/2026.11.17.12.43.30.csv
[r-a28_dinov3_vits_ema_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_dinov3_vits_ema_last/result.json
[k-a28_dinov3_vits_ema_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov3_vits_ema/gapfill_a28_dinov3_vits_ema_seed2_20261113_125109/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_dinov3_vits_ema_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_dinov3_vits_ema_last/evaluation/2026.11.17.12.39.54.csv
[r-a28_dinov3_vitb_ema_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_dinov3_vitb_ema_last/result.json
[k-a28_dinov3_vitb_ema_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov3_vitb_ema/gapfill_a28_dinov3_vitb_ema_seed2_20261113_125109/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_dinov3_vitb_ema_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_dinov3_vitb_ema_last/evaluation/2026.11.17.12.44.40.csv
[r-vits_epoch19]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/vits_epoch19/result.json
[k-vits_epoch19]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov3_vits_ema/gapfill_a28_dinov3_vits_ema_seed2_20261113_125109/lightning_logs/version_0/checkpoints/epoch=18-step=25270.ckpt
[csv-vits_epoch19]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/vits_epoch19/evaluation/2026.11.17.14.41.02.csv
[r-vits_epoch20]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/vits_epoch20/result.json
[k-vits_epoch20]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov3_vits_ema/gapfill_a28_dinov3_vits_ema_seed2_20261113_125109/lightning_logs/version_0/checkpoints/epoch=19-step=26600.ckpt
[csv-vits_epoch20]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/vits_epoch20/evaluation/2026.11.17.14.42.32.csv
[r-vits_epoch21]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/vits_epoch21/result.json
[k-vits_epoch21]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov3_vits_ema/gapfill_a28_dinov3_vits_ema_seed2_20261113_125109/lightning_logs/version_0/checkpoints/epoch=20-step=27930.ckpt
[csv-vits_epoch21]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/vits_epoch21/evaluation/2026.11.17.14.42.38.csv
[r-vits_epoch22]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/vits_epoch22/result.json
[k-vits_epoch22]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov3_vits_ema/gapfill_a28_dinov3_vits_ema_seed2_20261113_125109/lightning_logs/version_0/checkpoints/epoch=21-step=29260.ckpt
[csv-vits_epoch22]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/vits_epoch22/evaluation/2026.11.17.14.42.13.csv
[r-vits_epoch23]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/vits_epoch23/result.json
[k-vits_epoch23]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov3_vits_ema/gapfill_a28_dinov3_vits_ema_seed2_20261113_125109/lightning_logs/version_0/checkpoints/epoch=22-step=30590.ckpt
[csv-vits_epoch23]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/vits_epoch23/evaluation/2026.11.17.14.41.14.csv
[r-vits_epoch24]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/vits_epoch24/result.json
[k-vits_epoch24]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov3_vits_ema/gapfill_a28_dinov3_vits_ema_seed2_20261113_125109/lightning_logs/version_0/checkpoints/epoch=23-step=31920.ckpt
[csv-vits_epoch24]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/vits_epoch24/evaluation/2026.11.17.14.42.59.csv
[r-a28_register_avg1_repeat_epoch18]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_register_avg1_repeat_epoch18/result.json
[k-a28_register_avg1_repeat_epoch18]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_register_avg1/gapfill_a28_register_avg1_repeat_seed2_20261115_152746/lightning_logs/version_0/checkpoints/epoch=17-step=23940.ckpt
[csv-a28_register_avg1_repeat_epoch18]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_register_avg1_repeat_epoch18/evaluation/2026.11.17.12.37.54.csv
[r-a28_register_avg2_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_register_avg2_last/result.json
[k-a28_register_avg2_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_register_avg2/gapfill_a28_register_avg2_seed2_20261111_032356/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_register_avg2_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_register_avg2_last/evaluation/2026.11.17.12.43.45.csv
[r-a28_register_avg1_repeat_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_register_avg1_repeat_last/result.json
[k-a28_register_avg1_repeat_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_register_avg1/gapfill_a28_register_avg1_repeat_seed2_20261115_152746/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_register_avg1_repeat_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_register_avg1_repeat_last/evaluation/2026.11.17.12.37.44.csv
[r-a28_register_first_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/a28_register_first_last/result.json
[k-a28_register_first_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_register_first/gapfill_a28_register_first_seed2_20261106_123415/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_register_first_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/a28_register_first_last/evaluation/2026.11.17.14.42.47.csv
[r-a28_bidirectional_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/a28_bidirectional_last/result.json
[k-a28_bidirectional_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_bidirectional/gapfill_a28_bidirectional_seed2_20261106_123415/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_bidirectional_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/a28_bidirectional_last/evaluation/2026.11.17.14.42.08.csv
[r-a28_block_diagonal_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/a28_block_diagonal_last/result.json
[k-a28_block_diagonal_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_block_diagonal/gapfill_a28_block_diagonal_seed2_20261110_200958/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_block_diagonal_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/a28_block_diagonal_last/evaluation/2026.11.17.14.42.09.csv
[r-a28_proposals16_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_proposals16_last/result.json
[k-a28_proposals16_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_proposals16/gapfill_a28_proposals16_seed2_20261109_011831/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_proposals16_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_proposals16_last/evaluation/2026.11.17.12.44.10.csv
[r-a28_proposals32_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_proposals32_last/result.json
[k-a28_proposals32_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_proposals32/gapfill_a28_proposals32_seed2_20261109_011831/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_proposals32_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_proposals32_last/evaluation/2026.11.17.12.42.43.csv
[r-a28_proposals128_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_proposals128_last/result.json
[k-a28_proposals128_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_proposals128/gapfill_a28_proposals128_seed2_20261109_011831/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_proposals128_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_proposals128_last/evaluation/2026.11.17.12.45.58.csv
[r-a28_proposals256_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_proposals256_last/result.json
[k-a28_proposals256_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_proposals256/gapfill_a28_proposals256_seed2_20261112_134105/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_proposals256_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_proposals256_last/evaluation/2026.11.17.12.51.56.csv
[r-a28_diverse2_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_diverse2_last/result.json
[k-a28_diverse2_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_diverse2/gapfill_a28_diverse2_seed2_20261109_011831/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_diverse2_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_diverse2_last/evaluation/2026.11.17.12.38.36.csv
[r-a28_diverse4_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_diverse4_last/result.json
[k-a28_diverse4_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_diverse4/gapfill_a28_diverse4_seed2_20261109_011831/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_diverse4_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_diverse4_last/evaluation/2026.11.17.12.42.46.csv
[r-diverse16_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/diverse16_last/result.json
[k-diverse16_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_diverse16/gapfill_a28_diverse16_seed2_20261116_025156/lightning_logs/version_0/checkpoints/last.ckpt
[csv-diverse16_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_epoch_bf16_flash2_20261117_140109/diverse16_last/evaluation/2026.11.17.14.42.26.csv
[r-a28_diverse32_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_diverse32_last/result.json
[k-a28_diverse32_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_diverse32/gapfill_a28_diverse32_seed2_20261116_025156/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_diverse32_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_diverse32_last/evaluation/2026.11.17.12.43.53.csv
[r-a28_future_2s2hz_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_future_2s2hz_last/result.json
[k-a28_future_2s2hz_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_future_2s2hz/gapfill_a28_future_2s2hz_seed2_20261109_011831/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_future_2s2hz_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_future_2s2hz_last/evaluation/2026.11.17.12.43.01.csv
[r-a28_future_4s1hz_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_future_4s1hz_last/result.json
[k-a28_future_4s1hz_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_future_4s1hz/gapfill_a28_future_4s1hz_seed2_20261109_011831/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_future_4s1hz_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_future_4s1hz_last/evaluation/2026.11.17.12.38.57.csv
[r-a28_nav1_nav2ranking_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_nav1_nav2ranking_last/result.json
[k-a28_nav1_nav2ranking_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_original_pretrained_rope/gapfill_original_pretrained_rope_seed2_20261102_214942/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_nav1_nav2ranking_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_nav1_nav2ranking_last/evaluation/2026.11.17.12.43.36.csv

[r-a28_no_dit_pretrain_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_new_completed_bf16_flash2_20261123/a28_no_dit_pretrain_last/result.json
[k-a28_no_dit_pretrain_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_no_dit_pretrain/gapfill_a28_no_dit_pretrain_seed2_20261120_165910/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_no_dit_pretrain_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_new_completed_bf16_flash2_20261123/a28_no_dit_pretrain_last/evaluation/2026.11.23.01.30.34.csv
[fp32-a28_no_dit_pretrain_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_no_dit_pretrain/gapfill_a28_no_dit_pretrain_seed2_20261120_165910/2026.11.21.20.39.26.csv

[r-a28_dit1024_pretrained_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_new_completed_bf16_flash2_20261123/a28_dit1024_pretrained_last/result.json
[k-a28_dit1024_pretrained_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dit1024_pretrained/gapfill_a28_dit1024_pretrained_seed2_20261120_165910/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_dit1024_pretrained_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_new_completed_bf16_flash2_20261123/a28_dit1024_pretrained_last/score_recovery/complete_navtest.csv
[fp32-a28_dit1024_pretrained_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dit1024_pretrained/gapfill_a28_dit1024_pretrained_seed2_20261120_165910/2026.11.22.02.35.03.csv

[r-wan21_1p3b_repeat_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_new_completed_bf16_flash2_20261123/wan21_1p3b_repeat_last/result.json
[k-wan21_1p3b_repeat_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_wan21_1p3b_repeat/gapfill_wan21_1p3b_repeat_seed2_20261120_181622/lightning_logs/version_0/checkpoints/last.fp32.ckpt
[csv-wan21_1p3b_repeat_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_new_completed_bf16_flash2_20261123/wan21_1p3b_repeat_last/evaluation/2026.11.23.01.57.09.csv
[fp32-wan21_1p3b_repeat_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_wan21_1p3b_repeat/gapfill_wan21_1p3b_repeat_seed2_20261120_181622/2026.11.22.07.23.10.csv

[r-a28_wan21_1p3b_vae_both_frozen_patch4_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/retry_file_limits_20261123/a28_wan21_1p3b_vae_both_frozen_patch4_last/result.json
[k-a28_wan21_1p3b_vae_both_frozen_patch4_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_wan21_1p3b_vae_both_frozen_patch4/gapfill_a28_wan21_1p3b_vae_both_frozen_patch4_seed2_20261120_181622/lightning_logs/version_0/checkpoints/last.fp32.ckpt
[csv-a28_wan21_1p3b_vae_both_frozen_patch4_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/retry_file_limits_20261123/a28_wan21_1p3b_vae_both_frozen_patch4_last/evaluation/2026.11.23.08.38.43.csv
[fp32-a28_wan21_1p3b_vae_both_frozen_patch4_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_wan21_1p3b_vae_both_frozen_patch4/gapfill_a28_wan21_1p3b_vae_both_frozen_patch4_seed2_20261120_181622/2026.11.22.14.06.38.csv

[r-a28_register_query_l1_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_query_datasize_bf16_flash2_20261123/a28_register_query_l1_last/result.json
[k-a28_register_query_l1_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_register_query_l1/gapfill_a28_register_query_l1_seed2_20261115_022607/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_register_query_l1_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_query_datasize_bf16_flash2_20261123/a28_register_query_l1_last/evaluation/2026.11.23.03.11.11.csv
[fp32-a28_register_query_l1_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_register_query_l1/gapfill_a28_register_query_l1_seed2_20261115_022607/2026.11.16.08.02.17.csv

[r-a28_action_query_l1_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_query_datasize_bf16_flash2_20261123/a28_action_query_l1_last/result.json
[k-a28_action_query_l1_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_action_query_l1/gapfill_a28_action_query_l1_seed2_20261115_022607/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_action_query_l1_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_query_datasize_bf16_flash2_20261123/a28_action_query_l1_last/evaluation/2026.11.23.03.43.22.csv
[fp32-a28_action_query_l1_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_action_query_l1/gapfill_a28_action_query_l1_seed2_20261115_022607/2026.11.16.10.50.01.csv

[r-a28_both_query_l1_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_query_datasize_bf16_flash2_20261123/a28_both_query_l1_last/result.json
[k-a28_both_query_l1_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_both_query_l1/gapfill_a28_both_query_l1_seed2_20261115_022607/lightning_logs/version_0/checkpoints/last.ckpt
[csv-a28_both_query_l1_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_query_datasize_bf16_flash2_20261123/a28_both_query_l1_last/evaluation/2026.11.23.04.13.35.csv
[fp32-a28_both_query_l1_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_both_query_l1/gapfill_a28_both_query_l1_seed2_20261115_022607/2026.11.16.13.27.41.csv

[r-quarter_a28_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_query_datasize_bf16_flash2_20261123/quarter_a28_last/result.json
[k-quarter_a28_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_quarter_a28/gapfill_quarter_a28_seed2_20261116_165844/lightning_logs/version_0/checkpoints/last.ckpt
[csv-quarter_a28_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_query_datasize_bf16_flash2_20261123/quarter_a28_last/evaluation/2026.11.23.04.45.47.csv
[fp32-quarter_a28_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_quarter_a28/gapfill_quarter_a28_seed2_20261116_165844/2026.11.17.03.55.37.csv

[r-half_a28_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_query_datasize_bf16_flash2_20261123/half_a28_last/result.json
[k-half_a28_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_half_a28/gapfill_half_a28_seed2_20261102_214942/lightning_logs/version_0/checkpoints/last.ckpt
[csv-half_a28_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_query_datasize_bf16_flash2_20261123/half_a28_last/evaluation/2026.11.23.05.18.22.csv
[fp32-half_a28_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_half_a28/gapfill_half_a28_seed2_20261102_214942/2026.11.03.15.41.13.csv

[r-loss-a22_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/loss_bf16_flash2_local_20261123/a22_last/result.json
[k-loss-a22_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/training_drivoR_action_dit_dinov3_vitl_navtrain_human_diverse8_vmse/action_dit_human_diverse8_vmse_seed2_dlc_20261020_095054/lightning_logs/version_0/checkpoints/last.ckpt
[csv-loss-a22_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/loss_bf16_flash2_local_20261123/a22_last/evaluation/parallel_navtest.csv
[fp32-loss-a22_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/eval_navtest_action_dit_dinov3_vitl_human_diverse8_vmse/action_dit_human_diverse8_vmse_seed2_dlc_20261020_095054/seed2_20261031_121442/2026.10.31.17.12.07.csv

[r-loss-a21_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/loss_bf16_flash2_local_20261123/a21_last/result.json
[k-loss-a21_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/training_drivoR_action_dit_dinov3_vitl_navtrain_human_diverse8_l1/action_dit_human_diverse8_l1_seed2_dlc_20261020_095054/lightning_logs/version_0/checkpoints/last.ckpt
[csv-loss-a21_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/loss_bf16_flash2_local_20261123/a21_last/evaluation/2026.11.23.10.04.49.csv
[fp32-loss-a21_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/eval_navtest_action_dit_dinov3_vitl_human_diverse8_l1/action_dit_human_diverse8_l1_seed2_dlc_20261020_095054/seed2_20261031_121442/2026.10.31.17.11.52.csv

[r-loss-a23_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/loss_bf16_flash2_local_20261123/a23_last/result.json
[k-loss-a23_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/training_drivoR_action_dit_dinov3_vitl_navtrain_human_xl1_diverse8_l1/action_dit_dinov3_vitl_human_xl1_diverse8_l1_seed2_dlc112peyzbocg66_20261021_run1/lightning_logs/version_0/checkpoints/last.ckpt
[csv-loss-a23_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/loss_bf16_flash2_local_20261123/a23_last/evaluation/2026.11.23.10.13.09.csv
[fp32-loss-a23_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/eval_navtest_action_dit_dinov3_vitl_human_xl1_diverse8_l1/action_dit_dinov3_vitl_human_xl1_diverse8_l1_seed2_dlc112peyzbocg66_20261021_run1/seed2_20261031_121442/2026.10.31.16.09.28.csv

[r-loss-m17_baseline_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/loss_bf16_flash2_local_20261123/m17_baseline_last/result.json
[k-loss-m17_baseline_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/method17_half_ablations/ke/training_drivoR_half_method17_baseline/half_method17_baseline_seed2_after_dlcqj93bfsea2kzc_20261029_220913/lightning_logs/version_0/checkpoints/last.ckpt
[csv-loss-m17_baseline_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/loss_bf16_flash2_local_20261123/m17_baseline_last/evaluation/2026.11.23.10.21.37.csv
[fp32-loss-m17_baseline_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/method17_half_ablations/ke/eval_navtest_drivoR_half_method17_baseline/half_method17_baseline_seed2_after_dlcqj93bfsea2kzc_20261029_220913/seed2_20261031_121442/2026.10.31.14.28.59.csv

[r-loss-m17_register_l1_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/loss_bf16_flash2_local_20261123/m17_register_l1_last/result.json
[k-loss-m17_register_l1_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/method17_half_ablations/ke/training_drivoR_half_method17_register_l1/half_method17_register_l1_seed2_after_dlcqj93bfsea2kzc_20261031_011730/lightning_logs/version_0/checkpoints/last.ckpt
[csv-loss-m17_register_l1_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/loss_bf16_flash2_local_20261123/m17_register_l1_last/evaluation/2026.11.23.10.30.06.csv
[fp32-loss-m17_register_l1_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/method17_half_ablations/ke/eval_navtest_drivoR_half_method17_register_l1/half_method17_register_l1_seed2_after_dlcqj93bfsea2kzc_20261031_011730/seed2_20261031_121442/2026.10.31.23.57.05.csv

[r-loss-gf_a28_d8_weight1_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/loss_bf16_flash2_local_20261123/gf_a28_d8_weight1_last/result.json
[k-loss-gf_a28_d8_weight1_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_d8_weight1/gapfill_a28_d8_weight1_seed2_20261107_162126/lightning_logs/version_0/checkpoints/last.ckpt
[csv-loss-gf_a28_d8_weight1_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/loss_bf16_flash2_local_20261123/gf_a28_d8_weight1_last/evaluation/2026.11.23.10.39.59.csv
[fp32-loss-gf_a28_d8_weight1_last]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_d8_weight1/gapfill_a28_d8_weight1_seed2_20261107_162126/2026.11.08.16.44.59.csv
