# DrivoR三组实验综合分析：固定seed补测版

更新截至：**2026-11-03 15:57（北京时间）**。本页主结果、差值和结论只使用**固定逐场景seed=2、FP32 navtest**；包括历史补测批次`seed2_20261031_121442`及按同协议完成的新实验。未固定种子的旧分数只作历史参考，未完成项目不以val代填。

补测协议为`navsim_scene_seed_v1`：`scene_seed = (2 + int(scene_token, 16)) mod 2**64`，与rank无关，每次forward处理一个场景。它是**推理种子**，与训练seed是两个设置；各配置仍只有既有训练权重及一组固定推理seed，不能据小幅差值宣称跨训练seed稳定或统计显著。

已完成结果均核对为相同的**12,146个有效、唯一navtest场景**，average行与逐场景均值一致；补测配置与原评测的模型配置、checkpoint一致。分数为`score×100`，差值按未四舍五入均值计算，单位是分数点。

原99项补测已全部完成（主实验60、原半量24、Method17半量13、Method17数据规模2），此前“96/99”是10月31日的历史截点。[历史补测证据](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261102/evidence.json)。本次新增的半量A28复现与全量Method17无Register分别单列，不计入原99项；[本次CSV、配置、分项和差值核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/gapfill_results_update_20261103/evidence.json)。

本分析与三个主总结保持一致：[主实验](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/EXPERIMENT_RESULTS_SUMMARY.md)、[原半量消融](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/EXPERIMENT_RESULTS_SUMMARY.md)、[Method17系列](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/method17_half_ablations/ke/EXPERIMENT_RESULTS_SUMMARY.md)。未固定seed时的性能判断只保留在文末历史快照中。

当前最明确的变化是：**加速前后Method17的差距已缩小到-0.0121；原半量最高变为同结构随机Action-DiT；full未来分支仍有+0.2255的增量；patch4虽然总分最高，但NC/TTC不再同时提高。** 这些判断来自同一固定seed/FP32评测协议，仍不是多训练seed的稳定性结论。

## 各自口径的当前数值最高方案

| 结果组 | 当前最高方案 | 固定seed2 FP32 PDMS | 比较范围 |
| --- | --- | --- | --- |
| 主实验train-only 85,109 | A28，H＋D8 X-L1＋未来融合 | 94.2847 | 52份主实验，训练配方并非全相同 |
| 本地trainval full 103,288 | F-A28 | 94.7536 | 7份本地full，原val参加训练 |
| 原半量42,555 | 同结构随机Action-DiT，改动1 | 93.5916 | 原24组消融 |
| Method17加速半量42,555 | DINO patch4 | 93.7561 | 本系列已完成补测的配置 |

不同数据规模和运行配方各自比较，不将上表当作公平架构总排名。半量、85k、full的25轮分别包含16,625、33,250、40,350个optimizer step。

## 2026-11-03新增：半量A28复现与全量Method17无未来

| 实验 | 数据量 | 最终seed2/FP32 PDMS | 对照 | 差值 |
| --- | ---: | --- | --- | ---: |
| 原A28预训练＋原RoPE，当前代码加速复现 | 42,555 | [**93.2537**](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_half_a28/gapfill_half_a28_seed2_20261102_214942/2026.11.03.15.41.13.csv) | 历史A28-half 93.2904 | -0.0367 |
| Method17-L，H＋D8，无Register | 85,109 | [**93.6321**](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_method17_no_register/gapfill_method17_no_register_seed2_20261102_214942/2026.11.03.14.04.41.csv) | 同全量完整未来baseline 93.3987 | +0.2335 |

当前代码与加速设置下，原A28半量复现为 **93.2537**，历史同协议结果为 **93.2904**，差 **−0.0367** 分。这支持本次半量基线的综合成绩接近复现，不是训练轨迹逐位一致或所有加速设置普遍无损的证明。按136个测试log配对bootstrap（10,000次、seed2），差值95%区间为 **[−0.3120, +0.2342]**；区间只描述这两份已训练权重在当前测试集上的不确定性，不覆盖独立训练seed。历史消融仍以原93.2904为参照；全量A28当前代码复现尚在训练，不能据此宣布全量94.2847已复现。

全量85,109场景、25轮的Method17-L保留H＋0.5×D8轨迹监督，删除整个未来预测、未来loss和Scorer的Register输入后，得到 **93.6321**，比完整未来分支baseline **93.3987** 高 **+0.2335** 分。按136个测试log配对bootstrap（10,000次、seed2），差值95%区间为 **[−0.1541, +0.6134]**，跨0；因此目前是无未来版本点估计更高，尚不能宣称删除Register具有稳定收益。该对照同时移除预测、监督和评分输入，不能把差值只归因于Scorer；保留未来loss但Scorer不读Register的第5组仍在训练。

相对同全量完整未来分支，NC **+0.3417**、DAC **+0.3293**、TTC **+1.2761**，但EP **−1.2282**、DDC **−0.2099**：综合分数上升伴随安全项与进度项的取舍，并非各项同时提高。不要与半量“仅human、无未来”的92.5445相减解释D8收益，两者数据量也不同。

两项均完成25轮并测试最终last.ckpt，12,146个相同有效场景；不按navtest挑epoch。[新结果、配置、分项及配对统计](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/gapfill_results_update_20261103/evidence.json)。

## 1. 多GT监督：保留human与辅助物理L1，仍是较一致的正向结果

| 对照 | 固定seed2 PDMS | 差值 | 解释边界 |
| --- | --- | --- | --- |
| D8辅助vMSE→L1 | 92.6680 → 93.3375 | +0.6695 | 相同D8和H主项 |
| PE8辅助vMSE→L1 | 91.9617 → 92.5272 | +0.5655 | 另一辅助GT来源 |
| H主项vMSE→X-L1 | 93.3375 → 93.9745 | +0.6370 | D8 L1不变 |
| 普通Transformer增加D8 | 93.3215 → 93.8238 | +0.5023 | H主项独立保留 |
| full普通Transformer增加D8 | 93.8317 → 94.5783 | +0.7467 | 更大训练配方下同方向 |

支持的是完整loss配方；物理坐标权重、sigma放大及时间权重同时变化，不能只归因于L1函数形式。旧M4可能不保留human，与H＋D8不是只改变GT数量的对照。nearest允许多个GT共享proposal，更多标签不自动等于更多驾驶模式。

## 2. 未来分支：融合的作用保留，full单独对齐则基本持平

| 规模 | 无未来A23 | 仅对齐A27 | 融合A28 | 对齐增量 | 融合增量 | 总增量 |
| --- | --- | --- | --- | --- | --- | --- |
| 半量 | 92.8978 | 92.7001 | 93.2904 | -0.1977 | +0.5902 | +0.3925 |
| 85k | 93.9745 | 93.7682 | 94.2847 | -0.2062 | +0.5164 | +0.3102 |
| full | 94.5281 | 94.5229 | 94.7536 | -0.0052 | +0.2307 | +0.2255 |

只增加H＋D8未来对齐，在半量和85k低于无未来基线，full则仅差-0.0052，应称为接近。融合预测未来在三种规模下都有正向差值，总增量随数据/训练预算增加而缩小，但full仍为+0.2255。

Scorer通过视觉K/V更新共享LoRA，两个版本是不同联合训练权重，因此增量不能全部归因于排序；需要同次候选的oracle-best、mean、selected和regret来拆分生成与选择。

仅human未来的A29比A27高+0.1552，却比无未来A23变化-0.0511，不能再声称human-only未来已超过无未来基线。融合Scorer的A30相对A28为-0.2713。未来来源与Scorer使用方式仍有交互，轨迹D8在这些对照里一直保留。

普通Transformer仍没有同样的未来融合收益：T07/T08/T09为93.8238/93.5333/93.5494。因此未来分支不能作为所有规划器默认有效的增强。

## 3. 模型复杂度：保留强简单基线，不沿用旧的细微排序

| 数据范围 | 无未来Action-DiT A23 | 普通Transformer T07 | 未来融合A28 |
| --- | --- | --- | --- |
| 85k | 93.9745 | 93.8238 | 94.2847 |
| full | 94.5281 | 94.5783 | 94.7536 |

85k中A23比T07高+0.1506，full中T07略高+0.0502，没有统一的无未来主干排序。F-A28比F-T07高+0.1753；这个差距需要重复训练/推理seed，并结合计算成本判断。普通Transformer一次前向、Action-DiT十步采样，当前没有同设备端到端速度对照。

原半量最高为同结构随机Action-DiT 93.5916，比其预训练版本高+0.3013。这是固定结构下的正向单次结果，不能推断所有训练预算下预训练无益；视觉DINO仍然预训练。完全冻结视觉、原生Wan和MoT的负趋势则保留，见原半量表。

Method17中L/S/B为93.5212/93.1984/93.2493；B比S仅高+0.0509，参数却约为3.92倍。S仍值得作为成本对照，参数比例不能直接换算为整网时延。

## 4. Method17：加速差距缩小，patch4与前置仍值得复验

| 对照 | 固定seed2 PDMS | 差值 | 解释边界 |
| --- | --- | --- | --- |
| 历史17→加速baseline | 93.5333 → 93.5212 | -0.0121 | 当前两端均固定seed/FP32 |
| 原生register→DINO patch4 | 93.5212 → 93.7561 | +0.2349 | 同加速、同32×1024目标尺寸 |
| 原生register→VAE patch4 | 93.5212 → 93.5315 | +0.0104 | 目标宽度与Teacher也改变 |
| Register前置 | 93.5212 → 93.7342 | +0.2130 | 数学等价重排，训练数值路径不一定相同 |
| 双向attention | 93.5212 → 93.6665 | +0.1453 | 依赖主干和训练配方 |
| 未来384×384→576×336 | 93.5212 → 93.3233 | -0.1978 | 只改变未来图像及缓存路径 |
| 历史L分段RoPE→可学习PE/无RoPE | 93.5333 → 93.5503 | +0.0171 | 当前两者接近 |

旧的加速退化判断不能作为当前结论。固定seed后两份已训练权重接近，但不是训练执行严格等价的证明。位置编码也不再支持历史17明确优于可学习PE。

对现有位置方案进一步汇总，原A28连续/分段/可学习PE最大分差为0.0762，随机L为0.1063；按测试log配对重采样的差值区间均跨0，暂未证明RoPE方案带来稳定增益。前置token的结果需单独判断，详见[RoPE影响专项分析](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/ROPE_EXPERIMENT_ANALYSIS.md)。

原patch16扩大到128个未来token，Method17 patch4保持32个；两者还同时涉及目标幅度与Scorer输入维度差异。不能把它们视作同一patch变量在不同主干上产生了确定的相反效果。前置虽然本次分数提高，也不能将数学等价的重排包装成已经证明的信息流改进。

| 对照，新减旧 | ΔPDMS | ΔNC | ΔDAC | ΔEP | ΔTTC | ΔDDC |
| --- | --- | --- | --- | --- | --- | --- |
| Method17 patch4−baseline | +0.2349 | -0.0535 | +0.2470 | +0.4057 | -0.1729 | -0.2923 |
| full A28−A23 | +0.2255 | -0.1029 | +0.0906 | +1.1350 | -0.7081 | -0.1111 |

当前patch4的NC和TTC均下降，不能继续沿用“多项安全指标同时改善”的判断；未来融合的EP/TTC取舍也仍存在。综合分数与各分项要分别判断。

## 5. 数据规模与尚未完成的对照

原A/T系列七组本地full都比对应85k结果更高，但Method17 navtrain为93.3987，相对其半量baseline变化-0.1225，没有体现同样的增长。不能用“数据更多一定更好”概括全部配方；这里数据量与训练步数又同时改变。

进一步核查发现Method17的EP提高，而NC/DAC/TTC下降；实际训练配置未发现沿用半量调度的问题。按测试log配对重采样的差值区间跨0，当前不能将-0.1225称为稳定退化。历史val中的候选均分提高、最终选择收益停滞仅作为过程线索，详见[Method17扩大navtrain专项分析](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/METHOD17_NAVTRAIN_SCALING_AUDIT.md)。

Method17仅human未来补测为93.5558，相对完整baseline变化+0.0346；应按同架构的独立监督对照解释，不能套用原85k A29/A30的差值。

此前标注等待的`M17-grouped_noise`、`M17-register_l1`、`FULL-method17_trainval`均已完成，分别为93.5481、93.6052、94.3793。新全量Method17无Register为93.6321；保留未来loss但Scorer不读Register、全量A28当前代码复现等仍在训练，最终分数留空。

优先完成正在运行的全量未来辅助监督与A28复现对照，再对A23/A28/T07、Method17 baseline/patch4增加推理seed及独立训练seed；随后用同次候选的质量与排序诊断解释增量。固定一个推理seed提高可复现性，不产生统计显著性或多seed稳定性证据。

## 2026-11-02增补：全量随机原Action-DiT三组结果

本次只增补已完成的原生DINO Register、DINO patch4、Wan VAE patch4三组；均为完整navtrain85,109场景、随机原DiT、无RoPE＋学习PE、25轮33,250步。三组最终结果采用与历史主表相同的逐场景seed2/FP32协议，各12,146场景有效。

| 实验 | 未来表征目标 | 最终navtest PDMS | 相对原生Register |
| --- | --- | ---: | ---: |
| 1／原生DINO Register | DINOv3 EMA，8帧×4×1024 | [93.4454](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_register/navtrain_random_pe_register_seed2_20261101_014110/2026.11.02.01.20.24.csv) | +0.0000 |
| 2／DINOv3 patch4 | DINOv3 EMA，原生patch每帧pool到4个，8×4×1024 | [93.4703](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_dino_patch4/navtrain_random_pe_dino_patch4_seed2_20261101_014110/2026.11.02.01.21.42.csv) | +0.0249 |
| 3／Wan VAE patch4 | 冻结预训练Wan2.2 VAE，每帧pool到4个，8×4×48 | [93.5978](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_vae_patch4/navtrain_random_pe_vae_patch4_seed2_20261101_014110/2026.11.02.03.03.16.csv) | +0.1524 |

三个未来表征版本中，VAE本次得分最高：比原生Register高 **+0.1524**，比DINO patch4高 **+0.1275**；DINO patch4与原生Register只差 **+0.0249**。这些是同一训练seed、同一固定推理seed的观测排序，尚不能宣称跨训练seed稳定或统计显著。

VAE方案同时把目标宽度从1024改为48、EMA目标改为冻结预训练目标，并适配未来读写层与Scorer投影；因此不能将其差值全部解释成“VAE语义更好”。三组均保留当前帧DINOv3、H＋0.5×D8轨迹监督，以及预测未来进入Scorer的设计。

### 94.2847、93.5916和93.4454分别是什么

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

原A28半量VAE16为93.3905（每帧16个目标，相对自身baseline+0.1001），本次全量随机VAE patch4为93.5978（每帧4个，相对自身baseline+0.1524）；两者不能视为同配方扩数据。Method17半量L的VAE patch4仍是另一结构和位置方案，其已有成绩93.5315、相对自身baseline+0.0104不宜直接套用于这三组。[三组详细分项、配置和CSV](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/DRIVOR_NAVTRAIN_RANDOM_PE_EXPERIMENTS.md)。

## 历史参考

补测前的综合分析仅作为[历史快照](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/seed2_summary_rewrite_20261031_211517/EXPERIMENT_RESULTS_COMPREHENSIVE_ANALYSIS.md.before)保留。三个主总结各自附有上次测试的分数及精度，所有现行判断以固定seed主表为准。代码机制审计中的旧性能数值也只作历史诊断证据。
