# 原Action-DiT与Method17：补充对照的配置、启动命令与结果

更新截至2026-11-17 01:27（北京时间）；本次补入六份训练完成后最终last.ckpt结果及对应比较，逐epoch checkpoint补测不加入本次更新；既有配置与启动记录保留。

## 续接部署（11月2日21:54发布；11月3日23:35更新）

| 编号 | DLC | 实验 | 状态 |
| --- | --- | --- | --- |
| `1` | `dlcslntvvurid4mv` | original_random_rope | 训练和测试完成，93.2825；容器保留中 |
| `2` | `dlc1aktix72nfi39` | original_pretrained_rope | 训练和测试完成，94.0309；容器保留中 |
| `4` | `dlcrd7vgrx8497pl` | method17_no_register | 训练和测试完成，[**93.6321**](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_method17_no_register/gapfill_method17_no_register_seed2_20261102_214942/2026.11.03.14.04.41.csv)；容器保留中 |
| `5` | `dlc16mhamjyg8qtw` | method17_register_aux | 训练和测试完成，[**93.8227**](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_method17_register_aux/gapfill_method17_register_aux_seed2_20261102_214942/2026.11.03.23.24.14.csv)；容器保留中 |
| `half_a28` | `dlcsbo8i3ld3ajoc` | half_a28 | 训练和测试完成，[**93.2537**](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_half_a28/gapfill_half_a28_seed2_20261102_214942/2026.11.03.15.41.13.csv)；容器保留中 |

五组均沿用该文档的25轮与固定seed2/FP32最终测试设置。五个容器的前序训练和12,146场景测试均已完成；后两个也已通过八节点同步入口自动启动。成功结束后保留24小时。[部署记录](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_20261102_214942/activation.json) · [实际训练与续接核验](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_20261102_214942/verification.json)。

用户另指定`dlcqj93bfsea2kzc`在当前SAM3实验完成后，执行：

```bash
bash /cpfs29jb/data/zhouxin/project/code_check/fastwam_pp/scripts/start_navsim_simscale_full_historyfill_64gpu.sh
```

这是独立的外部FastWAM实验，使用该脚本自己的冻结源码、固定训练配方和输出路径；不计入上表五组，也不强制套用DrivoR的科学设置。其训练数据为脚本定义的trainval＋SimScale。部署前已核验固定输出目录不存在；原脚本于11月3日05:59自动接棒。最后记录为第1轮step680，08:50报NCCL ALLREDUCE超时；8个节点按约定保留，未释放。

**外部脚本若报错，会记录退出码和节点日志，并保持容器存活，不自动到期退出，直到用户明确要求释放。** 各节点成功退出后也会等待其它节点；任何一个节点失败，其余已结束节点同样进入失败保留。失败控制记录位于`/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_20261102_214942/external_failure_control.json`，默认没有释放任何任务。该机制已用独立的退出码7模拟验证，不运行或修改外部训练源码。

## Method17未来分支与半量复现结果（2026-11-03 23:35更新）

| 编号 | 实验 | 最终seed2/FP32 PDMS | 直接对照 | 差值 |
| --- | --- | --- | --- | ---: |
| `4` | 全量Method17-L，H＋D8，无Register | [**93.6321**](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_method17_no_register/gapfill_method17_no_register_seed2_20261102_214942/2026.11.03.14.04.41.csv) | 同全量完整未来baseline 93.3987 | +0.2335 |
| `5` | 全量Method17-L，保留未来辅助监督、不输入Scorer | [**93.8227**](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_method17_register_aux/gapfill_method17_register_aux_seed2_20261102_214942/2026.11.03.23.24.14.csv) | 无Register 93.6321；Register进Scorer 93.3987 | +0.1905；+0.4240 |
| `half_a28` | 原A28预训练＋原RoPE，半量当前代码复现 | [**93.2537**](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_half_a28/gapfill_half_a28_seed2_20261102_214942/2026.11.03.15.41.13.csv) | 历史半量A28 93.2904 | -0.0367 |

当前代码与加速设置下，原A28半量复现为 **93.2537**，历史同协议结果为 **93.2904**，差 **−0.0367** 分。这支持本次半量基线的综合成绩接近复现，不是训练轨迹逐位一致或所有加速设置普遍无损的证明。按136个测试log配对bootstrap（10,000次、seed2），差值95%区间为 **[−0.3120, +0.2342]**；区间只描述这两份已训练权重在当前测试集上的不确定性，不覆盖独立训练seed。历史消融仍以原93.2904为参照；全量A28当前代码复现已完成，为94.0309，比历史94.2847低0.2537；同当前执行的full−half仍为+0.7773。

全量85,109场景、25轮的Method17-L保留H＋0.5×D8轨迹监督，删除整个未来预测、未来loss和Scorer的Register输入后，得到 **93.6321**，比完整未来分支baseline **93.3987** 高 **+0.2335** 分。按136个测试log配对bootstrap（10,000次、seed2），差值95%区间为 **[−0.1541, +0.6134]**，跨0；因此目前是无未来版本点估计更高，尚不能宣称删除Register具有稳定收益。该对照同时移除预测、监督和评分输入，不能把差值只归因于Scorer；第5组已完成，为93.8227；相对无Register的+0.1905区间跨0，相对Register进Scorer的+0.4240区间为[+0.0639,+0.8012]。

以上结果均测试最终第25轮last.ckpt，12,146场景全部有效。[逐项证据和分项统计](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/gapfill_results_update_20261103/evidence.json)。编号1、2也已完成，分别为93.2825和94.0309。第5组具体分项及解释见[Method17总结](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/method17_half_ablations/ke/EXPERIMENT_RESULTS_SUMMARY.md:183)和[三组统计](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_register_aux_result_20261103/evidence.json)。

## 1. 五组分别验证什么

| 启动编号／名称 | 训练数据 | Action-DiT | 位置编码 | 未来预测与loss | 预测Register输入Scorer | 主要对照 |
| --- | --- | --- | --- | --- | --- | --- |
| `1`／`original_random_rope` | 全量navtrain，85,109 | 原256宽、30层，随机初始化 | 原连续RoPE：A0…7、R8…39；无新增Action学习PE | EMA DINOv3原生Register，H＋D8未来vMSE | 是 | A31随机＋无RoPE/学习PE 93.4454 |
| `2`／`original_pretrained_rope` | 全量navtrain，85,109 | 原256宽、30层，加载原A28预训练 | 与1相同 | 与1相同 | 是 | 原A28 94.2847；本批1；已完成的预训练无RoPE组93.7786 |
| `4`／`method17_no_register` | 全量navtrain，85,109 | Method17-L，1024宽、24层，随机初始化 | 保留Action RoPE 0…7；Register段不存在 | **整个未来分支及未来loss均不存在** | **否** | 当前L全量baseline 93.3987 |
| `5`／`method17_register_aux` | 全量navtrain，85,109 | 与4相同的L结构 | 原Method17分段RoPE：A0…7、R0…31 | **保留**EMA原生Register预测及H＋D8未来vMSE | **否** | 本批4；当前L全量baseline 93.3987 |
| `half_a28` | 原半量navtrain，42,555 | **与本批2共用同一份预训练Agent配置** | 原连续RoPE；无新增Action学习PE | EMA DINOv3原生Register，H＋D8未来vMSE | 是 | 原半量A28 93.2904；本批2 |

**五组始终保留H＋0.5×D8的轨迹监督。** 第4组不是之前“仅human、无未来”的L实验，第5组也不是“只监督human未来”；两组的D8轨迹监督都保留，第5组的H/D8未来监督也保留。

本批1、2补齐当前加速配方下的“初始化×位置编码”矩阵；本批2与half共用模型，用于检查当前执行下的全量/半量表现。本批4、5与既有L baseline形成“无未来 → 未来仅辅助训练 → 未来再进入Scorer”的对照链。

## 2. 共同训练与测试设置

- **全部25轮**。全量每轮1,330步、合计33,250步；半量每轮665步、合计16,625步。scheduler按实际训练样本数设置，不把half误设成全量周期。
- 训练入口统一`run_training.py`。全量和half都保留独立的18,179场景val，不使用合并trainval的入口；最终navtest为独立12,146场景。
- 默认8节点×每节点8卡、每卡batch1、累积1，全局batch64；训练seed2，BF16，fused AdamW，峰值学习率2e-4，10%预热后cosine。
- 当前视觉统一DINOv3 ViT-L，前视高×宽672×1152，3024个原生patch条件；视觉基座冻结、QV LoRA rank32和下游模块训练。
- 原Action-DiT为hidden256、FFN1024、30层、24 heads×128；L为hidden1024、FFN4096、24层、16 heads×64。Scorer宽度仍256。
- 加速设置统一：DiT关闭梯度重算，推理K/V缓存开启，joint val不读取未来目标图；有未来教师的组使用Teacher batch32和human未来RGB缓存。
- 有未来分支的组：384×384未来图，+0.5…4.0秒共8帧，每帧4个1024维原生DINO Register；EMA decay0.999；默认加噪锚点仍取human未来，输出按H/D8轨迹匹配监督。保留原vMSE的sigma处理和时间权重。
- 第4组根本不构造未来教师、Register输入/输出模块、未来RGB目标或未来评分融合层。第5组保留教师和未来预测loss，但不构造Register评分投影/融合层；Scorer读取轨迹、当前视觉及ego。
- 每轮FP32 val，训练结束自动评测最终`last.ckpt`。**最终测试始终base seed=2、逐场景协议、FP32，每次forward一个场景**，不受训练seed覆盖；不按navtest挑epoch。

预训练指原A28使用的FastWAM初始化文件：

```text
/cpfs29jb/data/zhaozc/project/FastWam_re/checkpoints/ActionDiT_linear_interp_Wan22_alphascale_256hdim_1024ffn_3outdim.pt
```

第2组与half从该预训练初始化重新训练，不从历史A28的已训练`last.ckpt`继续微调。第1、4、5组的DiT预训练路径为`null`。所有组默认`auto_resume=false`、`train_ckpt_path=null`。

## 3. 训练后自动测试：五条启动命令

每组单独选一条，在对应DLC的八个节点执行同一条命令，由平台提供节点rank和master地址。脚本内部调用torchrun，不再额外套一层torchrun。各组使用独立RunID。

```bash
# 1：全量，原Action-DiT随机初始化＋原连续RoPE
DRIVOR_RUN_ID=gapfill_original_random_rope_seed2_run1 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh 1

# 2：全量，原A28预训练＋原连续RoPE，当前加速代码复现
DRIVOR_RUN_ID=gapfill_original_pretrained_rope_seed2_run1 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh 2

# 4：全量，Method17-L保留H＋D8，删除整个未来分支
DRIVOR_RUN_ID=gapfill_method17_no_register_seed2_run1 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh 4

# 5：全量，Method17-L保留H/D8未来辅助loss，Scorer不读Register
DRIVOR_RUN_ID=gapfill_method17_register_aux_seed2_run1 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh 5

# half：原A28半量，保留预训练和原RoPE，当前加速代码复现
DRIVOR_RUN_ID=gapfill_half_a28_seed2_run1 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh half_a28
```

只训练：

```bash
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_training.sh half_a28
```

单独测试（替换为对应实验的checkpoint，并保留相同编号）：

```bash
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/evaluation/run_drivor_gapfill_evaluation.sh 5 /absolute/path/to/last.ckpt
```

只查看配置，不启动训练：

```bash
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh 1 --cfg job --package agent --resolve
```

## 4. 配置与实现入口

| 启动项 | Agent配置 | 训练配置 |
| --- | --- | --- |
| 1 | [original_random_rope](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_original_random_rope.yaml) | [gapfill_original_random_rope](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_original_random_rope.yaml) |
| 2 | [original_pretrained_rope](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_original_pretrained_rope.yaml) | [gapfill_original_pretrained_rope](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_original_pretrained_rope.yaml) |
| 4 | [method17_no_register](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_method17_no_register.yaml) | [gapfill_method17_no_register](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_method17_no_register.yaml) |
| 5 | [method17_register_aux](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_method17_register_aux.yaml) | [gapfill_method17_register_aux](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_method17_register_aux.yaml) |
| half | 与第2组共用Agent | [gapfill_half_a28](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_half_a28.yaml) |

实现复用已经存在的模型路径：原DiT联合预测路径、L规格Action-only路径、联合预测但不融合Register的评分路径。没有修改正在运行的模型实现或默认初始化算法。

[共享启动设置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/drivor_gapfill_common.sh) · [训练入口](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_training.sh) · [训练后自动测试](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh) · [测试入口](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/evaluation/run_drivor_gapfill_evaluation.sh)。

训练入口固定选择该组的数据split、scheduler样本数及预训练路径，避免继承其他任务的半量/全量或初始化覆盖。测试入口选择对应模型结构，加载完整训练checkpoint；此时不再重复加载初始预训练文件。

## 5. 输出与比较方式

默认输出根目录：

```text
DrivoR/exp/action_dit_method17_gapfill/ke/
  training_drivoR_gapfill_<variant>/<RunID>/
  eval_navtest_drivoR_gapfill_<variant>/<RunID>/
```

可用`DRIVOR_GAPFILL_OUTPUT_ROOT`改变该根目录。全量和half均使用已有navtrain metric cache；最终测试使用navtest metric cache。

- 第1与第2组：同RoPE、同加速设置，比较DiT随机/预训练。
- 第1与A31、以及第2与已完成的预训练无RoPE组：比较位置方案时，仍需留意历史初始化随机流的区别。
- 第2与本批half：相同模型配置与执行设置，数据量和25轮内的更新数不同。
- 第4→第5：增加未来辅助训练；第5→现有L全量baseline：增加预测Register的Scorer融合。
- half对历史93.2904、第2对历史94.2847：检查当前执行能否复现旧结果。**11月4日确认**旧full与当前full的主目录D8覆盖及LR日程不相同：旧full训练完成后补入hist3软链接，当前训练增加161个场景、1,271条有效D8监督；LR计划从85,000改为实际85,109。旧half在补入之后训练，新旧half的GT计数一致。Register构建器会清空fallback roots，实际变化来自主目录内容；只关闭fallback不能恢复旧数据。[专项复现审计](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/EXPERIMENT_REVIEW_BY_DATA_SCALE_20261102.md:519)。

初始化检查已经覆盖：两组L消融与当前L baseline的共有参数在同seed下逐位一致；全量原A28与本批half使用相同Agent。保留原初始化算法是为了让复现组含义清楚，不通过额外改变初始化来强行配对历史权重。删除学习PE会改变其后评分融合层的随机数消耗；同seed不能自动等同于和旧A31所有共有参数均相同。删除Register还会改变训练期间的随机数消耗。

## 6. 验证状态

已通过52项配置、行为与启动链检查，覆盖：

- 四组全量/一组half、原DiT/L几何、预训练路径、25轮、加速设置及H＋D8监督。
- 第4组不依赖任何未来RGB，却保留有效D8对训练loss的贡献。
- 第5组未来loss能更新Register head及帧embedding，教师不反向传播；Register扰动不改变Scorer输出，对Register输入无评分梯度。
- 两组L消融的共有参数初始化与当前baseline一致；原A28全量与half模型配置一致。
- 五条训练后自动测试链路均固定测试seed2；五种直接测试入口均选择正确结构、FP32并恢复相应checkpoint。

五组训练入口和五组测试入口共10次真实配置查询均通过。half筛选文件中的60,734个train＋val token及顺序与历史A28完全一致，包含42,555个训练场景和18,179个val场景。配置差异逐项核验：第1组相对A31只改变RoPE/Action PE，第2组相对第1组只恢复预训练，第5组相对当前L baseline只关闭Scorer的Register输入。

行为检查采用小模型和合成目标，只验证路径、梯度和不变量，不产生NAVSIM成绩。配置查询没有启动训练或测试。[完整验证记录](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/gapfill_setup_20261102/validation.json)包含真实启动参数、half数据列表及各配置的差异。

## 7. 原256宽随机DiT：无未来与未来仅辅助监督（2026-11-04配置已准备）

两组以已完成的 **original_random_rope＝93.2825** 为共同基线，均使用全量navtrain85,109、25轮/33,250步、原256宽/30层/24×128随机DiT、原连续RoPE、H＋0.5×D8物理轨迹L1、相同当前DINOv3-L、相同加速设置。Action仍无新增可学习PE。

| 变体 | 未来预测及loss | Register输入Scorer | Agent配置 | 训练配置 |
| --- | --- | --- | --- | --- |
| `original_random_no_register` | **去掉整个未来分支**；无需未来RGB目标 | 否 | [no_register](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_original_random_no_register.yaml) | [gapfill_original_random_no_register](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_original_random_no_register.yaml) |
| `original_random_register_aux` | **保留H/D8 EMA原生Register预测和vMSE**；384×384、8帧×4×1024 | **否** | [register_aux](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_original_random_register_aux.yaml) | [gapfill_original_random_register_aux](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_original_random_register_aux.yaml) |

无未来组保留Action RoPE 0…7、D8轨迹监督，使用物理X-L1的Action-only Agent；不构造EMA未来教师、Register输入/输出或评分融合模块。辅助监督组仍为[A8,R32]，连续RoPE为A0…7/R8…39，R读A、A不读R；未来锚点、H/D8匹配、sigma处理、EMA decay0.999、Teacher batch32、human未来RGB缓存和原loss权重均保留。它相对已完成原随机RoPE基线的Agent配置**仅关闭`future_register.scorer.enabled`**。

这与之前学习PE的无未来H＋D8版本93.6308不同：本次保持原RoPE，用于完整原随机RoPE的“无未来 → 未来仅辅助监督 → Register评分输入”链条。两组的DiT预训练路径固定为`null`，不从历史已训练checkpoint继续训练；DINOv3视觉预训练及QV LoRA保留。

训练后自动测试，每组在8个DLC节点执行同一条对应命令，由平台提供节点rank/master；内部调用torchrun。使用各自独立RunID：

```bash
# 原256宽随机DiT，原RoPE，H+D8，无整个未来分支
DRIVOR_RUN_ID=gapfill_original_random_no_register_seed2_20261104_run1 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh original_random_no_register

# 原256宽随机DiT，原RoPE，保留H/D8未来辅助loss，Scorer不读Register
DRIVOR_RUN_ID=gapfill_original_random_register_aux_seed2_20261104_run1 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh original_random_register_aux
```

默认8×8卡、全局batch64、BF16训练、fused AdamW、峰值学习率2e-4、10%warmup＋cosine；独立val18,179场景、FP32。训练结束测试第25轮`last.ckpt`，**测试固定逐场景base seed=2、FP32、每次forward一个场景**。输出为`exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_<variant>/<RunID>`及对应`eval_navtest_drivoR_gapfill_<variant>/<RunID>`，不与已有五组结果共用RunID。

只看配置，不启动训练：

```bash
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh original_random_register_aux train_test_split/scene_filter=all_scenes train_test_split_synthetic/scene_filter=all_scenes --cfg job --package agent --resolve
```

上面的`all_scenes`只在打印配置时减小输出；实际启动命令仍固定全量navtrain。单独测试时，将编号替换为对应变体名并使用该变体自己训练出的checkpoint：

```bash
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/evaluation/run_drivor_gapfill_evaluation.sh original_random_register_aux /absolute/path/to/this_run/last.ckpt
```

最初准备时状态为配置和命令就绪；**11月4日已将这两组加入第8节的七组DLC续接**。最初63项配置/行为/启动链检查通过，覆盖原256和L两种规格的无未来分支、D8轨迹loss、未来head梯度、Scorer对Register扰动无响应、共有初始参数及自动seed2测试；另外四次真实Hydra训练/测试配置查询通过。[最初配置查询与基线核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/original_random_future_controls_setup_20261104/validation.json)。这些检查不产生NAVSIM性能分数。

### 7.1 两组预训练full位置实验的Register设置

**预训练＋原RoPE复现94.0309**与**预训练＋无RoPE/学习PE93.7786**都启用EMA原生Register、H/D8未来监督，并把预测Register输入Scorer。Action均不能在默认自注意力中读Register。两者相差的是DiT位置方案，不能把这0.2523分差解释成一组使用未来、一组没使用未来。

| 当前full配方，均使用Register评分输入 | 原RoPE | 无RoPE＋Action学习PE | 学习PE方案减原RoPE |
| --- | ---: | ---: | ---: |
| 原DiT随机初始化 | 93.2825 | 93.4454 | +0.1629 |
| 原A28预训练 | 94.0309 | 93.7786 | −0.2523 |

这些方向确实不同；单项位置差及两种初始化的位置收益差区间仍跨0，属于当前权重下的条件性结果，尚不能建立“RoPE对随机/预训练普遍反向作用”的规律。本次新两组先保持原RoPE，单独检查未来分支；[四格对照与配对统计](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/EXPERIMENT_REVIEW_BY_DATA_SCALE_20261102.md:184)。

## 8. 11月4日：A23/A27/A29/A30复现、随机原DiT两组与全量Wan2.1

本批七组均为**全量navtrain 85,109训练＋18,179独立val、25轮、8机×8卡、全局batch64**，与刚完成的当前A28原RoPE94.0309对齐：使用当前主GT目录、按实际85,109计算LR日程、现有加速设置、原连续DiT RoPE。四个A系列复现从同一原Action-DiT预训练权重初始化；两组随机版的DiT预训练为null，视觉DINOv3预训练与QV LoRA保留。A28作为已完成参照，本批不另增加第八组。

| 次序 | 实验／训练配置 | 未来监督 | Register进Scorer | DLC |
| --- | --- | --- | --- | --- |
| 1 | [当前A23复现](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_original_pretrained_a23.yaml) | 删除整个未来分支；保留H＋D8轨迹 | 否 | `dlcslntvvurid4mv` |
| 2 | [当前A27复现](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_original_pretrained_a27.yaml) | H＋D8未来辅助监督 | 否 | `dlc1aktix72nfi39` |
| 3 | [当前A29复现](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_original_pretrained_a29.yaml) | 只监督human未来；轨迹仍为H＋D8 | 否 | `dlcrd7vgrx8497pl` |
| 4 | [当前A30复现](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_original_pretrained_a30.yaml) | 只监督human未来；轨迹仍为H＋D8 | 是 | `dlc16mhamjyg8qtw` |
| 5 | [原256宽随机DiT，无未来](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_original_random_no_register.yaml) | 删除整个未来分支；保留H＋D8轨迹 | 否 | `dlcsbo8i3ld3ajoc` |
| 6 | [原256宽随机DiT，未来仅辅助](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_original_random_register_aux.yaml) | H＋D8未来辅助监督 | 否 | `dlcqj93bfsea2kzc` |
| 7 | [A28＋原生Wan2.1 T2V-1.3B](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_wan21_1p3b.yaml) | H＋D8未来监督；EMA原生Register | 是 | `dlcrd7vgruhrjp07` |

第1～6组使用DDP/BF16训练；第7组沿用已完成半量原生Wan的ZeRO-2、FP32参数＋BF16训练forward，FP32 val。全部训练完成后，用各自第25轮checkpoint自动测试，**逐场景base seed2、FP32、batch1**。

第7组[Agent配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_wan21_1p3b.yaml)明确采用Wan2.1原生维度：hidden1536、FFN8960、freq256、30层、12 heads×128、eps1e−6。每层Self/Cross Attention的Q/K/V/O均1536→1536，Q/K RMSNorm宽1536；对应原生主干、time embedding与time projection的**816个张量已实际加载并逐位核对**，不做权重插值。视觉与Scorer保留256宽，经256→1536投影连接；动作头为1536→3、Register读写为1024↔1536。这些轨迹/视觉适配层随机初始化，不加载Wan的视频patch输入、文本嵌入或视频输出头。[原生权重核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_family_followup_20261104/native_wan_validation.json)。

这批回答的是**当前配方内的未来监督、评分输入与初始化交互**。旧A28训练之后主GT目录补入hist3，而本批使用当前覆盖；本批四组不是对旧缺失D8状态与旧85,000调度的严格回放。A23→A27→已完成A28可比较H/D8未来链条，A23→A29→A30可比较human未来链条；两组随机版加上已完成随机原RoPE93.2825可比较随机原结构的未来链条。

实际续接使用独立RunID；以下是相同实验的完整启动命令，每个DLC的8个节点执行对应一条：

```bash
DRIVOR_RUN_ID=gapfill_original_pretrained_a23_seed2_20261104_013857 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh original_pretrained_a23
DRIVOR_RUN_ID=gapfill_original_pretrained_a27_seed2_20261104_013857 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh original_pretrained_a27
DRIVOR_RUN_ID=gapfill_original_pretrained_a29_seed2_20261104_013857 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh original_pretrained_a29
DRIVOR_RUN_ID=gapfill_original_pretrained_a30_seed2_20261104_013857 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh original_pretrained_a30
DRIVOR_RUN_ID=gapfill_original_random_no_register_seed2_20261104_013857 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh original_random_no_register
DRIVOR_RUN_ID=gapfill_original_random_register_aux_seed2_20261104_013857 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh original_random_register_aux
DRIVOR_RUN_ID=gapfill_wan21_1p3b_seed2_20261104_013857 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh wan21_1p3b
```

**续接状态：2026-11-04 01:51（北京时间）七组均已发布续接，现已全部进入实际训练并完成优化器更新。** 已核验56个节点、448个训练进程，各组rank0～63完整；实际保存的训练场景/filter/log清单与当前A28一致，首批loss有限。原生Wan初期loss较大，仅表示已开始数值有限的训练，不据此宣称已收敛。[七组续接计划](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_family_20261104_013857/plan.json) · [进程及实际配置核验](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_family_20261104_013857/launch_verification.json) · [首批训练记录](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_family_20261104_013857/training_started.json)。其中`dlcqj93bfsea2kzc`原FastWAM已报错，保留其原始容器存活进程，通过独立接续入口复用空闲GPU；不释放容器。其余6个通过现有训练/测试结束后的原生续接槽启动。


## 9. 复现 A28 的七组未来教师与数据消融（2026-11-05）

本组以当前代码复现的全量 A28（navtest seed2：94.030946）为配方基线；每组从同一份 ActionDiT 预训练初始化开始训练，不续训 A28 的已训练 checkpoint。保留原宽256、30层、24×128注意力、原 continuous RoPE、无新增Action PE、Action不读Register、Register读Action、Scorer读取预测Register（project）。H轨迹物理L1＋0.5D8覆盖L1，H/D8配对未来 velocity loss，未来分辨率384×384，8个未来时刻，每时刻4个目标。

| 顺序 | 实验 / 配置简称 | 当前帧 ViT | 未来特征来源 | 未来教师更新 | 数据 | DLC |
|---|---|---|---|---|---|---|
| 1 | `a28_frozen_future` | DINOv3 ViT-L，Q/V LoRA训练 | 原生4个Register，1024维 | 独立初始权重副本，永久冻结 | navtrain 85,109 | `dlcslntvvurid4mv` |
| 2 | `a28_frozen_both` | 原始DINOv3权重，不创建LoRA，ViT冻结 | 原生4个Register，1024维 | 独立冻结ViT | navtrain 85,109 | `dlc1aktix72nfi39` |
| 3 | `a28_dino_patch4` | A28现有DINOv3＋LoRA | DINOv3原生patch空间2×2 pooling→4×1024 | 跟随当前ViT的有效Q/V权重EMA | navtrain 85,109 | `dlcrd7vgrx8497pl` |
| 4 | `a28_vae_patch4` | A28现有DINOv3＋LoRA | 官方Wan2.2 VAE逐帧posterior mean，空间2×2 pooling→4×48 | VAE永久冻结 | navtrain 85,109 | `dlc16mhamjyg8qtw` |
| 5 | `a28_dinov2_ema` | 官方DINOv2 ViT-L/14 reg4＋Q/V LoRA | DINOv2原生4个Register，1024维 | 有效Q/V权重EMA | navtrain 85,109 | `dlcsbo8i3ld3ajoc` |
| 6 | `a28_dinov2_frozen` | A28现有DINOv3＋LoRA | 独立官方DINOv2 ViT-L/14的原生4个Register，1024维 | 永久冻结，不跟随当前ViT | navtrain 85,109 | `dlcqj93bfsea2kzc` |
| 7 | `a28_trainval` | A28现有DINOv3＋LoRA | A28原生4个Register，1024维 | 原EMA | train+val并集103,288 | `dlcrd7vgruhrjp07` |

第5、6组保留原生Register已由用户确认。第2组只冻结ViT：图像neck、ego编码、ActionDiT和Scorer仍训练。第3、4组在同一次未来编码中取得目标，H未来目标直接作为加噪输入的clean anchor，配对H/D8目标用于输出监督；不会继续对旧的原生Register加噪。VAE逐帧编码，不压缩8个未来时间位置，也不采样posterior噪声；48维直接由Register输入/输出适配层处理，Scorer的Register投影同步采用48维。

DINOv2从官方reg4预训练权重严格加载；保留37×37绝对位置表并按原生forward插值。384×384未来图像走patch14 valid卷积（27×27 patch），读取最终归一化的第1～4号Register，排除CLS与patch。当前图像仍按A28的1152×672输入，DINOv2得到48×82原生patch。

全部使用25 epoch、8机×8卡、全局batch64、BF16训练、fused AdamW、DiT关闭gradient checkpointing、推理K/V缓存、未来编码chunk32、当前数据量决定LR日程。训练随机种子沿用2+global_rank；训练后自动以最后一个完整checkpoint做FP32 navtest，逐scene固定种子2、batch1。SDPA后端选择及确定性算法设置沿用复现A28，此组没有额外改动注意力后端。

第7组入口为`run_training_full.py`，先合并、去重train/val日志，再创建训练集和计算scheduler步数。原18,179-scene val已并入训练，只是训练集子集监控；最终指标仍来自独立navtest。第1～6组保持val不参与训练。

训练/测试成功后各节点继续保留24小时；训练或测试失败则保留容器等待排查。`dlcqj93bfsea2kzc`原FastWAM报错后的存活进程继续保留。

下面是本次已准备的独立训练命令；DLC续接由指定容器的原生续接槽执行，请勿在同一容器重复启动。

```bash
DRIVOR_RUN_ID=gapfill_a28_frozen_future_seed2_20261105_083126 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh a28_frozen_future
DRIVOR_RUN_ID=gapfill_a28_frozen_both_seed2_20261105_083126 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh a28_frozen_both
DRIVOR_RUN_ID=gapfill_a28_dino_patch4_seed2_20261105_083126 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh a28_dino_patch4
DRIVOR_RUN_ID=gapfill_a28_vae_patch4_seed2_20261105_083126 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh a28_vae_patch4
DRIVOR_RUN_ID=gapfill_a28_dinov2_ema_seed2_20261105_083126 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh a28_dinov2_ema
DRIVOR_RUN_ID=gapfill_a28_dinov2_frozen_seed2_20261105_083126 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh a28_dinov2_frozen
DRIVOR_RUN_ID=gapfill_a28_trainval_seed2_20261105_083126 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh a28_trainval
```

各组agent配置：`/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_<配置简称>.yaml`；training配置：`/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_<配置简称>.yaml`。

[七组续接计划](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_teachers_20261105_083126/plan.json) · [真实尺寸训练/推理检查](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_teachers_followup_20261105_083126/gpu_smoke.json) · [实际启动参数检查](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_teachers_followup_20261105_083126/launcher_validation.json)。

**续接状态：2026-11-05 08:47发布，08:55完成实际配置核验。** 前六组已进入训练，48节点共384个新训练进程、每组rank0～63完整；实际训练/val场景清单与复现A28一致，训练85,109＋独立val18,179，64个rank的种子均为2+rank。第七组已排在旧Wan实验之后，待其navtest成功完成再启动。56节点检查、93项相关测试、14次实际配置解析、七组真实场景完整训练/更新/10步FP32推理均通过。

[续接发布记录](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_teachers_20261105_083126/activation.json) · [实际配置与rank核验](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_teachers_20261105_083126/launch_verification.json)。

### 9.1 11月6日已完成结果与未来冻结的解释

截至11月7日，本节七组均已完成最终last.ckpt的逐场景seed2/FP32 navtest，每组12,146场景全部有效；包含六项教师消融及当前trainval。这里列正式测试分数，轮末val不替代navtest。

| 实验 | navtest PDMS | 相对当前A28 94.0309 |
| --- | ---: | ---: |
| `a28_frozen_future`：只冻结未来DINOv3原生Register教师 | [**94.1366**][r-GF-a28_frozen_future] | +0.1057 |
| `a28_frozen_both`：当前/未来ViT均冻结，当前不创建LoRA | [**92.5646**][r-GF-a28_frozen_both] | −1.4664 |
| `a28_dino_patch4`：DINOv3 patch4 EMA | [**93.9413**][r-GF-a28_dino_patch4] | −0.0897 |
| `a28_vae_patch4`：冻结Wan2.2 VAE patch4 | [**93.7713**][r-GF-a28_vae_patch4] | −0.2596 |
| `a28_dinov2_ema`：当前/未来DINOv2原生Register | [**94.0391**][r-GF-a28_dinov2_ema] | +0.0081 |
| `a28_dinov2_frozen`：当前DINOv3、冻结未来DINOv2原生Register | [**93.6771**][r-GF-a28_dinov2_frozen] | −0.3538 |
| `a28_trainval`：当前预训练A28，103,288场景 | [**94.7841**][r-GF-a28_trainval] | +0.7532（对94.0309；数据与更新数同时增加） |

“只冻结未来”的+0.1057按136个测试log配对bootstrap、10,000次/seed2得到95%区间[−0.1786, +0.3831]，不支持据这一份权重确认冻结优于EMA。旧93.1478冻结实验是**随机原DiT＋无RoPE/学习PE＋patch4目标**，其正确EMA基线为A32 93.4703；不是本次**预训练A28＋原RoPE＋原生Register**的重复。半量共享在线ViT也不是永久冻结未来ViT；双冻结半量/全量均明显下降，方向一致。

[逐场景结果与进度记录](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_teachers_20261105_083126/progress_20261106_113105.json) · [冻结对照专项证据](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dinov3_freeze_comparison_20261106/evidence.json) · [重新整理文档中的详细解释](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/EXPERIMENT_REVIEW_BY_DATA_SCALE_20261102.md#69-11月6日冻结未来dinov3为何看起来与旧结论相反)。

| 对照，当前版本−当前A28 | ΔPDMS | 136个测试log配对95%区间 |
| --- | ---: | --- |
| A28：只冻结未来DINOv3 | +0.1057 | [-0.1786, +0.3831] |
| A28：当前/未来ViT均冻结，当前不创建LoRA | -1.4664 | [-1.9063, -1.0436] |
| A28：未来DINOv3 patch4 EMA | -0.0897 | [-0.4035, +0.2182] |
| A28：未来冻结Wan2.2 VAE patch4 | -0.2596 | [-0.5522, +0.0282] |
| A28：当前/未来DINOv2-L，未来EMA原生R | +0.0081 | [-0.3486, +0.3572] |
| A28：当前DINOv3、未来冻结DINOv2原生R | -0.3538 | [-0.6694, -0.0357] |

这些区间仅针对现有checkpoint的测试log，不包含独立训练方差。VAE patch4−0.2596及DINO patch4−0.0897均跨0；中间val领先没有转化为当前独立navtest的正增量。双端DINOv2 EMA+0.0081也不能写成升级增益。

当前trainval A28已完成25轮、40,350次更新及12,146场景正式测试，PDMS为[**94.7841**][r-GF-a28_trainval]。相对上一轮当前navtrain A28 94.0309提高+0.7532，区间[+0.3764, +1.1436]；相对本次再次复现94.0420提高+0.7421，区间[+0.3325, +1.1751]。历史同trainval配方F-A28为94.7536，本次仅+0.0305，区间[-0.2629, +0.3240]。103,288个训练场景、预训练原Action-DiT、H＋D8、EMA原生Register进入Scorer的基础配方一致；本次关闭DiT梯度检查点、未来教师batch从4增至32并启用推理K/V缓存。当前navtrain→trainval只改变训练范围及对应LR日程长度，网络与任务loss一致；场景数和优化步数仍同时增加，不能拆成纯数据收益。最后一轮val为96.8356，原val已参加训练，只作训练子集监测。

前序全量原生Wan2.1 1.3B最终为[**84.3662**][r-GF-wan21_1p3b]，12,146/12,146场景有效，测试成功后已启动trainval组。[本次CSV、配置、权重、seed协议及配对区间核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261106/evidence.json)。

[r-GF-a28_frozen_future]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_frozen_future/gapfill_a28_frozen_future_seed2_20261105_083126/2026.11.06.08.55.37.csv
[c-GF-a28_frozen_future]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_frozen_future/gapfill_a28_frozen_future_seed2_20261105_083126/code/hydra/config.yaml
[k-GF-a28_frozen_future]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_frozen_future/gapfill_a28_frozen_future_seed2_20261105_083126/lightning_logs/version_0/checkpoints/last.ckpt
[s-GF-a28_frozen_future]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_frozen_future/gapfill_a28_frozen_future_seed2_20261105_083126/seed_protocol.json
[r-GF-a28_frozen_both]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_frozen_both/gapfill_a28_frozen_both_seed2_20261105_083126/2026.11.06.03.19.48.csv
[c-GF-a28_frozen_both]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_frozen_both/gapfill_a28_frozen_both_seed2_20261105_083126/code/hydra/config.yaml
[k-GF-a28_frozen_both]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_frozen_both/gapfill_a28_frozen_both_seed2_20261105_083126/lightning_logs/version_0/checkpoints/last.ckpt
[s-GF-a28_frozen_both]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_frozen_both/gapfill_a28_frozen_both_seed2_20261105_083126/seed_protocol.json
[r-GF-a28_dino_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dino_patch4/gapfill_a28_dino_patch4_seed2_20261105_083126/2026.11.06.09.04.01.csv
[c-GF-a28_dino_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dino_patch4/gapfill_a28_dino_patch4_seed2_20261105_083126/code/hydra/config.yaml
[k-GF-a28_dino_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dino_patch4/gapfill_a28_dino_patch4_seed2_20261105_083126/lightning_logs/version_0/checkpoints/last.ckpt
[s-GF-a28_dino_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dino_patch4/gapfill_a28_dino_patch4_seed2_20261105_083126/seed_protocol.json
[r-GF-a28_vae_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vae_patch4/gapfill_a28_vae_patch4_seed2_20261105_083126/2026.11.06.10.36.32.csv
[c-GF-a28_vae_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vae_patch4/gapfill_a28_vae_patch4_seed2_20261105_083126/code/hydra/config.yaml
[k-GF-a28_vae_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vae_patch4/gapfill_a28_vae_patch4_seed2_20261105_083126/lightning_logs/version_0/checkpoints/last.ckpt
[s-GF-a28_vae_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vae_patch4/gapfill_a28_vae_patch4_seed2_20261105_083126/seed_protocol.json
[r-GF-a28_dinov2_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov2_ema/gapfill_a28_dinov2_ema_seed2_20261105_083126/2026.11.06.09.51.13.csv
[c-GF-a28_dinov2_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov2_ema/gapfill_a28_dinov2_ema_seed2_20261105_083126/code/hydra/config.yaml
[k-GF-a28_dinov2_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov2_ema/gapfill_a28_dinov2_ema_seed2_20261105_083126/lightning_logs/version_0/checkpoints/last.ckpt
[s-GF-a28_dinov2_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov2_ema/gapfill_a28_dinov2_ema_seed2_20261105_083126/seed_protocol.json
[r-GF-a28_dinov2_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov2_frozen/gapfill_a28_dinov2_frozen_seed2_20261105_083126/2026.11.06.08.29.12.csv
[c-GF-a28_dinov2_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov2_frozen/gapfill_a28_dinov2_frozen_seed2_20261105_083126/code/hydra/config.yaml
[k-GF-a28_dinov2_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov2_frozen/gapfill_a28_dinov2_frozen_seed2_20261105_083126/lightning_logs/version_0/checkpoints/last.ckpt
[s-GF-a28_dinov2_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov2_frozen/gapfill_a28_dinov2_frozen_seed2_20261105_083126/seed_protocol.json
[r-GF-wan21_1p3b]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_wan21_1p3b/gapfill_wan21_1p3b_seed2_20261104_013857/2026.11.05.10.28.29.csv
[c-GF-wan21_1p3b]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_wan21_1p3b/gapfill_wan21_1p3b_seed2_20261104_013857/code/hydra/config.yaml
[k-GF-wan21_1p3b]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_wan21_1p3b/gapfill_wan21_1p3b_seed2_20261104_013857/lightning_logs/version_0/checkpoints/last.fp32.ckpt
[s-GF-wan21_1p3b]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_wan21_1p3b/gapfill_wan21_1p3b_seed2_20261104_013857/seed_protocol.json

## 10. 当前全量预训练 A28：实时教师、重跑、顺序、双向与四种 patch 教师（2026-11-06）

用户确认共 **8组**：前7组按现有7个DLC顺序续接，第8组V-JEPA2.1在第7组V-JEPA2训练、完整navtest之后继续。此处的SAM沿用已确认的 **SAM1 ViT-L**。截至2026-11-06 12:51，前6组已启动并完成首个训练更新；第7、8组的自动续接已部署。实际核验记录见本节末尾。

共同配方为当前加速版 **全量navtrain＋预训练原ActionDiT A28**，不是随机初始化版：85,109训练场景、18,179独立val场景，25轮、8节点×8GPU、全局batch64；ActionDiT为256宽、FFN1024、30层、24×128头，加载相同FastWAM/Wan适配权重。当前DINOv3 ViT-L的Q/V LoRA保持训练；H＋0.5 D8轨迹L1、H＋D8未来velocity监督、32个R、预测R detach后送Scorer都沿用A28。训练BF16，val与最终navtest FP32；训练seed2并按rank派生，最终navtest逐场景seed2。沿用现有SDPA与加速设置，不额外开启严格确定性训练。

| 序号 | 消融 | DLC | 训练配置 | 未来教师与注意力 |
| --- | --- | --- | --- | --- |
| 1 | 共享当前ViT的实时权重 | `dlcslntvvurid4mv` | [a28_shared_vit](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_shared_vit.yaml) | native R；shared、无EMA；未来提取stop-grad |
| 2 | 再次重跑当前A28 | `dlc1aktix72nfi39` | [a28_repeat](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_repeat.yaml) | native R；默认EMA，配方不变 |
| 3 | Register放在Action前 | `dlcrd7vgrx8497pl` | [a28_register_first](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_register_first.yaml) | native R；EMA；仅交换序列顺序 |
| 4 | Action与Register双向可见 | `dlc16mhamjyg8qtw` | [a28_bidirectional](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_bidirectional.yaml) | native R；EMA；两段互相读 |
| 5 | SAM1 ViT-L未来patch | `dlcsbo8i3ld3ajoc` | [a28_sam1_patch4](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_sam1_patch4.yaml) | 独立冻结官方图像编码器，patch→2×2 |
| 6 | SAM3未来patch | `dlcqj93bfsea2kzc` | [a28_sam3_patch4](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_sam3_patch4.yaml) | 独立冻结官方图像trunk，patch→2×2 |
| 7 | V-JEPA2 ViT-L未来patch | `dlcrd7vgruhrjp07` | [a28_vjepa2_patch4](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_vjepa2_patch4.yaml) | 等当前trainval训练、navtest完成；冻结官方target encoder |
| 8 | V-JEPA2.1 ViT-L未来patch | 同第7个DLC | [a28_vjepa21_patch4](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_vjepa21_patch4.yaml) | 等第7组训练、navtest完成；冻结官方EMA encoder |

第1组的stop-grad只关闭**未来图像编码路径**，当前图像编码器仍通过当前场景特征获得联合loss梯度；它不会把整个future loss对当前场景的梯度也切掉。共享教师与EMA教师在LoRA初始化为零时的首步训练loss一致，后续差异来自权重跟随方式。

第3组保留A28原有的 **continuous RoPE**：序列从`[A8|R32]`变成`[R32|A8]`，Action相位因此从0…7变为32…39，和历史半量前置消融一致。这组同时反映顺序及其原连续位置分配，不是独立分段RoPE下的纯排列对照。第4组增加Action读取R的通路；默认A28已允许R读Action。两组都保持Scorer读取预测R。

四种新教师全部输入384×384的独立未来帧，取原生patch网格，空间2×2平均池化至每帧4个1024维token；8帧合计32个。**同一份池化特征同时作为加噪锚点和未来监督目标**，没有给原生Register加噪、却用patch监督的混配。SAM1读最后一个图像block、去掉neck和分割头；SAM3使用官方1024宽、32层、patch14图像trunk，384输入原生27×27网格，不能把它虚构为24层普通ViT-L。V-JEPA2为保持官方时空stem，将单帧复制为一个tubelet；不混合相邻未来时刻。V-JEPA2.1使用官方384图像路径。未来教师永久冻结，当前DINOv3 LoRA继续更新。

独立手动启动命令如下；多节点启动须设置`NNODES=8`、`NPROC_PER_NODE=8`、各节点`NODE_RANK`、同组`MASTER_ADDR/MASTER_PORT`和唯一`DRIVOR_RUN_ID`。本次续接包装脚本已包含这些设置，不需要重复手动启动。

```bash
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh a28_shared_vit
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh a28_repeat
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh a28_register_first
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh a28_bidirectional
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh a28_sam1_patch4
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh a28_sam3_patch4
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh a28_vjepa2_patch4
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh a28_vjepa21_patch4
```

权重已经实际加载验证：SAM1加载345个图像编码器张量，SAM3加载420个官方图像trunk张量；其余分割／检测张量不加载。V-JEPA2加载292个官方`target_encoder`张量，V-JEPA2.1加载302个官方`ema_encoder`张量。全部使用已有本地官方发布权重。

验证记录：[16次实际训练/测试启动器配置解析](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_live_order_teachers_20261106_123415/launcher_validation.json)、[8组真实样本GPU验证](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_live_order_teachers_20261106_123415/gpu_smoke.json)、[121项测试通过](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_live_order_teachers_20261106_123415/test_validation.json)。真实样本验证覆盖64候选、H＋D8未来目标、完整loss反传和optimizer step、固定教师参数不变，以及禁止未来教师参与FP32部署推理；这些验证不报告NAVSIM性能。

续接采用独立的[节点等待程序](/cpfs29jb/data/zhaozc/project/drive_future/environment/dlc_a28_followup_node.py)：上一组8个节点成功退出、12,146个有效场景的正式navtest CSV落盘、GPU空闲，且8节点全部就绪后才启动。第8组有独立阶段屏障。旧续接的不同批次使用同名锁，会在完成后互相等待；本批以完整操作路径区分锁，不依赖旧锁放行，不向旧训练、保留进程发送终止信号。成功后的等待程序保留24小时，失败无限期保留；旧保留进程仍保留，因此不承诺容器在24小时后自动删除。

本次操作目录：[chain_a28_live_order_teachers_20261106_123415](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_live_order_teachers_20261106_123415)。[生产启动核验](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_live_order_teachers_20261106_123415/launch_verification.json)确认前6组共384个训练rank、每组64个派生种子、实际场景数、与当前A28相同的数据清单以及首个训练更新；首次核验时第7、8组尚未启动；第7组V-JEPA2已在trainval测试成功后接棒，第8组仍等待其完整测试。55节点直接通过终端核验；SAM1组node4的服务端终端连接关闭，改用该节点实时等待程序心跳、8个rank种子日志及已完成的64-rank同步训练更新核验，原始连接失败记录保留在操作目录中。本批最新正式指标见10.2。

### 10.1 SAM1 首次运行超时与恢复（2026-11-06 13:49核验）

SAM1初次运行完成首个已记录的训练更新后，在13:18触发30分钟NCCL超时，8节点均已退出训练并无限期保留。**首发错误是node2/global rank 18的DataLoader worker 2读取地图失败，而不是SAM1编码器或注意力计算报错。** [原始异常栈](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_live_order_teachers_20261106_123415/sam1_first_exception.txt)沿`Dataset.__getitem__ → Scene.from_scene_dict_list → GPKGMapsDB.load_vector_layer → pyogrio.read_dataframe`，报`GeoPackage`必需表`gpkg_spatial_ref_sys`或`gpkg_contents`缺失。该rank无法获取后续batch，其他rank等待buffer广播或梯度归约，最终由NCCL watchdog报超时；不能把最后的NCCL报错当成首发原因。

此前SAM1组`navtrain_patch_teacher_sam1_frozen_seed2_20261101_204422`已完成25轮训练及12,146场景正式测试，PDMS **93.4949**。与本次初跑实际保存的配置相比，`agent/trainer/runtime/dataloader`仅有3项设计内差异：DiT随机初始化改为A28预训练、无RoPE改为连续RoPE、学习action PE改为无额外action PE。SAM1官方ViT-L、345张量权重加载、384×384未来分辨率、原生patch→2×2池化、完全冻结及teacher batch=32相同；NCCL版本和日志中通信参数也相同。因此此前成功与本次失败并不构成SAM1架构消融结论相反。

排查时四份实际地图均包含必需表，SQLite `quick_check`全部通过；地图路径正确。[地图核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_live_order_teachers_20261106_123415/sam1_map_audit.json)。同一8节点64卡在不调用模型的条件下完成100轮广播、梯度大小归约和25MiB归约，全部通过。**已确认地图读取异常导致训练中断；当时为何读取失败，仍未定位到共享文件系统或GDAL/SQLite的具体触发机制，不能声称地图持续损坏或已证明某个通信库bug。**

已在原DLC `dlcsbo8i3ld3ajoc`按原配方重新启动，保留旧失败记录和所有保留进程；未修改模型、数据、seed或精度，新增独立run目录、通信端口及NCCL故障轨迹记录。新run为`gapfill_a28_sam1_patch4_seed2_recovery_20261106_134101`。截至13:49，已连续完成**25次真实64-rank训练更新**，通过此前出错位置；64个派生种子均为`2+global_rank`，首个更新的loss与初跑日志一致，实际保存的`agent/trainer/runtime/dataloader/seed`逐项相同。[恢复核验及诊断记录](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/recovery_a28_sam1_20261106_134101/launch_verification.json)。以上是11月6日的启动核验；截至11月7日14:43，恢复组已完成25轮、33,250次更新，正在正式navtest，暂未形成完整CSV。旧失败run与恢复run仍分别保留。

### 10.2 本批正式结果与未完成项（2026-11-08 16:08）

| 实验 | 固定seed2/FP32 navtest | 相对同批EMA A28 | 136个log配对95%区间 |
| --- | ---: | ---: | --- |
| A28再次复现：EMA原生Register | [**94.0420**][r-GF-a28_repeat] | +0.0000 | 同批基线 |
| 共享当前ViT实时权重，未来stop-grad，不用EMA | [**93.8786**][r-GF-a28_shared_vit] | -0.1634 | [-0.4584, +0.1283] |
| Register前置，保持单向可见性 | [**93.8193**][r-GF-a28_register_first] | -0.2228 | [-0.4982, +0.0539] |
| Action与Register双向可见 | [**94.0517**][r-GF-a28_bidirectional] | +0.0097 | [-0.2906, +0.3084] |

再次训练的A28为[**94.0420**][r-GF-a28_repeat]，上一轮当前代码复现为94.0309，差+0.0111，区间[-0.2486, +0.2856]；两份实际保存的`agent/trainer/runtime/dataloader/seed`逐项一致。这是相同训练seed2的再次训练，不是新增独立训练seed；接近的分数不证明GPU反向逐位确定。相对历史全量A28 94.2847仍为-0.2426，区间[-0.5390, +0.0551]，不能把历史GT覆盖、LR和数值执行的混杂自动归为单一原因。

共享实时未来ViT相对本次EMA为-0.1634，与历史半量共享模式−0.2897的点估计方向一致；独立冻结未来ViT则为正点估计。 这里的冻结值指第一次94.1366；11月10日同配方重跑已为93.9632，相对EMA主实验−0.0788，当前不能保留稳定正收益结论。这是两种不同的“关闭EMA”，不再拿半量shared与全量frozen当作同一消融的反转。全量shared及frozen相对EMA的区间均跨0，frozen−shared为+0.2581、区间[-0.0143, +0.5125]，仍不足以建立跨训练seed的稳定排名。未来编码stop-grad只阻断未来目标的直接反传，当前帧ViT的LoRA仍由联合训练更新。

Register前置为负点估计，双向注意力几乎持平，两项相对同批A28的区间均跨0。原DiT采用continuous RoPE，前置后Action相位从0…7移到32…39；Method17的分段RoPE前置保留各段相位，因此两者并不是相同的位置改动。原DiT全量前置增量与Method17半量前置+0.2130之差为-0.4358，区间[-0.8115, -0.0568]；这些固定权重的条件性反差值得保留，但数据量、初始化与RoPE机制同时不同，不能据此确定架构因果。新的原DiT全量双向+0.0097与Method17半量+0.1453同为正点估计，已不能继续用历史原DiT半量−0.1633代表所有原DiT。

| 本批外部未来教师 | 状态 | 完整navtest |
| --- | --- | --- |
| SAM1官方ViT-L patch4，恢复run | 25轮与完整seed2/FP32测试完成 | [**93.7514**][r-GF-a28_sam1_patch4] |
| SAM3官方图像trunk patch4 | 25轮与完整seed2/FP32测试完成 | [**93.8918**][r-GF-a28_sam3_patch4] |
| V-JEPA2-L patch4 | 25轮与完整seed2/FP32测试完成 | [**93.7260**][r-GF-a28_vjepa2_patch4] |
| V-JEPA2.1-L patch4 | 25轮与完整seed2/FP32测试完成 | [**94.0265**][r-GF-a28_vjepa21_patch4] |

SAM1仅使用恢复run `gapfill_a28_sam1_patch4_seed2_recovery_20261106_134101`作为后续结果来源；首次地图读取失败不构成性能记录。四组均有8节点成功退出和12,146场景有效CSV；V-JEPA2.1现已完成，详细比较见10.4。[本次129份CSV、配置与配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a27_repeat_audit_20261108/evidence.json)。

[r-GF-a28_trainval]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_trainval/gapfill_a28_trainval_seed2_20261105_083126/2026.11.06.14.44.06.csv
[c-GF-a28_trainval]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_trainval/gapfill_a28_trainval_seed2_20261105_083126/code/hydra/config.yaml
[k-GF-a28_trainval]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_trainval/gapfill_a28_trainval_seed2_20261105_083126/lightning_logs/version_0/checkpoints/last.ckpt
[s-GF-a28_trainval]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_trainval/gapfill_a28_trainval_seed2_20261105_083126/seed_protocol.json
[r-GF-a28_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_repeat/gapfill_a28_repeat_seed2_20261106_123415/2026.11.07.12.53.11.csv
[c-GF-a28_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_repeat/gapfill_a28_repeat_seed2_20261106_123415/code/hydra/config.yaml
[k-GF-a28_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_repeat/gapfill_a28_repeat_seed2_20261106_123415/lightning_logs/version_0/checkpoints/last.ckpt
[s-GF-a28_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_repeat/gapfill_a28_repeat_seed2_20261106_123415/seed_protocol.json
[r-GF-a28_shared_vit]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_shared_vit/gapfill_a28_shared_vit_seed2_20261106_123415/2026.11.07.13.07.35.csv
[c-GF-a28_shared_vit]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_shared_vit/gapfill_a28_shared_vit_seed2_20261106_123415/code/hydra/config.yaml
[k-GF-a28_shared_vit]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_shared_vit/gapfill_a28_shared_vit_seed2_20261106_123415/lightning_logs/version_0/checkpoints/last.ckpt
[s-GF-a28_shared_vit]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_shared_vit/gapfill_a28_shared_vit_seed2_20261106_123415/seed_protocol.json
[r-GF-a28_register_first]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_register_first/gapfill_a28_register_first_seed2_20261106_123415/2026.11.07.13.08.07.csv
[c-GF-a28_register_first]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_register_first/gapfill_a28_register_first_seed2_20261106_123415/code/hydra/config.yaml
[k-GF-a28_register_first]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_register_first/gapfill_a28_register_first_seed2_20261106_123415/lightning_logs/version_0/checkpoints/last.ckpt
[s-GF-a28_register_first]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_register_first/gapfill_a28_register_first_seed2_20261106_123415/seed_protocol.json
[r-GF-a28_bidirectional]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_bidirectional/gapfill_a28_bidirectional_seed2_20261106_123415/2026.11.07.12.51.16.csv
[c-GF-a28_bidirectional]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_bidirectional/gapfill_a28_bidirectional_seed2_20261106_123415/code/hydra/config.yaml
[k-GF-a28_bidirectional]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_bidirectional/gapfill_a28_bidirectional_seed2_20261106_123415/lightning_logs/version_0/checkpoints/last.ckpt
[s-GF-a28_bidirectional]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_bidirectional/gapfill_a28_bidirectional_seed2_20261106_123415/seed_protocol.json

### A28消融系列：随机初始化、冻结patch教师也纳入统一结果表

**这些实验均归入A28消融系列。** A28主实验为预训练原Action-DiT＋原RoPE，最新正式PDMS94.0420；随机初始化、无RoPE／学习PE、冻结未来DINO和patch读出都是该系列的消融因素。下表汇总此前分散记录的随机配方实验，与A28主实验并列；全部使用全量navtrain85,109场景、最终权重、逐场景seed2／FP32测试，12,146场景有效。

| A28消融实验 | DiT初始化／位置 | 未来分支或改动 | navtest PDMS | Δ对A28 94.0420 |
| --- | --- | --- | ---: | ---: |
| A28主实验（[配置][c-GF-a28_repeat]） | 预训练／原RoPE | DINOv3 EMA原生Register，Scorer读R | [**94.0420**][r-GF-a28_repeat] | +0.0000 |
| A31：完整未来分支（[配置][c-NPE-register]） | 随机／无RoPE＋学习PE | DINOv3 EMA原生Register，Scorer读R | [**93.4454**][r-NPE-register] | -0.5966 |
| 随机DiT原RoPE：完整未来分支（[配置][c-GF-original_random_rope]） | 随机／原RoPE | DINOv3 EMA原生Register，Scorer读R | [**93.2825**][r-GF-original_random_rope] | -0.7595 |
| A32：DINOv3 EMA patch4（[配置][c-NPE-dino_patch4]） | 随机／无RoPE＋学习PE | EMA DINOv3原生patch池化4个/帧；Scorer读未来token | [**93.4703**][r-NPE-dino_patch4] | -0.5717 |
| A33：Wan VAE patch4（[配置][c-NPE-vae_patch4]） | 随机／无RoPE＋学习PE | 未来冻结Wan VAE，patch池化4个/帧、宽48；Scorer读未来token | [**93.5978**][r-NPE-vae_patch4] | -0.4442 |
| 随机DiT：仅H、无未来（[配置][c-NPE-human_only]） | 随机／无RoPE＋学习PE | 删除整个未来分支与D8轨迹监督，仅保留H；Scorer不读R | [**92.9005**][r-NPE-human_only] | -1.1415 |
| 随机DiT：H＋D8、无未来（[配置][c-NPE-human_diverse8]） | 随机／无RoPE＋学习PE | 保留H＋0.5D8轨迹监督，删除未来分支；Scorer不读R | [**93.6308**][r-NPE-human_diverse8] | -0.4112 |
| 冻结未来DINOv3＋patch4（[配置][c-PT-dinov3_frozen]） | 随机／无RoPE＋学习PE | 当前DINOv3 LoRA；未来独立冻结DINOv3，原生patch池化4个/帧 | [**93.1478**][r-PT-dinov3_frozen] | -0.8942 |
| 冻结未来DINOv2＋patch4（[配置][c-PT-dinov2_frozen]） | 随机／无RoPE＋学习PE | 当前DINOv3 LoRA；未来独立冻结DINOv2，原生patch池化4个/帧 | [**93.6196**][r-PT-dinov2_frozen] | -0.4224 |
| SAM1冻结未来patch4（[配置][c-PT-sam1_frozen]） | 随机／无RoPE＋学习PE | 当前DINOv3 LoRA；未来独立冻结SAM1，原生patch池化4个/帧 | [**93.4949**][r-PT-sam1_frozen] | -0.5472 |
| SAM3冻结未来patch4（[配置][c-PT-sam3_frozen]） | 随机／无RoPE＋学习PE | 当前DINOv3 LoRA；未来独立冻结SAM3，原生patch池化4个/帧 | [**93.6047**][r-PT-sam3_frozen] | -0.4373 |
| V-JEPA2冻结未来patch4（[配置][c-PT-vjepa2_frozen]） | 随机／无RoPE＋学习PE | 当前DINOv3 LoRA；未来独立冻结V-JEPA2，原生patch池化4个/帧 | [**93.0120**][r-PT-vjepa2_frozen] | -1.0300 |
| V-JEPA2.1冻结未来patch4（[配置][c-PT-vjepa21_frozen]） | 随机／无RoPE＋学习PE | 当前DINOv3 LoRA；未来独立冻结V-JEPA2.1，原生patch池化4个/帧 | [**93.5363**][r-PT-vjepa21_frozen] | -0.5058 |
| 双端DINOv2 EMA patch4（随机DiT）（[配置][c-PT-dinov2_ema]） | 随机／无RoPE＋学习PE | 当前DINOv2 LoRA；未来DINOv2 EMA，原生patch池化4个/帧 | [**93.0266**][r-PT-dinov2_ema] | -1.0154 |
| 随机DiT原RoPE：无未来（[配置][c-GF-original_random_no_register]） | 随机／原RoPE | 保留H＋0.5D8轨迹监督，删除整个未来分支；Scorer不读R | [**93.5346**][r-GF-original_random_no_register] | -0.5074 |
| 随机DiT原RoPE：未来仅辅助（[配置][c-GF-original_random_register_aux]） | 随机／原RoPE | 保留H＋D8未来监督，Scorer不读R | [**93.6144**][r-GF-original_random_register_aux] | -0.4276 |

冻结未来DINOv3＋patch4为**93.1478**，冻结未来DINOv2＋patch4为**93.6196**：未来目标均来自原生patch空间2×2池化，教师永久冻结，当前DINOv3 LoRA继续训练。两组都直接归入A28主表。同随机／学习PE配方下，DINOv2比DINOv3高**0.4718**；SAM3冻结patch4为93.6047，比冻结DINOv3高0.4569。这里“不用Register”指目标不取ViT原生Register，DiT仍预测池化后的32个未来token并交给Scorer。

Δ对A28记录整套配置的总差值；冻结或编码器替换的效果应对同初始化、位置与读出的基线比较。当前预训练配方的冻结DINOv3/DINOv2原生Register94.1366／93.6771，以及EMA DINOv3 patch4 93.9413也属于同一A28系列，在主表中分别注明。半量和trainval继续单列。

[A28统一消融主表：39项完成、5项待测](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/A28_FAMILY_HISTORY_AND_CURRENT_20261106.md) · [冻结与pooling的配置、CSV及配对统计](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_teacher_comparison_20261108/evidence.json)。这些是已完成实验的归档合并，未增加总实验数量。

### 10.3 三组新完成教师的结果解释

| 未来教师，当前帧仍为DINOv3 LoRA | 固定seed2/FP32 navtest | Δ对同批A28 94.0420 | 136个log配对95%区间 |
| --- | ---: | ---: | --- |
| 冻结SAM1 ViT-L，原生patch→2×2 | [**93.7514**][r-GF-a28_sam1_patch4] | -0.2906 | [-0.6369, +0.0555] |
| 冻结SAM3官方图像主干，原生patch→2×2 | [**93.8918**][r-GF-a28_sam3_patch4] | -0.1502 | [-0.4816, +0.1526] |
| 冻结V-JEPA2 ViT-L，原生patch→2×2 | [**93.7260**][r-GF-a28_vjepa2_patch4] | -0.3160 | [-0.7293, +0.0615] |

三组均完成25轮、33,250次更新、8节点成功退出，以及12,146个有效、唯一场景的逐场景seed=2/FP32最终测试。当前帧仍由DINOv3 ViT-L的Q/V LoRA编码；只把未来教师换为独立冻结的官方图像编码器。未来384×384，原生patch空间2×2池化为每帧4个1024维token，8帧共R32；同一表示用于加噪和监督，预测R仍进入Scorer。保留预训练原Action-DiT、原continuous RoPE及H＋0.5D8。SAM1采用成功恢复run的最终权重，最初地图读取失败的run不计作性能结果。

**本次没有看到替换未来教师带来增益。** SAM3的点估计最接近A28，但三项相对A28的配对区间均跨0；SAM3−SAM1为+0.1404、区间[−0.2247,+0.4887]，SAM3−V-JEPA2为+0.1658、区间[−0.2471,+0.5897]，不能建立稳定教师排名。区间只描述固定训练权重的测试log不确定性，不包含独立训练seed的方差。

相对同为patch4的DINOv3 EMA目标93.9413，SAM1、SAM3、V-JEPA2分别为−0.1899、−0.0495、−0.2153，区间也均跨0。这三项还改变了教师更新方式；与冻结DINOv3原生Register 94.1366比较又混有目标读出差异，不能将总分差单独归因于预训练语义质量。相对A28的TTC分别下降0.7986、0.6175、0.8233个百分点，而SAM3/V-JEPA2的EP分别提高0.1741/0.1526；分项显示取舍，不证明具体网络机制。

旧随机DiT＋无RoPE/学习PE的SAM3比其DINOv3 EMA patch4基线高0.1344，本次预训练＋原RoPE下相对DINOv3 EMA patch4为−0.0495。当前区间跨0，且初始化和位置配方不同，不能把这两个小增量的正负当成已确认的架构反转。V-JEPA2在这两套patch4配方中均为负点估计。新结果也不改变“实时共享、独立永久冻结、EMA是三种不同教师模式”的判断。

SAM1/SAM3/V-JEPA2最后一轮val分别93.1531/92.8498/92.8537，顺序与navtest不同；最终结论以上述navtest为准。V-JEPA2.1独立冻结未来教师现已完成（2026-11-08 16:08），成绩94.0265，详细比较见下方最新结果；双端编码器＋EMA属于另组实验，最新完成结果见本页后续更新。

[本次129份CSV、配置与配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a27_repeat_audit_20261108/evidence.json)。

下一批七组的配置、续接和独立DLC安排见[双端EMA实验文档](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/A28_DUAL_BACKBONE_EMA_EXPERIMENTS_20261107.md)；其当前训练状态单列，不与上述独立冻结未来教师混用。

[r-GF-a28_sam1_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_sam1_patch4/gapfill_a28_sam1_patch4_seed2_recovery_20261106_134101/2026.11.07.15.12.49.csv
[c-GF-a28_sam1_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_sam1_patch4/gapfill_a28_sam1_patch4_seed2_recovery_20261106_134101/code/hydra/config.yaml
[s-GF-a28_sam1_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_sam1_patch4/gapfill_a28_sam1_patch4_seed2_recovery_20261106_134101/seed_protocol.json
[k-GF-a28_sam1_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_sam1_patch4/gapfill_a28_sam1_patch4_seed2_recovery_20261106_134101/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_sam3_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_sam3_patch4/gapfill_a28_sam3_patch4_seed2_20261106_123415/2026.11.07.16.28.24.csv
[c-GF-a28_sam3_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_sam3_patch4/gapfill_a28_sam3_patch4_seed2_20261106_123415/code/hydra/config.yaml
[s-GF-a28_sam3_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_sam3_patch4/gapfill_a28_sam3_patch4_seed2_20261106_123415/seed_protocol.json
[k-GF-a28_sam3_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_sam3_patch4/gapfill_a28_sam3_patch4_seed2_20261106_123415/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_vjepa2_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa2_patch4/gapfill_a28_vjepa2_patch4_seed2_20261106_123415/2026.11.07.15.09.41.csv
[c-GF-a28_vjepa2_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vjepa2_patch4/gapfill_a28_vjepa2_patch4_seed2_20261106_123415/code/hydra/config.yaml
[s-GF-a28_vjepa2_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa2_patch4/gapfill_a28_vjepa2_patch4_seed2_20261106_123415/seed_protocol.json
[k-GF-a28_vjepa2_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vjepa2_patch4/gapfill_a28_vjepa2_patch4_seed2_20261106_123415/lightning_logs/version_0/checkpoints/last.ckpt

[r-NPE-register]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_register/navtrain_random_pe_register_seed2_20261101_014110/2026.11.02.01.20.24.csv
[c-NPE-register]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/training_drivoR_navtrain_random_pe_register/navtrain_random_pe_register_seed2_20261101_014110/code/hydra/config.yaml
[s-NPE-register]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_register/navtrain_random_pe_register_seed2_20261101_014110/seed_protocol.json
[k-NPE-register]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/training_drivoR_navtrain_random_pe_register/navtrain_random_pe_register_seed2_20261101_014110/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-original_random_rope]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_original_random_rope/gapfill_original_random_rope_seed2_20261102_214942/2026.11.03.22.07.28.csv
[c-GF-original_random_rope]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_original_random_rope/gapfill_original_random_rope_seed2_20261102_214942/code/hydra/config.yaml
[s-GF-original_random_rope]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_original_random_rope/gapfill_original_random_rope_seed2_20261102_214942/seed_protocol.json
[k-GF-original_random_rope]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_original_random_rope/gapfill_original_random_rope_seed2_20261102_214942/lightning_logs/version_0/checkpoints/last.ckpt
[r-NPE-dino_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_dino_patch4/navtrain_random_pe_dino_patch4_seed2_20261101_014110/2026.11.02.01.21.42.csv
[c-NPE-dino_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/training_drivoR_navtrain_random_pe_dino_patch4/navtrain_random_pe_dino_patch4_seed2_20261101_014110/code/hydra/config.yaml
[s-NPE-dino_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_dino_patch4/navtrain_random_pe_dino_patch4_seed2_20261101_014110/seed_protocol.json
[k-NPE-dino_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/training_drivoR_navtrain_random_pe_dino_patch4/navtrain_random_pe_dino_patch4_seed2_20261101_014110/lightning_logs/version_0/checkpoints/last.ckpt
[r-NPE-vae_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_vae_patch4/navtrain_random_pe_vae_patch4_seed2_20261101_014110/2026.11.02.03.03.16.csv
[c-NPE-vae_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/training_drivoR_navtrain_random_pe_vae_patch4/navtrain_random_pe_vae_patch4_seed2_20261101_014110/code/hydra/config.yaml
[s-NPE-vae_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_vae_patch4/navtrain_random_pe_vae_patch4_seed2_20261101_014110/seed_protocol.json
[k-NPE-vae_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/training_drivoR_navtrain_random_pe_vae_patch4/navtrain_random_pe_vae_patch4_seed2_20261101_014110/lightning_logs/version_0/checkpoints/last.ckpt
[r-NPE-human_only]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_human_only/navtrain_random_pe_human_only_seed2_20261101_014110/2026.11.01.17.58.32.csv
[c-NPE-human_only]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/training_drivoR_navtrain_random_pe_human_only/navtrain_random_pe_human_only_seed2_20261101_014110/code/hydra/config.yaml
[s-NPE-human_only]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_human_only/navtrain_random_pe_human_only_seed2_20261101_014110/seed_protocol.json
[k-NPE-human_only]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/training_drivoR_navtrain_random_pe_human_only/navtrain_random_pe_human_only_seed2_20261101_014110/lightning_logs/version_0/checkpoints/last.ckpt
[r-NPE-human_diverse8]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_human_diverse8/navtrain_random_pe_human_diverse8_seed2_20261101_014110/2026.11.01.18.15.40.csv
[c-NPE-human_diverse8]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/training_drivoR_navtrain_random_pe_human_diverse8/navtrain_random_pe_human_diverse8_seed2_20261101_014110/code/hydra/config.yaml
[s-NPE-human_diverse8]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_human_diverse8/navtrain_random_pe_human_diverse8_seed2_20261101_014110/seed_protocol.json
[k-NPE-human_diverse8]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/training_drivoR_navtrain_random_pe_human_diverse8/navtrain_random_pe_human_diverse8_seed2_20261101_014110/lightning_logs/version_0/checkpoints/last.ckpt
[r-PT-dinov3_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/eval_navtest_drivoR_navtrain_patch_teacher_dinov3_frozen/navtrain_patch_teacher_dinov3_frozen_seed2_20261101_204422/2026.11.02.20.14.56.csv
[c-PT-dinov3_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/training_drivoR_navtrain_patch_teacher_dinov3_frozen/navtrain_patch_teacher_dinov3_frozen_seed2_20261101_204422/code/hydra/config.yaml
[s-PT-dinov3_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/eval_navtest_drivoR_navtrain_patch_teacher_dinov3_frozen/navtrain_patch_teacher_dinov3_frozen_seed2_20261101_204422/seed_protocol.json
[k-PT-dinov3_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/training_drivoR_navtrain_patch_teacher_dinov3_frozen/navtrain_patch_teacher_dinov3_frozen_seed2_20261101_204422/lightning_logs/version_0/checkpoints/last.ckpt
[r-PT-dinov2_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/eval_navtest_drivoR_navtrain_patch_teacher_dinov2_frozen/navtrain_patch_teacher_dinov2_frozen_seed2_20261101_204422/2026.11.03.00.13.16.csv
[c-PT-dinov2_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/training_drivoR_navtrain_patch_teacher_dinov2_frozen/navtrain_patch_teacher_dinov2_frozen_seed2_20261101_204422/code/hydra/config.yaml
[s-PT-dinov2_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/eval_navtest_drivoR_navtrain_patch_teacher_dinov2_frozen/navtrain_patch_teacher_dinov2_frozen_seed2_20261101_204422/seed_protocol.json
[k-PT-dinov2_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/training_drivoR_navtrain_patch_teacher_dinov2_frozen/navtrain_patch_teacher_dinov2_frozen_seed2_20261101_204422/lightning_logs/version_0/checkpoints/last.ckpt
[r-PT-sam1_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/eval_navtest_drivoR_navtrain_patch_teacher_sam1_frozen/navtrain_patch_teacher_sam1_frozen_seed2_20261101_204422/2026.11.02.21.32.35.csv
[c-PT-sam1_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/training_drivoR_navtrain_patch_teacher_sam1_frozen/navtrain_patch_teacher_sam1_frozen_seed2_20261101_204422/code/hydra/config.yaml
[s-PT-sam1_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/eval_navtest_drivoR_navtrain_patch_teacher_sam1_frozen/navtrain_patch_teacher_sam1_frozen_seed2_20261101_204422/seed_protocol.json
[k-PT-sam1_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/training_drivoR_navtrain_patch_teacher_sam1_frozen/navtrain_patch_teacher_sam1_frozen_seed2_20261101_204422/lightning_logs/version_0/checkpoints/last.ckpt
[r-PT-sam3_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/eval_navtest_drivoR_navtrain_patch_teacher_sam3_frozen/navtrain_patch_teacher_sam3_frozen_seed2_20261101_204422/2026.11.03.05.59.49.csv
[c-PT-sam3_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/training_drivoR_navtrain_patch_teacher_sam3_frozen/navtrain_patch_teacher_sam3_frozen_seed2_20261101_204422/code/hydra/config.yaml
[s-PT-sam3_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/eval_navtest_drivoR_navtrain_patch_teacher_sam3_frozen/navtrain_patch_teacher_sam3_frozen_seed2_20261101_204422/seed_protocol.json
[k-PT-sam3_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/training_drivoR_navtrain_patch_teacher_sam3_frozen/navtrain_patch_teacher_sam3_frozen_seed2_20261101_204422/lightning_logs/version_0/checkpoints/last.ckpt
[r-PT-vjepa2_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/eval_navtest_drivoR_navtrain_patch_teacher_vjepa2_frozen/navtrain_patch_teacher_vjepa2_frozen_seed2_20261101_204422/2026.11.02.20.28.08.csv
[c-PT-vjepa2_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/training_drivoR_navtrain_patch_teacher_vjepa2_frozen/navtrain_patch_teacher_vjepa2_frozen_seed2_20261101_204422/code/hydra/config.yaml
[s-PT-vjepa2_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/eval_navtest_drivoR_navtrain_patch_teacher_vjepa2_frozen/navtrain_patch_teacher_vjepa2_frozen_seed2_20261101_204422/seed_protocol.json
[k-PT-vjepa2_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/training_drivoR_navtrain_patch_teacher_vjepa2_frozen/navtrain_patch_teacher_vjepa2_frozen_seed2_20261101_204422/lightning_logs/version_0/checkpoints/last.ckpt
[r-PT-vjepa21_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/eval_navtest_drivoR_navtrain_patch_teacher_vjepa21_frozen/navtrain_patch_teacher_vjepa21_frozen_seed2_20261101_204422/2026.11.02.20.43.46.csv
[c-PT-vjepa21_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/training_drivoR_navtrain_patch_teacher_vjepa21_frozen/navtrain_patch_teacher_vjepa21_frozen_seed2_20261101_204422/code/hydra/config.yaml
[s-PT-vjepa21_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/eval_navtest_drivoR_navtrain_patch_teacher_vjepa21_frozen/navtrain_patch_teacher_vjepa21_frozen_seed2_20261101_204422/seed_protocol.json
[k-PT-vjepa21_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/training_drivoR_navtrain_patch_teacher_vjepa21_frozen/navtrain_patch_teacher_vjepa21_frozen_seed2_20261101_204422/lightning_logs/version_0/checkpoints/last.ckpt
[r-PT-dinov2_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/eval_navtest_drivoR_navtrain_patch_teacher_dinov2_ema/navtrain_patch_teacher_dinov2_ema_seed2_20261101_204422/2026.11.03.01.07.45.csv
[c-PT-dinov2_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/training_drivoR_navtrain_patch_teacher_dinov2_ema/navtrain_patch_teacher_dinov2_ema_seed2_20261101_204422/code/hydra/config.yaml
[s-PT-dinov2_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/eval_navtest_drivoR_navtrain_patch_teacher_dinov2_ema/navtrain_patch_teacher_dinov2_ema_seed2_20261101_204422/seed_protocol.json
[k-PT-dinov2_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/training_drivoR_navtrain_patch_teacher_dinov2_ema/navtrain_patch_teacher_dinov2_ema_seed2_20261101_204422/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-original_random_no_register]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_original_random_no_register/gapfill_original_random_no_register_seed2_20261104_013857/2026.11.04.18.34.04.csv
[c-GF-original_random_no_register]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_original_random_no_register/gapfill_original_random_no_register_seed2_20261104_013857/code/hydra/config.yaml
[s-GF-original_random_no_register]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_original_random_no_register/gapfill_original_random_no_register_seed2_20261104_013857/seed_protocol.json
[k-GF-original_random_no_register]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_original_random_no_register/gapfill_original_random_no_register_seed2_20261104_013857/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-original_random_register_aux]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_original_random_register_aux/gapfill_original_random_register_aux_seed2_20261104_013857/2026.11.05.01.57.56.csv
[c-GF-original_random_register_aux]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_original_random_register_aux/gapfill_original_random_register_aux_seed2_20261104_013857/code/hydra/config.yaml
[s-GF-original_random_register_aux]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_original_random_register_aux/gapfill_original_random_register_aux_seed2_20261104_013857/seed_protocol.json
[k-GF-original_random_register_aux]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_original_random_register_aux/gapfill_original_random_register_aux_seed2_20261104_013857/lightning_logs/version_0/checkpoints/last.ckpt

### 10.4 V-JEPA2.1独立冻结patch4正式结果（2026-11-08 16:08）

| 新完成实验 | 固定seed2/FP32 navtest | Δ对A28 94.0420 | 136个log配对95%区间 |
| --- | ---: | ---: | --- |
| 当前DINOv3 LoRA＋未来独立冻结V-JEPA2.1，patch4 | [**94.0265**][r-GF-a28_vjepa21_patch4] | -0.0155 | [-0.3195,+0.2768] |

**V-JEPA2.1独立冻结未来patch4已完成，PDMS为[94.0265][r-GF-a28_vjepa21_patch4]。** 这组保持当前DINOv3 LoRA、预训练原Action-DiT与原RoPE；未来使用官方V-JEPA2.1 ViT-L图像编码器，永久冻结，384×384原生patch按2×2空间池化为每帧4个1024维token，8帧共32个。同一池化表示用于加噪和未来监督，预测未来token继续进入Scorer。已核对25轮、33,250次更新、8节点成功退出，以及12,146个有效、唯一场景的逐场景seed2/FP32最终测试。

相对A28为-0.0155，95%区间[-0.3195,+0.2768]，相对冻结DINOv3原生Register为-0.1102，95%区间[-0.3899,+0.1886]，两项区间均跨0。相对DINOv3 EMA patch4为+0.0852，95%区间[-0.2476,+0.4282]；这项也改变教师更新方式。相对同为独立冻结patch4的SAM1/SAM3/V-JEPA2分别为+0.2750／+0.1347／+0.3005，三项区间均跨0。**V-JEPA2.1是当前四种外部冻结patch教师的最高点估计，性能接近A28；尚不能建立稳定排名。**

相对冻结DINOv2原生Register为+0.3494，95%区间[+0.0281,+0.6929]，但同时更换了编码器和读出方式，不能当成纯编码器效应。旧随机DiT＋学习PE的V-JEPA2.1冻结patch为93.5363，本次提高0.4902；初始化和位置配方同时不同。所有区间均为固定训练权重上的136个navtest log配对bootstrap，不包含独立训练seed方差。此结果属于未来独立冻结组，双端V-JEPA2.1＋EMA仍是另一个实验。

[本次129份CSV、配置与配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a27_repeat_audit_20261108/evidence.json)。

[r-GF-a28_vjepa21_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa21_patch4/gapfill_a28_vjepa21_patch4_seed2_20261106_123415/2026.11.08.15.31.55.csv
[c-GF-a28_vjepa21_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vjepa21_patch4/gapfill_a28_vjepa21_patch4_seed2_20261106_123415/code/hydra/config.yaml
[s-GF-a28_vjepa21_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa21_patch4/gapfill_a28_vjepa21_patch4_seed2_20261106_123415/seed_protocol.json
[k-GF-a28_vjepa21_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vjepa21_patch4/gapfill_a28_vjepa21_patch4_seed2_20261106_123415/lightning_logs/version_0/checkpoints/last.ckpt

## 11. 预训练A28：冻结DINOv2未来patch4补充实验

配置及启动命令已准备，并已续接到`dlcslntvvurid4mv`的A27独立重跑训练、完整navtest之后。仅将未来DINOv2读出由原生4个Register改为原生patch空间2×2池化；保持官方reg4编码器、永久冻结、当前DINOv3 LoRA及预训练DiT原RoPE。详见[批次文档补充实验](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/A28_DUAL_BACKBONE_EMA_EXPERIMENTS_20261107.md)。

本组正式结果已完成（2026-11-10 02:26）：[**94.0556**][r-GF-a28_dinov2_frozen_patch4]，相对冻结DINOv2原生Register为+0.3785，相对A28为+0.0136。两份实际读出对照配置仅改target_kind及pooling_grid；完整同类比较见第18节。

## 12. A27独立重跑、D8权重与双端DINOv2 patch4正式结果（2026-11-08 19:48）

| 新完成实验 | 固定seed2/FP32 navtest | 对照 | 差值 | 136-log配对95%区间 |
| --- | ---: | --- | ---: | --- |
| A27第二次重跑：未来仅辅助，Scorer不读R | [**93.6870**][r-GF-a27_repeat] | 上次A27 94.1242 | -0.4372 | [-0.7777,-0.1170] |
| A28：D8轨迹loss权重0.5→1.0 | [**93.9214**][r-GF-a28_d8_weight1] | A28 94.0420 | -0.1206 | [-0.4651,+0.2138] |
| 双端DINOv2 EMA：未来原生patch池化4个 | [**93.6368**][r-GF-a28_dinov2_ema_patch4] | 双端DINOv2 EMA原生R 94.0391 | -0.4023 | [-0.7494,-0.0725] |

三组均已核对25轮、33,250次optimizer与EMA更新（各组实际教师模式适用）、8节点成功退出及12,146个有效、唯一navtest场景；最终权重、逐场景seed2、FP32协议一致。新结果并列保留，未覆盖上一轮A27。

**A27不能再被单次94.1242概括为“不读Register更好”。** 同配方第二次93.6870，比最新A28低0.3550；第一次则高0.0822。两次A27相差0.4372，固定权重测试log配对区间不跨0，但区间不包含训练重复的方差。两次同seed的A28只差0.0111，不能据此假定A27也有同等稳定性。

**D8轨迹权重1.0没有显示收益。** 93.9214相对A28为−0.1206，区间跨0；仅将轨迹项从H＋0.5D8改为H＋1.0D8，未来H/D8监督及Scorer输入保持。不能从单次结果宣布1.0必然更差。

**双端DINOv2 EMA由原生Register改为patch4，本次下降0.4023。** 两组同为当前DINOv2 LoRA、未来DINOv2有效权重EMA、预训练原DiT与原RoPE、384×384，每帧4个1024维目标；只改未来读出。该差值的固定权重测试log区间不跨0，是比混合“当前DINOv3＋冻结未来DINOv2”的比较更直接的读出消融。DINOv3 EMA原生R→patch4为−0.1007，旧随机／学习PE配方DINOv3为+0.0249，因此pooling效果依赖编码器与配方，不能概括为patch普遍更好或更差；训练重复仍未覆盖。

完整A27原因检查、loss／LR／val曲线已加入[A28主表](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/A28_FAMILY_HISTORY_AND_CURRENT_20261106.md)和[按数据量综述6.11](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/EXPERIMENT_REVIEW_BY_DATA_SCALE_20261102.md)。实配相同且更新完整，早期训练分叉与已有Flash反向非确定性探针一致；尚无确定性重训，不能将全部0.4372直接定性为单一kernel缺陷。

[r-GF-a28_d8_weight1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_d8_weight1/gapfill_a28_d8_weight1_seed2_20261107_162126/2026.11.08.16.44.59.csv
[c-GF-a28_d8_weight1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_d8_weight1/gapfill_a28_d8_weight1_seed2_20261107_162126/code/hydra/config.yaml
[k-GF-a28_d8_weight1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_d8_weight1/gapfill_a28_d8_weight1_seed2_20261107_162126/lightning_logs/version_0/checkpoints/last.ckpt
[s-GF-a28_d8_weight1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_d8_weight1/gapfill_a28_d8_weight1_seed2_20261107_162126/seed_protocol.json
[r-GF-a28_dinov2_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov2_ema_patch4/gapfill_a28_dinov2_ema_patch4_seed2_20261107_162126/2026.11.08.17.53.42.csv
[c-GF-a28_dinov2_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov2_ema_patch4/gapfill_a28_dinov2_ema_patch4_seed2_20261107_162126/code/hydra/config.yaml
[k-GF-a28_dinov2_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov2_ema_patch4/gapfill_a28_dinov2_ema_patch4_seed2_20261107_162126/lightning_logs/version_0/checkpoints/last.ckpt
[s-GF-a28_dinov2_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov2_ema_patch4/gapfill_a28_dinov2_ema_patch4_seed2_20261107_162126/seed_protocol.json
[r-GF-a27_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a27_repeat/gapfill_a27_repeat_seed2_20261107_162126/2026.11.08.16.30.41.csv
[c-GF-a27_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a27_repeat/gapfill_a27_repeat_seed2_20261107_162126/code/hydra/config.yaml
[k-GF-a27_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a27_repeat/gapfill_a27_repeat_seed2_20261107_162126/lightning_logs/version_0/checkpoints/last.ckpt
[s-GF-a27_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a27_repeat/gapfill_a27_repeat_seed2_20261107_162126/seed_protocol.json


## 13. 仅human、无未来baseline（2026-11-08）

这组补齐同配方的单human轨迹baseline：**全量navtrain、预训练原Action-DiT＋原连续RoPE、当前DINOv3 ViT-L Q/V LoRA、仅human物理X-L1、无整个未来分支**。每场景仍生成64条候选，human在候选中选最近的一条回归；仅1条GT监督不意味着只生成1条候选。总loss为`L1(H) + Lscore`，不读D8轨迹、未来RGB、Register目标或EMA教师。Scorer保持当前Scene＋detach轨迹输入。

保持当前A23的85109 train／18179独立val、25轮33250步、global batch64、2e-4及相同warmup/cosine、BF16训练、FP32验证、DiT不重算、推理K/V缓存、10步Euler和现有数值后端。训练在模型创建前seed2，首步前按2＋rank抽样；正式navtest逐场景seed2／FP32。未改为严格确定性训练，以保持当前A23的执行设置。

[训练配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_human_only_no_future.yaml)继承当前A23；[Agent配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_a28_human_only_no_future.yaml)只关闭D8，并改用`DrivoRActionDiTXL1Agent`，避开DiverseGT入口无条件添加的D8读取器及其loss诊断。3次实际启动器配置解析、2项小模型行为／梯度检查通过；验证不产生NAVSIM成绩。检查确认不提供任何D8／未来字段仍可训练，总loss确为human L1＋评分loss，模型初始state_dict与同seed A23逐位相同。

已续接到 **`dlcqj93bfsea2kzc`**，8个节点均已激活。前序D8权重1.0训练、seed2 navtest已完成，已在8个节点启动；实际[命令文件](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_human_only_no_future_20261108_205240/a28_human_only_no_future.command.sh)、[续接计划](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_human_only_no_future_20261108_205240/plan.json)与[8节点回执](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_human_only_no_future_20261108/activation_receipts.json)已落盘，代码使用固定源码快照。本组已完成25轮及八节点完整navtest，正式成绩为[**92.7323**][r-GF-a28_human_only_no_future]；A28主表及未来监督子表已同步更新。

同配方训练后自动测试命令（8节点×8卡DLC）：

```bash
DRIVOR_RUN_ID=gapfill_a28_human_only_no_future_seed2_run1 \
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh a28_human_only_no_future
```

直接比较本组→A23得到D8轨迹监督的贡献；A23→A29／A30比较仅human未来分支，A23→A27／A28比较H＋D8未来分支。现有随机DiT＋无RoPE／学习PE的仅H、无未来92.9005保持独立，不能替代本组的预训练原RoPEbaseline。


正式结果更新（2026-11-09 15:02）：**单human、无未来baseline已补齐，不能再拿随机DiT／学习PE的92.9005代替它。** 本组当前DINOv3 Q/V LoRA、预训练原DiT和原RoPE，64候选、8个动作pose；只关闭D8及整个未来分支，总loss为human L1＋评分loss。本组→A23的D8轨迹监督增量为+1.1016，配对95%区间[+0.6680,+1.5592]；A23→A28的未来预测及Scorer输入总增量为+0.2081，区间[-0.1113,+0.5252]跨0。这把当前链条的主要提升定位到加入D8轨迹监督；不能把A28相对单human的全部提升归给未来分支，也不能据此证明未来无效。A27两次94.1242／93.6870继续并列，未来仅辅助和评分输入的稳定效应仍待独立训练重复。

[最新133份正式CSV、配置与配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261109_afternoon/evidence.json)。

## 14. 冻结未来DINOv3同配方重跑（2026-11-09）

**2026-11-10 10:00更新：冻结未来DINOv3同配方重跑已完成25轮及完整正式navtest，PDMS为[**93.9632**][r-GF-a28_frozen_future_repeat]，相对第一次94.1366下降0.1734，相对EMA A28为−0.0788。** 完整比较见第19节；下文等待条件与11月12日期限是部署时记录，追加D4后的原入口期限见第15节。


前次正式navtest为 **94.1366**，当前A28 EMA主实验为 **94.0420**，差 **+0.0946**；不是90.14。两份结果均核对12,146个有效、唯一场景。已有配对95%区间跨0，仍需重复训练检查稳定性，不能把单次较高分数认定为冻结必然更好。

本次继续使用全量navtrain 85,109场景、独立val 18,179场景、预训练原Action-DiT＋原continuous RoPE、H＋0.5D8、25轮及64卡全局batch=64。当前DINOv3 ViT-L的Q/V LoRA继续训练；未来ViT是初始化时复制并合并LoRA的独立固定副本，`teacher_mode=frozen`，取原生4个Register/帧，预测Register继续送进Scorer。这不是实时共享当前ViT或patch pooling。已将实际训练/测试启动配置与前次保存配置逐项核对，Agent、Trainer和DataLoader一致；保留关闭DiT梯度检查点、教师batch=32及推理K/V缓存的加速设置。

新run为 `gapfill_a28_frozen_future_repeat_seed2_20261109_002556`，使用独立目录，从头训练、不恢复前次checkpoint。训练seed=2，模型采样按2＋global rank；最终测试仍为逐场景seed=2／FP32。相同训练seed的重复不等于新增独立训练seed，当前CUDA数值执行设置保持原配方。

已在 `dlc18onp57b25zc1` 的8个节点安装并核对续接程序，等待 `gapfill_a28_vjepa21_both_ema_patch4_seed2_20261107_222940` 全部8节点成功退出且最终navtest完整，再共同启动；当前任务继续运行。独立DLC原入口的保留截止延长到 **2026-11-12 00:31（北京时间）**，覆盖后续训练及测试；续接自身完成后保留24小时。

实际续接启动命令（每节点执行一次，节点编号由DLC提供）：

```bash
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_frozen_future_repeat_20261109_002556/a28_frozen_future.command.sh
```

[训练配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_frozen_future.yaml) · [冻结教师配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_a28_frozen_future.yaml) · [启动配置核对](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_frozen_future_repeat_20261109/launcher_validation.json) · [8节点续接核对](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_frozen_future_repeat_20261109/queue_verification.json)。尚无本次正式测试分数；前次94.1366继续保留。

## 15. A28 Proposal数、未来时间网格与Diverse轨迹数消融（2026-11-09）

最新最终权重结果：三组Query对齐93.8044／93.8881／93.8164；双端VAE均冻结81.4411；Register=1重跑93.9654；双端V-JEPA2.1第三次93.9822。均已完成25轮及正式测试，完整比较见本文最后新增结果节。

本批7组均以**当前复现A28：全量navtrain、预训练原Action-DiT、原连续RoPE、当前DINOv3 ViT-L Q/V LoRA、未来DINOv3 EMA原生Register、预测Register进入Scorer**为基准。每组只改变表中一项，不从历史已训练A28 checkpoint继续训练。七组已按用户指定顺序续接到4个DLC，**部署时全部32个节点核对通过**；截至2026-11-09 10:36，Proposal16和Proposal128已接棒训练，其余按原队列等待。排队顺序只控制先后执行，各组均从A28初始化独立训练；第4～7组的Proposal数恢复A28默认64，并不继承前一组16/32/128的改动。

**动作轨迹始终是4秒、2Hz、8个pose。** 第4、5组仅缩短/稀疏未来视觉预测分支：每帧仍4个原生Register，由8帧32个改为4帧16个；教师目标、加噪输入、预测输出、未来loss和Scorer读取的Register同步变为16个。它们不是将动作轨迹改为4个pose，也不是继续预测8帧、只对其中4帧计算loss。

| 本批编号 | 变量 | Proposal数 | 未来监督时间（秒） | 每候选未来Register数 | 轨迹监督 | Agent配置 | 训练配置 |
| --- | --- | ---: | --- | ---: | --- | --- | --- |
| 1 | 初始化Proposal 16 | 16 | 0.5、1、1.5、2、2.5、3、3.5、4 | 32 | H＋0.5D8 | [配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_a28_proposals16.yaml) | [配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_proposals16.yaml) |
| 2 | 初始化Proposal 32 | 32 | 同A28：0.5…4，间隔0.5 | 32 | H＋0.5D8 | [配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_a28_proposals32.yaml) | [配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_proposals32.yaml) |
| 3 | 初始化Proposal 128 | 128 | 同A28：0.5…4，间隔0.5 | 32 | H＋0.5D8 | [配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_a28_proposals128.yaml) | [配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_proposals128.yaml) |
| 4 | 未来4秒、1Hz | 64 | 1、2、3、4 | 16 | H＋0.5D8 | [配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_a28_future_4s1hz.yaml) | [配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_future_4s1hz.yaml) |
| 5 | 未来2秒、2Hz | 64 | 0.5、1、1.5、2 | 16 | H＋0.5D8 | [配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_a28_future_2s2hz.yaml) | [配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_future_2s2hz.yaml) |
| 6 | Diverse监督2条 | 64 | 同A28：0.5…4，间隔0.5 | 32 | H＋0.5D2 | [配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_a28_diverse2.yaml) | [配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_diverse2.yaml) |
| 7 | Diverse监督4条 | 64 | 同A28：0.5…4，间隔0.5 | 32 | H＋0.5D4 | [配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_a28_diverse4.yaml) | [配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_diverse4.yaml) |

截至2026-11-11 10:33的本批正式成绩如下，配置编号沿用原入口：

| 本批编号 | 实验 | 正式navtest PDMS | Δ对A28 94.0420 | 状态 |
| ---: | --- | ---: | ---: | --- |
| 1 | Proposal 16 | [**92.7522**][r-GF-a28_proposals16] | -1.2898 | 完整正式测试已核验 |
| 2 | Proposal 32 | [**93.5364**][r-GF-a28_proposals32] | -0.5056 | 完整正式测试已核验 |
| 3 | Proposal 128 | [**94.4177**][r-GF-a28_proposals128] | +0.3757 | 完整正式测试已核验 |
| 4 | 未来4秒1Hz：4帧、16R | [**93.9100**][r-GF-a28_future_4s1hz] | -0.1320 | 完整正式测试已核验 |
| 5 | 未来2秒2Hz：4帧、16R | [**93.7108**][r-GF-a28_future_2s2hz] | -0.3312 | 完整正式测试已核验 |
| 7 | H＋0.5D4：各轨迹配自身未来 | [**93.8798**][r-GF-a28_diverse4] | -0.1622 | 完整正式测试已核验 |
| 6 | H＋0.5D2 | [**93.1503**][r-GF-a28_diverse2] | -0.8917 | 完整正式测试已核验 |

D2/D4保留独立human GT；在原D8中按原槽位顺序取前2/4条有效、非padding轨迹，D2包含于D4。每条被选轨迹仍使用自身生成的未来视频，human仍用human未来；不将所有未来目标替换为human，也不重新生成轨迹集。若场景不足2/4条有效Diverse轨迹，只监督已有有效条数，不用padding凑数。Diverse loss仍按实际有效轨迹平均后乘0.5，沿用A28的human最近候选与各Diverse最近候选匹配及相应未来监督。

原轨迹源仍为`top_k=8`，用新增`pseudo_expert.supervision_top_k=2/4`控制监督子集。保留原始slot ID，并给D2/D4目标缓存使用独立名称，避免复用旧D8监督mask。第4、5组仍复用完整8帧RGB源缓存，在进入教师之前分别选择零基索引`[1,3,5,7]`和`[0,1,2,3]`，轨迹张量不切片。未来学习时间embedding与RoPE选取原A28对应物理时间的位置；例如+1秒使用原第2帧的位置，避免被重新编号为+0.5秒。默认8帧路径不增加checkpoint参数键、不改变初始化随机流。

训练仍为85,109 navtrain、18,179独立val、25轮33,250步、8节点×8卡、global batch64、峰值LR 2e-4和原warmup/cosine。保留BF16训练、FP32验证、关闭DiT梯度检查点、教师batch32、推理K/V缓存与10步Euler。**训练seed=2（模型创建之前），最终navtest逐场景seed=2／FP32。** Proposal数在训练、val和最终测试三处一致，不只是改变评分后的保留数。Scorer输入的预测轨迹及预测Register继续detach。

七条训练后自动测试命令如下。每个实验单独选择一条，在相应64卡DLC的八个节点各执行一次同一命令；入口内部接入平台rank/master地址并调用torchrun。本批编号1～7只用于这个新入口，与旧`run_drivor_gapfill_train_eval.sh`的编号含义不同。

```bash
# 1：初始化Proposal 16
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_count_time_train_eval.sh 1

# 2：初始化Proposal 32
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_count_time_train_eval.sh 2

# 3：初始化Proposal 128
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_count_time_train_eval.sh 3

# 4：未来4秒、1Hz
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_count_time_train_eval.sh 4

# 5：未来2秒、2Hz
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_count_time_train_eval.sh 5

# 6：Diverse监督2条
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_count_time_train_eval.sh 6

# 7：Diverse监督4条
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_count_time_train_eval.sh 7

```

RunID默认包含variant及DLC任务ID，所有节点使用同一个值；同一DLC再次重跑同组时，请给所有节点设置相同的新`DRIVOR_RUN_ID`。脚本从预训练文件初始化，从头训练，训练完成后master自动测试该组最终`last.ckpt`，测试按组名选择同结构Agent，不重新加载初始化权重。

只查看启动配置、不开训练（下列第4组可替换为1～7）：

```bash
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_count_time_train_eval.sh 4 --cfg job --package agent --resolve
```

实现入口：[未来时间选择](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit_register/future_time_grid.py)、[联合DiT时间位置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit_register/dit.py)、[Diverse轨迹子集](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit/diverse_gt.py)、[轨迹/视频槽位配对](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit_register/diverse_targets.py)。

针对本批及位置/轨迹读取相关路径的69项检查已通过：7组Hydra配置逐项对照A28、小模型真实训练与推理的Proposal/未来形状、human与Diverse未来时间选择、D2/D4稀疏槽位与视频配对、梯度与注意力方向、原8帧初始化/前向回归以及7组实际启动器的训练/测试参数。检查未运行正式训练或计算NAVSIM成绩。

默认A28、完整D8及human-only未来分支的37项回归检查也通过，合计**106项通过**；Bash语法和Python编译检查通过。[本批配置与验证记录](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_count_time_ablations_20261109/validation.json)。


### 已部署的续接顺序（2026-11-09）

| DLC | 现有前序 | 第一组续接 | 后一组续接 |
| --- | --- | --- | --- |
| `dlc1aktix72nfi39` | 双端SAM1＋EMA，完成训练与正式navtest | 1：Proposal16 | 4：未来4秒1Hz，Proposal64 |
| `dlc16mhamjyg8qtw` | 双端V-JEPA2＋EMA，完成训练与正式navtest | 2：Proposal32 | 5：未来2秒2Hz，Proposal64 |
| `dlcsbo8i3ld3ajoc` | FastWAM两阶段训练，等待Stage2全部8节点成功退出 | 3：Proposal128 | 6：H＋0.5D2，Proposal64 |
| `dlc18onp57b25zc1` | 双端V-JEPA2.1＋EMA → 已排好的冻结未来DINOv3复跑，两组分别完成训练与正式navtest | 7：H＋0.5D4，Proposal64 | — |

每个新实验使用独立run与输出目录、预训练原Action-DiT＋原RoPE，从头训练；训练完成后master自动评测自己的最终checkpoint。七组的训练和测试实际Agent配置已逐项核对；测试仅从本组checkpoint恢复，不再加载初始化权重。已修正通用测试入口强制Proposal64的覆盖：前三组在训练、val、正式navtest分别保持16/32/128；第4～7组保持64。两组未来4帧预测在训测均使用对应时间位置及16个Register，Scorer读入维度相同。D2/D4保持各条轨迹与各自未来视频的对应。

续接使用冻结源码快照 `/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_count_time_20261109_011831/source_snapshot`。第1/2/3组只有在各自现有前序成功完成、全部8节点退出且GPU空闲后共同启动；第4/5/6组分别等待第1/2/3组训练及完整navtest成功后启动。第7组等待之前已排好的冻结未来ViT复跑，不跳过该组。NAVSIM完成条件包含12,146个有效、唯一场景；FastWAM按真实两阶段命令的全节点完成记录判定，不伪造NAVSIM测试证据。前序或新实验报错时暂停后续启动，保留日志供检查。

保留了前三个DLC既有的原入口保留进程。`dlc18onp57b25zc1` 原入口截止进一步延长到 **2026-11-13 01:30（北京时间）**，覆盖冻结复跑和D4；本批续接自身在最后一组训练、测试完成后保留24小时，实际DLC保留还受原入口期限控制。

| 本批编号 | Run ID | 实际排队命令 |
| --- | --- | --- |
| 1 | `gapfill_a28_proposals16_seed2_20261109_011831` | [启动文件](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_count_time_20261109_011831/a28_proposals16.command.sh) |
| 2 | `gapfill_a28_proposals32_seed2_20261109_011831` | [启动文件](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_count_time_20261109_011831/a28_proposals32.command.sh) |
| 3 | `gapfill_a28_proposals128_seed2_20261109_011831` | [启动文件](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_count_time_20261109_011831/a28_proposals128.command.sh) |
| 4 | `gapfill_a28_future_4s1hz_seed2_20261109_011831` | [启动文件](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_count_time_20261109_011831/a28_future_4s1hz.command.sh) |
| 5 | `gapfill_a28_future_2s2hz_seed2_20261109_011831` | [启动文件](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_count_time_20261109_011831/a28_future_2s2hz.command.sh) |
| 6 | `gapfill_a28_diverse2_seed2_20261109_011831` | [启动文件](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_count_time_20261109_011831/a28_diverse2.command.sh) |
| 7 | `gapfill_a28_diverse4_seed2_20261109_011831` | [启动文件](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_count_time_20261109_011831/a28_diverse4.command.sh) |

[七组训测配置核对：14次实际配置展开](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_count_time_queue_20261109/launcher_validation.json) · [32节点续接核对](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_count_time_queue_20261109/queue_verification.json) · [保留时间核对](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_count_time_queue_20261109/retention_validation.json)。截至2026-11-09 10:36，Proposal16和Proposal128在训练，其他组等待前序；七组均尚无正式测试成绩。

## 16. 双端SAM1与V-JEPA2.1＋EMA正式结果（2026-11-09 10:36）

**两组均已核对全量navtrain 85,109场景、18,179独立val、25轮／33,250次更新、八节点成功退出及12,146个有效、唯一navtest场景。** 原Action-DiT仍加载A28预训练并保留原RoPE；H＋0.5D8轨迹和H＋D8未来监督不变，未来384×384原生patch逐帧空间2×2池化为4×1024，8帧共32个token。当前端Q/V LoRA训练，未来端EMA更新，预测未来token继续进入Scorer。实际训练与测试Agent配置逐项一致，最终测试只恢复本组last.ckpt，逐场景seed2／FP32；不使用中间val作主成绩。

| 新完成实验：当前LoRA＋未来EMA，patch池化4个/帧 | 正式navtest PDMS | Δ对A28 94.0420 | 136-log配对95%区间 |
| --- | ---: | ---: | --- |
| 双端SAM1 ViT-L | [**92.5093**][r-GF-a28_sam1_both_ema_patch4] | -1.5327 | [-2.0430,-1.0577] |
| 双端V-JEPA2.1 ViT-L | [**94.0718**][r-GF-a28_vjepa21_both_ema_patch4] | +0.0298 | [-0.3586,+0.4000] |

| 未来编码器／相同patch4读出 | 当前DINOv3 LoRA＋未来独立冻结 | 双端同编码器LoRA＋未来EMA | 后者减前者 | 136-log配对95%区间 |
| --- | ---: | ---: | ---: | --- |
| SAM1 ViT-L | [93.7514][r-GF-a28_sam1_patch4] | [**92.5093**][r-GF-a28_sam1_both_ema_patch4] | -1.2422 | [-1.7313,-0.7877] |
| V-JEPA2.1 ViT-L | [94.0265][r-GF-a28_vjepa21_patch4] | [**94.0718**][r-GF-a28_vjepa21_both_ema_patch4] | +0.0453 | [-0.3188,+0.3880] |

**双端SAM1这份训练结果明显低于A28，也低于保留当前DINOv3、只换冻结SAM1未来教师的版本。** 相对A28为-1.5327，相对冻结SAM1为-1.2422，上述固定权重测试log区间均不跨0。同为双端LoRA／EMA＋patch4时，DINOv3为93.9413、DINOv2为93.6368；双端SAM1的差值分别为-1.4320／-1.1276。EP相对A28为-3.6672，NC和TTC分别变化+0.0494／+0.0659；总分下降伴随进度项明显降低，现有分项尚不能区分候选覆盖与Scorer排序的贡献。

**双端V-JEPA2.1接近A28，尚未证明稳定提分。** 相对A28为+0.0298，相对冻结V-JEPA2.1为+0.0453，区间均跨0；相对DINOv3 EMA patch4为+0.1305，区间也跨0。它的EP相对A28为-0.6038，TTC为+0.5516，近似总分下存在分项取舍。

**“仅换冻结未来教师”与“双端更换＋EMA”的对比同时改变当前视觉和未来权重更新方式，不能把差值单独归因于EMA。** 两组新实验也不是随机DiT／学习PE配方。当前证据支持保留SAM1下降和V-JEPA2.1接近A28的观测；不能概括为所有双端编码器或所有patch目标都有相同效果。区间只覆盖指定训练checkpoint、固定推理seed和136个navtest log的配对bootstrap，不包含独立训练seed方差。

最后一轮val：SAM1 91.9331、V-JEPA2.1 92.9692；与正式navtest分开列示。双端V-JEPA2后续已完成91.3867，最新比较见本页新增结果；双端SAM3与冻结DINOv2 patch4现已完成93.1880／94.0556，最新同类比较见本页11月10日更新。

[最新131份正式CSV、配置与配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261109/evidence.json)。

[r-GF-a28_sam1_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_sam1_both_ema_patch4/gapfill_a28_sam1_both_ema_patch4_seed2_20261107_203537/2026.11.09.09.16.19.csv
[c-GF-a28_sam1_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_sam1_both_ema_patch4/gapfill_a28_sam1_both_ema_patch4_seed2_20261107_203537/code/hydra/config.yaml
[s-GF-a28_sam1_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_sam1_both_ema_patch4/gapfill_a28_sam1_both_ema_patch4_seed2_20261107_203537/seed_protocol.json
[k-GF-a28_sam1_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_sam1_both_ema_patch4/gapfill_a28_sam1_both_ema_patch4_seed2_20261107_203537/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_vjepa21_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa21_both_ema_patch4/gapfill_a28_vjepa21_both_ema_patch4_seed2_20261107_222940/2026.11.09.03.37.00.csv
[c-GF-a28_vjepa21_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vjepa21_both_ema_patch4/gapfill_a28_vjepa21_both_ema_patch4_seed2_20261107_222940/code/hydra/config.yaml
[s-GF-a28_vjepa21_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa21_both_ema_patch4/gapfill_a28_vjepa21_both_ema_patch4_seed2_20261107_222940/seed_protocol.json
[k-GF-a28_vjepa21_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vjepa21_both_ema_patch4/gapfill_a28_vjepa21_both_ema_patch4_seed2_20261107_222940/lightning_logs/version_0/checkpoints/last.ckpt

## 17. 单human基线与双端V-JEPA2：正式结果（2026-11-09 15:02）

两组均已核对85,109训练场景、18,179独立val、25轮／33,250次更新、八节点成功退出及相同12,146个有效、唯一navtest场景。实际训测Agent类与模型配置一致，测试恢复对应last.ckpt，逐场景seed2／FP32。

| 新完成实验：全量navtrain、预训练原Action-DiT | 正式navtest PDMS | Δ对A28 94.0420 | 136-log配对95%区间 |
| --- | ---: | ---: | --- |
| 仅human L1、无整个未来分支 | [**92.7323**][r-GF-a28_human_only_no_future] | -1.3097 | [-1.7657,-0.8598] |
| 双端V-JEPA2 LoRA＋未来EMA，patch池化4个/帧 | [**91.3867**][r-GF-a28_vjepa2_both_ema_patch4] | -2.6553 | [-3.2154,-2.1091] |

**单human、无未来baseline已补齐，不能再拿随机DiT／学习PE的92.9005代替它。** 本组当前DINOv3 Q/V LoRA、预训练原DiT和原RoPE，64候选、8个动作pose；只关闭D8及整个未来分支，总loss为human L1＋评分loss。本组→A23的D8轨迹监督增量为+1.1016，配对95%区间[+0.6680,+1.5592]；A23→A28的未来预测及Scorer输入总增量为+0.2081，区间[-0.1113,+0.5252]跨0。这把当前链条的主要提升定位到加入D8轨迹监督；不能把A28相对单human的全部提升归给未来分支，也不能据此证明未来无效。A27两次94.1242／93.6870继续并列，未来仅辅助和评分输入的稳定效应仍待独立训练重复。

**双端V-JEPA2这次明显下降，不能与仅替换冻结未来教师混为同一实验。** 相对A28为-2.6553，相对当前DINOv3＋冻结未来V-JEPA2为-2.3393，相对双端V-JEPA2.1为-2.6851；这些固定权重的测试log区间均不跨0。相对A28，EP为-6.4181，NC和TTC分别为+0.1029／+0.0494，总分下降伴随进度项大幅降低。双端DINOv3／DINOv2／SAM1／V-JEPA2／V-JEPA2.1的EMA patch4分数分别为93.9413／93.6368／92.5093／91.3867／94.0718；SAM3后续已完成93.1880，完整同类对照见本页11月10日更新。从“当前DINOv3＋冻结未来V-JEPA2”到“双端V-JEPA2＋EMA”同时更换当前视觉和教师更新方式，不能将下降单独归因于EMA、patch pooling或Scorer；现有指标也不足以分开候选覆盖与排序贡献。

最后一轮val单列：仅human baseline 91.7778，双端V-JEPA2 89.9684；主成绩采用最终navtest。所有配对区间只覆盖指定checkpoint、固定推理种子和136个navtest log，不包含独立训练seed方差。

[最新133份正式CSV、配置与配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261109_afternoon/evidence.json)。

GF-a28_human_only_no_future证据：[CSV][r-GF-a28_human_only_no_future] · [实际训练配置][c-GF-a28_human_only_no_future] · [种子协议][s-GF-a28_human_only_no_future] · [最终权重][k-GF-a28_human_only_no_future]。

GF-a28_vjepa2_both_ema_patch4证据：[CSV][r-GF-a28_vjepa2_both_ema_patch4] · [实际训练配置][c-GF-a28_vjepa2_both_ema_patch4] · [种子协议][s-GF-a28_vjepa2_both_ema_patch4] · [最终权重][k-GF-a28_vjepa2_both_ema_patch4]。

[r-GF-a28_human_only_no_future]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_human_only_no_future/gapfill_a28_human_only_no_future_seed2_20261108_205240/2026.11.09.13.29.07.csv
[c-GF-a28_human_only_no_future]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_human_only_no_future/gapfill_a28_human_only_no_future_seed2_20261108_205240/code/hydra/config.yaml
[s-GF-a28_human_only_no_future]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_human_only_no_future/gapfill_a28_human_only_no_future_seed2_20261108_205240/seed_protocol.json
[k-GF-a28_human_only_no_future]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_human_only_no_future/gapfill_a28_human_only_no_future_seed2_20261108_205240/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_vjepa2_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa2_both_ema_patch4/gapfill_a28_vjepa2_both_ema_patch4_seed2_20261107_203537/2026.11.09.14.58.55.csv
[c-GF-a28_vjepa2_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vjepa2_both_ema_patch4/gapfill_a28_vjepa2_both_ema_patch4_seed2_20261107_203537/code/hydra/config.yaml
[s-GF-a28_vjepa2_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa2_both_ema_patch4/gapfill_a28_vjepa2_both_ema_patch4_seed2_20261107_203537/seed_protocol.json
[k-GF-a28_vjepa2_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vjepa2_both_ema_patch4/gapfill_a28_vjepa2_both_ema_patch4_seed2_20261107_203537/lightning_logs/version_0/checkpoints/last.ckpt

## 18. 冻结DINOv2未来patch4与双端SAM3 EMA：正式结果（2026-11-10 02:26）

两项均完成全量navtrain 85,109场景、25轮／33,250次更新和八节点完整训测；18,179个val独立验证。实际训测Agent及模型配置一致，最终恢复各自last.ckpt，正式navtest为相同12,146个有效、唯一场景、逐场景seed2／FP32。预训练原Action-DiT、原continuous RoPE、H＋0.5D8轨迹、H＋D8未来、64候选及Scorer读取32个预测未来token均保留。

| 新完成A28消融：全量navtrain | 正式navtest PDMS | Δ对A28 94.0420 | 136-log配对95%区间 |
| --- | ---: | ---: | --- |
| 当前DINOv3 LoRA＋未来冻结DINOv2，patch池化4个/帧 | [**94.0556**][r-GF-a28_dinov2_frozen_patch4] | +0.0136 | [-0.2914,+0.3146] |
| 当前SAM3 LoRA＋未来SAM3 EMA，patch池化4个/帧 | [**93.1880**][r-GF-a28_sam3_both_ema_patch4] | -0.8540 | [-1.2665,-0.4400] |

| DINOv2未来读出：各自配方内比较 | 原生4个Register/帧 | 原生patch池化4个/帧 | patch−Register | 136-log配对95%区间 |
| --- | ---: | ---: | ---: | --- |
| 当前DINOv3 LoRA＋未来DINOv2永久冻结 | [93.6771][r-GF-a28_dinov2_frozen] | [**94.0556**][r-GF-a28_dinov2_frozen_patch4] | +0.3785 | [+0.0824,+0.6832] |
| 双端DINOv2：当前LoRA＋未来EMA | [94.0391][r-GF-a28_dinov2_ema] | [**93.6368**][r-GF-a28_dinov2_ema_patch4] | -0.4023 | [-0.7494,-0.0725] |

**冻结DINOv2的patch对照已补齐：93.6771→94.0556，提高+0.3785。** 两份实际配置除未来目标从原生Register改为原生patch的2×2池化外一致，仍使用同一个官方ViT-L/14 reg4骨干、永久冻结、384×384、4×1024目标；这不是换成无Register版本的DINOv2权重。相对A28仅+0.0136，区间[-0.2914,+0.3146]跨0，不能宣布已超过主实验。

**DINOv2的patch效应在两套配方里方向相反，不能抹平。** 冻结未来配方为+0.3785，双端EMA配方为−0.4023，响应差+0.7807、配对区间[+0.3283,+1.2688]。但两套配方同时改变当前视觉编码器（DINOv3/DINOv2）和未来教师更新方式（永久冻结/EMA），因此不能把反差单独归因于EMA，也不能概括为DINOv2 patch必然更好。两条配方内读出对照的配置改变更单一；区间仍不包含重新训练的方差。

| 未来独立冻结、同为patch池化4个/帧；当前保持DINOv3 LoRA | PDMS | Δ对冻结DINOv2 patch4 | 136-log配对95%区间 |
| --- | ---: | ---: | --- |
| DINOv2 ViT-L/14 | [**94.0556**][r-GF-a28_dinov2_frozen_patch4] | +0.0000 | 本组参照 |
| SAM1 | [93.7514][r-GF-a28_sam1_patch4] | -0.3041 | [-0.6554,+0.0454] |
| SAM3 | [93.8918][r-GF-a28_sam3_patch4] | -0.1638 | [-0.4205,+0.0918] |
| V-JEPA2 | [93.7260][r-GF-a28_vjepa2_patch4] | -0.3296 | [-0.7612,+0.0872] |
| V-JEPA2.1 | [94.0265][r-GF-a28_vjepa21_patch4] | -0.0291 | [-0.3072,+0.2538] |

这里已将SAM/V-JEPA与相同冻结、相同patch4读出的DINOv2直接比较：DINOv2目前点估计最高，V-JEPA2.1相近；这些教师间差值的配对区间均跨0，不能建立稳定排名。冻结DINOv3现有94.1366是原生Register，DINOv3 patch4现有93.9413是EMA，预训练A28＋冻结DINOv3 patch4仍缺，不能把它们当成完全同条件的冻结patch编码器对照。旧随机DiT＋学习PE的冻结DINOv2 patch4 93.6196继续独立保留。

| 当前LoRA＋未来EMA：同编码器、相同patch4读出 | PDMS | Δ对A28 94.0420 |
| --- | ---: | ---: |
| 双端DINOv3 | [**93.9413**][r-GF-a28_dino_patch4] | -0.1007 |
| 双端DINOv2 | [**93.6368**][r-GF-a28_dinov2_ema_patch4] | -0.4052 |
| 双端SAM1 | [**92.5093**][r-GF-a28_sam1_both_ema_patch4] | -1.5327 |
| 双端SAM3 | [**93.1880**][r-GF-a28_sam3_both_ema_patch4] | -0.8540 |
| 双端V-JEPA2 | [**91.3867**][r-GF-a28_vjepa2_both_ema_patch4] | -2.6553 |
| 双端V-JEPA2.1 | [**94.0718**][r-GF-a28_vjepa21_both_ema_patch4] | +0.0298 |

**双端SAM3为93.1880，相对A28为−0.8540，区间[-1.2665,-0.4400]；相对双端DINOv3 EMA patch4为−0.7533，相对双端V-JEPA2.1为−0.8837。** 后两项区间也不跨0。相对A28，NC/TTC分别为+0.1935/+0.2964个百分点，EP为−2.3266，表明总分下降伴随进度降低，不能仅凭指标解释为网络或EMA代码错误。

当前DINOv3＋冻结未来SAM3为93.8918，改为双端SAM3＋EMA后为-0.7038，区间[-1.1228,-0.2740]。此比较同时更换当前视觉与教师更新方式，不能当成SAM3的单独EMA消融。双端SAM3高于双端SAM1/V-JEPA2的点估计，但完整patch4编码器表中V-JEPA2.1最高、DINOv3次之；接近的分数不等于已验证跨训练seed的稳定排名。

最后一轮val单列：冻结DINOv2 patch4 92.9657，双端SAM3 92.5430；主成绩采用最终navtest。以上区间按136个真实navtest log配对重采样10,000次、seed2，只覆盖指定checkpoint的测试集不确定性，不包含独立训练seed或训练数值分叉的方差。

[最新135份正式CSV、配置与配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261110/evidence.json)。

GF-a28_dinov2_frozen_patch4证据：[CSV][r-GF-a28_dinov2_frozen_patch4] · [实际训练配置][c-GF-a28_dinov2_frozen_patch4] · [种子协议][s-GF-a28_dinov2_frozen_patch4] · [最终权重][k-GF-a28_dinov2_frozen_patch4]。

GF-a28_sam3_both_ema_patch4证据：[CSV][r-GF-a28_sam3_both_ema_patch4] · [实际训练配置][c-GF-a28_sam3_both_ema_patch4] · [种子协议][s-GF-a28_sam3_both_ema_patch4] · [最终权重][k-GF-a28_sam3_both_ema_patch4]。

[r-GF-a28_dinov2_frozen_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov2_frozen_patch4/gapfill_a28_dinov2_frozen_patch4_seed2_20261108_160744/2026.11.09.16.01.05.csv
[c-GF-a28_dinov2_frozen_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov2_frozen_patch4/gapfill_a28_dinov2_frozen_patch4_seed2_20261108_160744/code/hydra/config.yaml
[s-GF-a28_dinov2_frozen_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov2_frozen_patch4/gapfill_a28_dinov2_frozen_patch4_seed2_20261108_160744/seed_protocol.json
[k-GF-a28_dinov2_frozen_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov2_frozen_patch4/gapfill_a28_dinov2_frozen_patch4_seed2_20261108_160744/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_sam3_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_sam3_both_ema_patch4/gapfill_a28_sam3_both_ema_patch4_seed2_20261107_203537/2026.11.09.22.07.09.csv
[c-GF-a28_sam3_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_sam3_both_ema_patch4/gapfill_a28_sam3_both_ema_patch4_seed2_20261107_203537/code/hydra/config.yaml
[s-GF-a28_sam3_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_sam3_both_ema_patch4/gapfill_a28_sam3_both_ema_patch4_seed2_20261107_203537/seed_protocol.json
[k-GF-a28_sam3_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_sam3_both_ema_patch4/gapfill_a28_sam3_both_ema_patch4_seed2_20261107_203537/lightning_logs/version_0/checkpoints/last.ckpt

## 19. 冻结未来DINOv3同配方重跑与Proposal16正式结果（2026-11-10 10:00）

两组均完成全量navtrain 85,109场景、25轮／33,250次更新及八节点完整训测；18,179个val独立验证。训测Agent与模型配置一致，各自恢复最终last.ckpt；正式navtest均为相同12,146个有效、唯一场景，逐场景seed2／FP32。预训练原Action-DiT、原continuous RoPE、当前DINOv3 ViT-L Q/V LoRA、H＋0.5D8轨迹、H＋D8未来监督均保留；动作始终4秒2Hz、8个pose，未来仍为8帧×4个原生Register，预测32个未来token仍送入Scorer。

| 新完成A28消融：全量navtrain | 正式navtest PDMS | Δ对A28 94.0420 | 136-log配对95%区间 | 最后一轮独立val |
| --- | ---: | ---: | --- | ---: |
| 独立永久冻结未来DINOv3：同配方重跑 | [**93.9632**][r-GF-a28_frozen_future_repeat] | -0.0788 | [-0.3581,+0.1762] | 92.7287 |
| 初始化Proposal64→16，训练／验证／测试均16 | [**92.7522**][r-GF-a28_proposals16] | -1.2898 | [-1.7323,-0.8697] | 91.3352 |

| 教师模式及训练重复：同为原生Register、Proposal64 | navtest PDMS | Δ对A28 94.0420 |
| --- | ---: | ---: |
| EMA：首轮当前代码复现 | [**94.0309**][r-GF-original_pretrained_rope] | -0.0111 |
| EMA：A28再次复现，主实验 | [**94.0420**][r-GF-a28_repeat] | +0.0000 |
| 独立永久冻结：第一次 | [**94.1366**][r-GF-a28_frozen_future] | +0.0946 |
| 独立永久冻结：第二次 | [**93.9632**][r-GF-a28_frozen_future_repeat] | -0.0788 |

**冻结未来DINOv3的优势没有稳定复现：94.1366→93.9632，下降0.1734分。** 本次保存的模型、Trainer、seed及其余训练配置与第一次冻结组一致，仍为独立预训练未来ViT永久冻结、无EMA，当前LoRA／DiT／Scorer从头训练。第一次相对A28为+0.0946，区间[-0.2014,+0.3730]；第二次为-0.0788，区间[-0.3581,+0.1762]，点估计方向反转且两项区间均跨0。两次冻结的差值区间[-0.4581,+0.1017]也跨0。应保留两份权重，不能只选94.1366断言关闭EMA更好，也不能据第二次小幅下降断言EMA必需。

EMA两次为94.0309／94.0420，冻结两次为94.1366／93.9632；这里都是同训练seed2的重复，未形成独立训练seed统计。已确认配置相同不代表整个GPU训练逐位确定；既有默认CUDA反向分叉审计仍适用，但本次尚未量化它对0.1734分差的贡献。实时共享当前ViT且未来stop-grad仍为另一种教师模式（93.8786），不能与独立永久冻结混称为同一次“关闭EMA”实验。

**Proposal16为92.7522，比默认64个候选的A28低1.2898分，配对区间[-1.7323,-0.8697]不跨0。** 已核对实际训练、val和最终测试均为`proposal_num=16`；将它恢复为64后，保存的模型配置与A28主实验完全一致，Trainer、训练seed及其余训练配置也一致。D8数量、未来32R与动作8pose没有同步减少。该比较是独立重训后候选数16／64的整体配方差异，不能解释成同一checkpoint只在推理时删去48条候选。

相对A28，EP为-1.9957、DAC为-0.4940、TTC为-0.4034个百分点，NC为-0.0247，DDC反而为+1.0168。总分下降伴随进度与可行驶区域合规降低；候选覆盖、训练匹配以及Scorer排序都可能参与，现有总分和分项没有分开其贡献。16个候选的最后一轮val为91.3352，与最终navtest下降方向一致。该段记录的是11月10日10:00的截点；截至2026-11-11 10:33，Proposal32／128已完成93.5364／94.4177，本轮16／32／64／128的点估计依次提高，完整比较见本次数量／时间／D4结果更新。

配对95%区间按136个真实navtest log重采样10,000次、seed2，只描述指定checkpoint的测试集不确定性，不包含重新训练或独立训练seed方差；最终成绩采用navtest，中间val单列。

[最新137份正式CSV、配置与配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261110_morning/evidence.json)。

GF-a28_frozen_future_repeat证据：[CSV][r-GF-a28_frozen_future_repeat] · [实际训练配置][c-GF-a28_frozen_future_repeat] · [种子协议][s-GF-a28_frozen_future_repeat] · [最终权重][k-GF-a28_frozen_future_repeat]。

GF-a28_proposals16证据：[CSV][r-GF-a28_proposals16] · [实际训练配置][c-GF-a28_proposals16] · [种子协议][s-GF-a28_proposals16] · [最终权重][k-GF-a28_proposals16]。

[r-GF-original_pretrained_rope]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_original_pretrained_rope/gapfill_original_pretrained_rope_seed2_20261102_214942/2026.11.03.22.10.11.csv
[r-GF-a28_frozen_future_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_frozen_future/gapfill_a28_frozen_future_repeat_seed2_20261109_002556/2026.11.10.03.47.46.csv
[c-GF-a28_frozen_future_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_frozen_future/gapfill_a28_frozen_future_repeat_seed2_20261109_002556/code/hydra/config.yaml
[s-GF-a28_frozen_future_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_frozen_future/gapfill_a28_frozen_future_repeat_seed2_20261109_002556/seed_protocol.json
[k-GF-a28_frozen_future_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_frozen_future/gapfill_a28_frozen_future_repeat_seed2_20261109_002556/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_proposals16]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_proposals16/gapfill_a28_proposals16_seed2_20261109_011831/2026.11.10.04.12.52.csv
[c-GF-a28_proposals16]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_proposals16/gapfill_a28_proposals16_seed2_20261109_011831/code/hydra/config.yaml
[s-GF-a28_proposals16]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_proposals16/gapfill_a28_proposals16_seed2_20261109_011831/seed_protocol.json
[k-GF-a28_proposals16]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_proposals16/gapfill_a28_proposals16_seed2_20261109_011831/lightning_logs/version_0/checkpoints/last.ckpt

## 20. A28：当前DINOv3 ViT-L全参数训练，未来EMA／永久冻结（2026-11-10）

这两组基于**当前复现版A28的全量navtrain配方**，当前ViT直接加载官方DINOv3 ViT-L预训练权重，全参数训练，**不创建Q/V LoRA模块**。Action-DiT仍加载A28指定的256宽预训练权重，并使用原continuous RoPE。各组从预训练初始化开始新的25轮训练，不从已训练A28的最终checkpoint续训。2026-11-10已分别续接到`dlc1aktix72nfi39`和`dlc18onp57b25zc1`，等待现有任务训练、正式测试完成后启动；排布及16节点核对见本节末尾。

| 编号／训练配置 | 当前帧ViT | 未来帧ViT | 未来目标 |
| --- | --- | --- | --- |
| 1：[gapfill_a28_full_vit_ema.yaml](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_full_vit_ema.yaml) | DINOv3 ViT-L全参数训练，不创建LoRA | 独立无梯度副本，每次optimizer step后对整个可训练ViT参数做EMA，decay=0.999 | 每帧原生4个Register，8帧共32个1024维token |
| 2：[gapfill_a28_full_vit_frozen_future.yaml](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_full_vit_frozen_future.yaml) | 同实验1，全参数训练，不创建LoRA | 独立预训练副本永久冻结，不做EMA、不进入优化器 | 同实验1，原生4个Register/帧 |

Agent配置分别为[EMA组](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_a28_full_vit_ema.yaml)和[冻结未来组](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_a28_full_vit_frozen_future.yaml)。两组均设置`image_backbone.use_lora=false`、`lora_rank=0`、`finetune=true`，第二组仅将第一组的`future_register.teacher_mode=ema`改为`frozen`。

**其余训练与测试设置保持A28：** 85,109个navtrain训练场景、18,179个独立val场景，8节点×8卡、每卡batch1、global batch64、25轮／33,250次更新；AdamW峰值LR **2e-4**、原10% warmup及cosine日程。当前图像1152×672，未来图像384×384；Proposal64，动作始终4秒2Hz、8个pose；H＋0.5D8轨迹L1及H＋D8对应未来监督；预测轨迹和预测Register进入Scorer前仍detach。未来原生Register的同一表示用于加噪锚点和未来loss监督，不改为patch pooling。

继续使用BF16训练、FP32验证、当前视觉block梯度检查点、关闭DiT梯度检查点、teacher batch32、推理K/V缓存及10步Euler。**训练seed2在整个模型创建前固定；训练后自动执行逐场景seed2／FP32 navtest。** 当前ViT、未来教师和DiT的结构配置在训练、val及最终测试中一致；测试从各自最终权重恢复，不再加载DiT初始化权重。

启动命令如下。DLC应为8节点、每节点8卡；平台在每个节点执行一次同一命令，入口内部启动torchrun。两个实验使用各自独立的run ID；多次重跑时可在所有节点统一设置新的`DRIVOR_RUN_ID`。

```bash
# 1：当前DINOv3 ViT-L全参数训练，无LoRA；未来ViT做EMA。
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_full_vit_train_eval.sh 1

# 2：当前DINOv3 ViT-L全参数训练，无LoRA；未来ViT永久冻结。
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_full_vit_train_eval.sh 2
```

只查看模型配置而不启动训练：

```bash
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_full_vit_train_eval.sh 1 --cfg job --package agent --resolve
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_full_vit_train_eval.sh 2 --cfg job --package agent --resolve
```

**已补齐两个必要实现：** [DINOv3编码器](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit/dinov3_image_encoder.py)原来在关闭LoRA时仍冻结主干，现在`finetune=true`会放开全部原生ViT参数；[未来教师](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit_register/teacher.py)原EMA只更新LoRA的有效Q/V矩阵，现在还会跟踪可训练原生参数，包括patch/token embedding、完整Q/K/V及bias、attention输出投影、MLP、LayerScale和Norm。冻结组的教师更新仍为no-op，两个教师均保持no-grad。未来loss仍可通过当前Scene条件分支训练当前ViT，目标侧未来编码不直接回传梯度。

原A28的LoRA路径仍仅更新有效Q/V，冻结的其它原生权重不参与EMA算术。当前ViT内部仍保持A28的eval行为来关闭预训练随机RoPE增强；这只约束前向行为，**不关闭全参数训练的autograd和optimizer更新**。去掉LoRA也去掉了其初始化时的随机数消耗，因此与旧LoRA组比较时不能假设后续随机任务头的初值逐位相同；这两个无LoRA新配置之间使用同seed初始化作直接EMA／冻结对照。

验证记录：[64项测试通过](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_full_vit_20261110/test_validation.json) · [四次实际训测启动配置解析](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_full_vit_20261110/launcher_validation.json)。测试覆盖无LoRA的全参数反传、全部可训练原生权重的EMA、永久冻结教师不变、优化器完整且排除教师，以及推理不读取未来教师；保留原A28与LoRA回归验证。这些检查不报告NAVSIM性能；正式训测已完成91.2471／89.4255，见第25节。

[真实预训练权重的完整初始化核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_full_vit_20261110/initialization_validation.json)已通过：两个模型均没有LoRA模块；当前ViT的303,154,176个原生参数全部可训练，整个A28模型的525,251,081个可训练参数完整、唯一地进入优化器，未来教师参数全部排除。两组全部模型参数的初始SHA256一致，EMA组跟踪343个可训练原生参数张量；对修改前源码的三次LoRA EMA更新比较也逐位一致。该核验在CPU使用真实DINOv3／Action-DiT预训练权重构造模型，不包含64卡完整训练或正式NAVSIM评测。


### 两组全参数ViT实验已续接（2026-11-10）

截至2026-11-12 11:21，两组全参数ViT均完成25轮及正式测试：未来EMA为[**91.2471**][r-GF-a28_full_vit_ema]，未来永久冻结为[**89.4255**][r-GF-a28_full_vit_frozen_future]。EMA组之后的每帧2个平均Register已接棒第12轮训练；前置与run ID保留如下。

| DLC | 当前最后一组任务 | 后续实验 | 新run ID |
| --- | --- | --- | --- |
| `dlc1aktix72nfi39` | 未来4秒1Hz，动作仍4秒2Hz | 1：当前ViT全参数训练＋未来EMA | `gapfill_a28_full_vit_ema_seed2_20261110_115035` |
| `dlc18onp57b25zc1` | H＋0.5D4，未来监督对应D4 | 2：当前ViT全参数训练＋未来永久冻结 | `gapfill_a28_full_vit_frozen_future_seed2_20261110_115035` |

两组各自的8节点续接程序已安装、验证并保持心跳，安装时状态为`waiting_predecessor`，最新已完成正式训测。放行条件是各自前置实验的**8节点全部退出码0、正式navtest包含12,146个唯一有效场景且GPU空闲**，随后8节点共同启动。前置实验使用自己的原代码快照；新实验使用本次独立[源码快照](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_full_vit_20261110_115035/source_snapshot)，不会从前置实验的checkpoint续训。两个新实验仍为全量navtrain、Proposal64、未来8帧32R、H＋0.5D8；前置任务的4帧或D4设置不会传入新实验。

实际队列执行的包装命令如下，包装内部调用本节的实验1／实验2入口，并固定独立run ID、主节点及端口、绝对PYTHONPATH和数据根目录。入口自动从头训练并在主节点完成逐场景seed2／FP32正式测试。

```bash
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_full_vit_20261110_115035/a28_full_vit_ema.command.sh
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_full_vit_20261110_115035/a28_full_vit_frozen_future.command.sh
```

现有原入口和保留进程保持原状态，未向训练或测试进程发送信号。续接程序最后一组完成后按现有策略保留24小时；`dlc18onp57b25zc1`原入口已读入的截止仍为2026-11-13 01:30（北京时间），其容器生命周期还受该截止控制，未将修改磁盘deadline文件当作已延长运行中进程。原有主实验结果均保留，两组新实验已归档91.2471／89.4255，完整证据见第25节。

[快照版四次训测配置核对](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_full_vit_queue_20261110/launcher_validation.json) · [16节点续接与现有训练进程核对](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_full_vit_queue_20261110/queue_verification.json) · [两条正式续接记录](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_full_vit_queue_20261110/registered_continuations.json)。

## 21. 全量A28：Action与未来Register互相不可见（2026-11-10）

最新已完成双向隔离mask正式navtest93.9642，默认94.0420及双向94.0517同配方比较见文末；以下配置与安装记录保留。

基于当前复现版A28，新增 **`attention_mode: block_diagonal`**。当前DINOv3 ViT-L仍训练Q/V LoRA，未来DINOv3使用EMA、读取每帧原生4个Register；Action-DiT加载A28指定的256宽预训练权重，保持原continuous RoPE及Action在前的顺序。本组只改变self-attention可见性，继承[预训练A28 Agent](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_original_pretrained_rope.yaml)。

每条候选的序列仍是`[Action(8) | Register(32)]`，40×40的mask按以下规则设置，行是Query、列是Key：

| Query读取Key | Action 8个 | Register 32个 |
| --- | --- | --- |
| Action | 全部允许 | 全部禁止 |
| Register | 全部禁止 | 全部允许 |

Action与Register各自内部仍全连接；不同候选之间仍隔离，不加按时间下三角的因果mask。相比默认A28的`register_reads_action`，只额外关闭Register读取Action这一块；默认与已有`bidirectional`两种模式继续保留。

**未来预测、未来loss和Scorer的Register输入全部保留。** H＋0.5D8轨迹L1、H＋D8各自对应的未来velocity监督、Proposal64、动作4秒2Hz共8个pose、未来8帧×4个Register共32个1024维token均保持A28配置。未来loss对Action输入及其专用`action_encoder`的直接梯度被阻断，但仍可训练共享DiT block和当前视觉条件分支；共享参数的更新仍可能影响动作输出。两块通过cross-attention分别读取当前视觉。Scorer继续读取detach后的预测轨迹及预测Register；本组没有删除未来分支或改成Scorer不读Register。

训练采用全量navtrain 85,109场景、独立val 18,179场景，25轮／33,250次更新、8节点×8卡、global batch64、AdamW峰值LR 2e-4及原warmup/cosine。保持当前视觉梯度检查点、关闭DiT梯度检查点、teacher batch32及推理K/V缓存。训练seed2在完整模型创建前固定，BF16训练／FP32验证；训练后自动执行逐场景seed2／FP32 navtest。训练、val与最终测试均使用`block_diagonal`。

配置与入口：

| 文件 | 用途 |
| --- | --- |
| [gapfill_a28_block_diagonal.yaml](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_block_diagonal.yaml) | 全量A28训练配置 |
| [drivoR_gapfill_a28_block_diagonal.yaml](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_a28_block_diagonal.yaml) | 只将A28的attention mode改为block_diagonal |
| [run_drivor_a28_block_diagonal_train_eval.sh](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_block_diagonal_train_eval.sh) | 固定seed2，从头训练后自动正式测试 |

每个DLC节点执行一次同一命令；入口内部启动torchrun，8节点应使用同一run ID：

```bash
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_block_diagonal_train_eval.sh
```

只查看配置，不启动训练：

```bash
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_block_diagonal_train_eval.sh --cfg job --package agent --resolve
```

手动重测这组自己的最终checkpoint时，也应使用对应Agent配置：

```bash
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/evaluation/run_drivor_gapfill_evaluation.sh a28_block_diagonal /absolute/path/to/last.ckpt
```

[行为验证测试](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/tests/test_a28_block_diagonal.py)覆盖两个方向的前向扰动与反向梯度隔离、同块及当前视觉通路仍有效、打开Register读取Action的正向对照、共享未来loss与detach评分、EMA更新和checkpoint恢复后的同配置推理。覆盖A28实际24×128注意力拆头维度及有／无梯度重算。本组已于2026-11-10续接到`dlcsbo8i3ld3ajoc`的D2监督实验之后；8节点续接已验证，截至2026-11-11 16:44，D2已完成93.1503，双向隔离mask已接棒训练，第1/25轮，尚无其正式PDMS。

验证已完成：[54项测试通过](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_block_diagonal_20261110/test_validation.json) · [实际训练／测试入口的完整配置核对](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_block_diagonal_20261110/launcher_validation.json)。训练和测试模型配置一致（测试不重复加载DiT初始化权重），两端均固定seed2；配置查询没有启动Trainer或正式评测。


### 双向隔离mask已续接（2026-11-10）

安装时的8节点`waiting_predecessor`核验记录在下表保留；截至2026-11-11 16:44的最新状态为运行本组双向隔离训练，尚无正式分数。 最新截至2026-11-14 21:41已完成93.9642，详见最新结果比较。

截至2026-11-12 11:21，`dlcsbo8i3ld3ajoc`的Proposal128和H＋0.5D2均已完成训练及正式navtest，D2为93.1503；A28双向隔离mask已接棒训练，第21/25轮。排布为：**Proposal128（已完成）→ D2（已完成）→ 双向隔离mask（正在训练，待正式测试）**。

| DLC | 前置run ID | 新run ID | 已验证状态 |
| --- | --- | --- | --- |
| `dlcsbo8i3ld3ajoc` | `gapfill_a28_diverse2_seed2_20261109_011831` | `gapfill_a28_block_diagonal_seed2_20261110_200958` | 8/8节点`waiting_predecessor` |

前置D2必须**8节点退出码全部为0、正式navtest包含12,146个唯一有效场景，且8节点GPU全部空闲**，续接程序才共同放行。新实验使用本次包含`block_diagonal`实现的独立[源码快照](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_block_diagonal_20261110_200958/source_snapshot)，从A28预训练初始化重新训练；前置D2的checkpoint、监督条数和环境变量不会传入本组。本组恢复H＋0.5D8，仍为Proposal64、动作8pose、未来8帧32R、当前LoRA32及未来EMA；Scorer仍读detach后的预测Register。训练、验证与最终逐场景seed2／FP32测试的mask配置一致。

实际排队包装命令：

```bash
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_block_diagonal_20261110_200958/a28_block_diagonal.command.sh
```

该包装内部调用本节训练后自动测试入口，固定独立run ID及绝对PYTHONPATH。所有现有训练进程的PID与启动时间在安装前后保持一致；原入口和保留进程保持运行，未打断前序任务。新续接程序成功后保留24小时；训练或测试失败则持续保留各节点供检查。此处24小时是新续接程序的保留期，原容器最终回收仍受既有入口的保留机制控制。

[快照版训测配置核对](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_block_diagonal_queue_20261110/launcher_validation.json) · [8节点续接、心跳和既有训练进程核对](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_block_diagonal_queue_20261110/queue_verification.json) · [正式续接记录](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_block_diagonal_queue_20261110/registered_continuations.json)。

## 22. 全量A28：四个原生Register平均为每帧1／2个（2026-11-11）

两项均正式完成：每帧1个94.0220、2个93.8798；未来加噪、监督和Scorer分别一致使用8／16个总token，比较见文末。

这两组基于**全量navtrain、预训练原Action-DiT、原continuous RoPE的复现版A28**。当前DINOv3 ViT-L继续Q/V LoRA32微调，未来ViT继续EMA（decay=0.999）；两端ViT内部都保留完整的4个原生Register。只在未来教师读出后，对**同一帧的4个最终归一化Register特征**做无参数平均，不做时间池化，不使用patch token。这里继承A28默认`register_reads_action`：Action不能读取Register，Register可以读取Action；不是第21节的双向隔离mask。

将每帧原生Register按输出顺序记为`r0,r1,r2,r3`：

| 实验／对照 | 每帧未来读出 | 8个未来帧的总token数 | Action＋Register序列长度 | Scorer未来投影输入宽度 |
| --- | --- | ---: | ---: | ---: |
| A28原配置 | 原生`r0,r1,r2,r3` | 32 | 40 | 32,768 |
| 1：`a28_register_avg1` | `(r0+r1+r2+r3)/4`，1个1024维token | 8 | 16 | 8,192 |
| 2：`a28_register_avg2` | `(r0+r1)/2`与`(r2+r3)/2`，2个1024维token | 16 | 24 | 16,384 |

两组对连续Register索引分组，不给Register赋予图像象限含义。平均在FP32中完成；随后**直接对1个／2个池化结果加独立标准高斯噪声**，不是先对4个分别加噪再平均。未来预测、human与D8各自的对应未来监督、验证和推理均使用同一池化数量；未来loss仍对token及特征维取均值，保持原weight与velocity形式。Scorer继续读detach后的预测轨迹及预测Register，按总token数自动调整未来投影输入宽度，不再接收或补回4个token。因此这组比较的是未来读出与预测token容量，Scorer输入参数量也随其宽度变化。

保持动作轨迹**4秒／2Hz／8个pose**，未来仍为+0.5至+4秒的8帧，每帧分辨率384×384；Proposal64、human＋0.5D8轨迹L1、human＋D8配对未来监督均不变。使用完整navtrain 85,109场景、独立val 18,179场景，8节点×8卡、global batch64、25轮／33,250次更新；沿用A28加速设置、峰值LR 2e-4及原warmup/cosine。训练seed2在完整模型创建前固定，BF16训练／FP32验证；训练后自动进行逐场景seed2／FP32 navtest。

| 实验 | 训练配置 | Agent配置 |
| --- | --- | --- |
| 1：每帧1个平均Register | [gapfill_a28_register_avg1.yaml](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_register_avg1.yaml) | [drivoR_gapfill_a28_register_avg1.yaml](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_a28_register_avg1.yaml) |
| 2：每帧2个平均Register | [gapfill_a28_register_avg2.yaml](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_register_avg2.yaml) | [drivoR_gapfill_a28_register_avg2.yaml](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_a28_register_avg2.yaml) |

两组Agent分别只新增`future_register.register_pool_count: 1`／`2`，继承其余完整A28配置。未设置该字段时，已有4个原生Register以及patch教师路径保持原行为。ViT的原生storage token数量、预训练加载和EMA有效Q/V权重更新方式保持不变。

启动入口[run_drivor_a28_register_count_train_eval.sh](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_register_count_train_eval.sh)，每个DLC节点执行同一组对应命令，8节点使用同一个run ID：

```bash
# 实验1：每帧4个原生Register平均成1个，训练后自动测试
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_register_count_train_eval.sh 1

# 实验2：每帧4个原生Register分两组平均成2个，训练后自动测试
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_register_count_train_eval.sh 2
```

入口也接受`a28_register_avg1`／`a28_register_avg2`作为参数，固定seed2、关闭自动恢复，从A28预训练初始化开始；默认run ID包含实验名、seed2及DLC ID。再次重复同一组时需为所有节点统一指定新的`DRIVOR_RUN_ID`，避免与旧输出目录混用。

只查看配置：

```bash
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_register_count_train_eval.sh 1 --cfg job --package agent --resolve
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_register_count_train_eval.sh 2 --cfg job --package agent --resolve
```

手动重测各自checkpoint时使用相应Agent，不能将1个／2个Register的checkpoint配给原4个Register或另一组：

```bash
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/evaluation/run_drivor_gapfill_evaluation.sh a28_register_avg1 /absolute/path/to/avg1/last.ckpt
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/evaluation/run_drivor_gapfill_evaluation.sh a28_register_avg2 /absolute/path/to/avg2/last.ckpt
```

两组已于2026-11-11按顺序续接到`dlc16mhamjyg8qtw`与`dlc1aktix72nfi39`的队列末尾；16节点续接已验证，截至2026-11-12 11:21，每帧1个已完成94.0220，每帧2个第12轮训练，暂无后者正式PDMS。[行为测试](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/tests/test_a28_register_pool_count.py)覆盖逐帧平均与无效帧、池化后加噪、human/D8未来配对、未来loss梯度、Scorer detach、EMA更新以及同数量checkpoint恢复和推理；[原教师行为对照](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_register_pool_count_20261111/existing_teacher_validation.json)对本次修改前的实际代码检查原4个Register与patch目标，包含EMA更新前后的逐位一致性；[完整训测配置核对](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_register_pool_count_20261111/launcher_validation.json)记录两个实际入口的训练与测试配置，配置查询不会启动Trainer或正式评测。


### 两组Register数量实验已续接（2026-11-11）

| DLC | 当前最后一组任务 | 后续实验 | 新run ID |
| --- | --- | --- | --- |
| `dlc16mhamjyg8qtw` | 未来2秒2Hz（动作仍4秒2Hz） | 每帧四个Register平均成1个 | `gapfill_a28_register_avg1_seed2_20261111_032356` |
| `dlc1aktix72nfi39` | 当前ViT全参数训练＋未来EMA | 每帧四个Register平均成2个 | `gapfill_a28_register_avg2_seed2_20261111_032356` |

截至安装时，两个前置任务均在8个节点训练。`dlc16mhamjyg8qtw`的Proposal32已经完成；`dlc1aktix72nfi39`的未来4秒1Hz已经完成，且已启动此前排队的全参数ViT＋EMA。此次续接分别排在未来2秒2Hz和全参数ViT＋EMA的**训练及正式测试之后**，不会跳过任何原队列任务。

放行条件是各自前置实验的**8节点退出码全部为0、正式navtest包含12,146个唯一有效场景、8节点GPU全部空闲**；新组随后共同启动。两组使用本次含Register平均读出代码的独立[源码快照](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_register_pool_count_20261111_032356/source_snapshot)，从A28预训练初始化重新训练；两端恢复A28的当前LoRA32、未来EMA0.999、8个未来帧、H＋0.5D8和Proposal64，不继承前置任务的4帧、全参数训练或checkpoint。训测使用同一Register数量和默认单向mask，训练及逐场景正式测试均固定seed2。

实际队列包装命令：

```bash
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_register_pool_count_20261111_032356/a28_register_avg1.command.sh
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_register_pool_count_20261111_032356/a28_register_avg2.command.sh
```

安装时两个DLC各8个节点续接程序均为`waiting_predecessor`；128个现有训练进程各自的PID与启动时间在安装前后保持一致。截至2026-11-12 11:21，每帧1个平均Register已完成94.0220；全参数ViT＋EMA已完成91.2471，每帧2个平均Register已接棒第12轮训练，尚无其正式分数。原入口及保留进程保持原状态；新续接程序成功后保留24小时，失败则持续保留节点供检查，容器最终回收仍由既有入口的保留机制控制。 最新截至2026-11-14 21:41每帧2个已完成93.8798，参见当前Register数量对照。

[快照版四次训测配置核对](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_register_pool_count_queue_20261111/launcher_validation.json) · [16节点续接、心跳和现有训练进程核对](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_register_pool_count_queue_20261111/queue_verification.json) · [两条正式续接记录](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_register_pool_count_queue_20261111/registered_continuations.json)。

## 23. Proposal32／128、未来时间网格与D4正式结果（2026-11-11 10:33）

五组均已完成全量navtrain 85,109场景、25轮／33,250次更新、8节点成功训测；18,179个val独立验证。正式navtest均为相同12,146个有效、唯一场景，逐场景seed2／FP32，恢复各自最终last.ckpt。保存的训练／测试Agent与模型配置一致；相对A28主实验，每组模型配置只改变候选数、未来帧索引或Diverse监督条数中的一项，Trainer和训练seed相同。当前DINOv3 LoRA、未来EMA、预训练原Action-DiT、原continuous RoPE和Scorer读取预测Register均保留。

| 新完成A28消融：全量navtrain | 正式navtest PDMS | Δ对A28 94.0420 | 136-log配对95%区间 | 最后一轮独立val |
| --- | ---: | ---: | --- | ---: |
| Proposal 32 | [**93.5364**][r-GF-a28_proposals32] | -0.5056 | [-0.9175, -0.1337] | 92.2580 |
| Proposal 128 | [**94.4177**][r-GF-a28_proposals128] | +0.3757 | [+0.0369, +0.6913] | 93.6459 |
| 未来4秒1Hz：4帧、16R | [**93.9100**][r-GF-a28_future_4s1hz] | -0.1320 | [-0.4596, +0.1709] | 92.8384 |
| 未来2秒2Hz：4帧、16R | [**93.7108**][r-GF-a28_future_2s2hz] | -0.3312 | [-0.6825, -0.0010] | 93.0114 |
| H＋0.5D4：各轨迹配自身未来 | [**93.8798**][r-GF-a28_diverse4] | -0.1622 | [-0.4764, +0.1320] | 92.9293 |

| 初始化Proposal数：训测一致 | navtest PDMS | Δ对64候选A28 | 最后一轮独立val |
| ---: | ---: | ---: | ---: |
| 16 | [**92.7522**][r-GF-a28_proposals16] | -1.2898 | 91.3352 |
| 32 | [**93.5364**][r-GF-a28_proposals32] | -0.5056 | 92.2580 |
| 64 | [**94.0420**][r-GF-a28_repeat] | +0.0000 | 93.0495 |
| 128 | [**94.4177**][r-GF-a28_proposals128] | +0.3757 | 93.6459 |

**本轮候选数16→32→64→128，PDMS依次92.7522→93.5364→94.0420→94.4177，点估计单调提高。** 32相对64为-0.5056，区间[-0.9175, -0.1337]；128相对64为+0.3757，区间[+0.0369, +0.6913]，两项固定权重的测试log区间均不跨0。相邻数量比较32−16、64−32、128−64也均为正、区间不跨0。128是该节11月11日截点的最高点估计；最新256已完成94.4870，A28主基线仍保持64候选的94.0420。

128相对64的EP为+0.8258、DAC为+0.2882个百分点，NC持平，但TTC为−0.3211、DDC为−0.4117；提高总分不代表所有分项改善。候选数在训练、val和正式测试中同步变化，未来仍为8帧32R、H＋0.5D8不变。候选数还影响生成集合、best-of-K匹配及Scorer训练，因此这是重训后的整体数量消融，不能只归因于推理时扩大搜索；各组仅一份训练权重，尚未形成跨训练seed的单调规律或计算效率结论。

**未来只预测4帧时，覆盖4秒的1Hz为93.9100，覆盖2秒的2Hz为93.7108，均未超过默认4秒2Hz的94.0420。** 4秒1Hz相对A28为-0.1320，区间[-0.4596, +0.1709]跨0；2秒2Hz为-0.3312，区间[-0.6825, -0.0010]的上界紧贴0（约−0.0010），不应写成已稳健证明短时域更差。同为4帧，4秒1Hz比2秒2Hz高+0.1993，区间[-0.0984, +0.4892]跨0，只能保留“覆盖完整4秒的点估计更好”的观察。

两组动作始终4秒2Hz、8个pose；只修改未来分支，教师／加噪／预测／loss／Scorer均为4帧×4R=16个未来token，且使用原A28对应物理时间的位置编码。相对8帧A28，未来token数和Scorer投影输入宽度也同步缩小，因此不是固定32R、只减少监督帧的对照。中间val反而是2秒2Hz 93.0114高于4秒1Hz 92.8384，与navtest排序不同，正式结论仍以最终navtest为准。

**D4为93.8798，相对D8 A28为-0.1622，区间[-0.4764, +0.1320]跨0，当前没有减少Diverse监督条数的性能收益。** 仅将监督上限从8改为4，仍从原D8源按slot顺序选前4条有效、非padding轨迹，每条使用自身对应未来，human监督保留。Diverse轨迹loss仍按有效条数平均后乘0.5，并未改为总权重减半。未来仍8帧32R、Proposal64；未来loss的有效GT组成和human／Diverse平均占比随监督子集一起变化。截至2026-11-11 16:44，D2已正式完成93.1503，D2／D4／D8本轮点估计依次提高；D2的下降更明确，D4−D8区间仍跨0，最新对照见本次D2结果更新。

95%区间按136个真实navtest log配对重采样10,000次、seed2，按场景数加权。它只描述指定checkpoint和固定推理seed下的测试log抽样不确定性，不包含独立训练seed或GPU数值执行方差；val不替代navtest。

[最新142份正式CSV、训测配置及配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261111/evidence.json)。

GF-a28_proposals32证据：[CSV][r-GF-a28_proposals32] · [实际训练配置][c-GF-a28_proposals32] · [种子协议][s-GF-a28_proposals32] · [最终权重][k-GF-a28_proposals32]。

GF-a28_proposals128证据：[CSV][r-GF-a28_proposals128] · [实际训练配置][c-GF-a28_proposals128] · [种子协议][s-GF-a28_proposals128] · [最终权重][k-GF-a28_proposals128]。

GF-a28_future_4s1hz证据：[CSV][r-GF-a28_future_4s1hz] · [实际训练配置][c-GF-a28_future_4s1hz] · [种子协议][s-GF-a28_future_4s1hz] · [最终权重][k-GF-a28_future_4s1hz]。

GF-a28_future_2s2hz证据：[CSV][r-GF-a28_future_2s2hz] · [实际训练配置][c-GF-a28_future_2s2hz] · [种子协议][s-GF-a28_future_2s2hz] · [最终权重][k-GF-a28_future_2s2hz]。

GF-a28_diverse4证据：[CSV][r-GF-a28_diverse4] · [实际训练配置][c-GF-a28_diverse4] · [种子协议][s-GF-a28_diverse4] · [最终权重][k-GF-a28_diverse4]。

[r-GF-a28_proposals32]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_proposals32/gapfill_a28_proposals32_seed2_20261109_011831/2026.11.10.11.28.08.csv
[c-GF-a28_proposals32]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_proposals32/gapfill_a28_proposals32_seed2_20261109_011831/code/hydra/config.yaml
[s-GF-a28_proposals32]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_proposals32/gapfill_a28_proposals32_seed2_20261109_011831/seed_protocol.json
[k-GF-a28_proposals32]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_proposals32/gapfill_a28_proposals32_seed2_20261109_011831/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_proposals128]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_proposals128/gapfill_a28_proposals128_seed2_20261109_011831/2026.11.10.17.34.55.csv
[c-GF-a28_proposals128]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_proposals128/gapfill_a28_proposals128_seed2_20261109_011831/code/hydra/config.yaml
[s-GF-a28_proposals128]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_proposals128/gapfill_a28_proposals128_seed2_20261109_011831/seed_protocol.json
[k-GF-a28_proposals128]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_proposals128/gapfill_a28_proposals128_seed2_20261109_011831/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_future_4s1hz]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_future_4s1hz/gapfill_a28_future_4s1hz_seed2_20261109_011831/2026.11.11.00.57.36.csv
[c-GF-a28_future_4s1hz]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_future_4s1hz/gapfill_a28_future_4s1hz_seed2_20261109_011831/code/hydra/config.yaml
[s-GF-a28_future_4s1hz]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_future_4s1hz/gapfill_a28_future_4s1hz_seed2_20261109_011831/seed_protocol.json
[k-GF-a28_future_4s1hz]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_future_4s1hz/gapfill_a28_future_4s1hz_seed2_20261109_011831/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_future_2s2hz]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_future_2s2hz/gapfill_a28_future_2s2hz_seed2_20261109_011831/2026.11.11.08.11.42.csv
[c-GF-a28_future_2s2hz]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_future_2s2hz/gapfill_a28_future_2s2hz_seed2_20261109_011831/code/hydra/config.yaml
[s-GF-a28_future_2s2hz]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_future_2s2hz/gapfill_a28_future_2s2hz_seed2_20261109_011831/seed_protocol.json
[k-GF-a28_future_2s2hz]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_future_2s2hz/gapfill_a28_future_2s2hz_seed2_20261109_011831/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_diverse4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_diverse4/gapfill_a28_diverse4_seed2_20261109_011831/2026.11.11.02.55.14.csv
[c-GF-a28_diverse4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_diverse4/gapfill_a28_diverse4_seed2_20261109_011831/code/hydra/config.yaml
[s-GF-a28_diverse4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_diverse4/gapfill_a28_diverse4_seed2_20261109_011831/seed_protocol.json
[k-GF-a28_diverse4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_diverse4/gapfill_a28_diverse4_seed2_20261109_011831/lightning_logs/version_0/checkpoints/last.ckpt

## 24. D2正式完成：Diverse监督上限2／4／8（2026-11-11 16:44）

本组已完成全量navtrain 85,109场景、25轮／33,250次更新、8节点成功训测，18,179个val独立验证。最终navtest为相同12,146个有效、唯一场景，逐场景seed2／FP32，恢复本组最终last.ckpt。实际训练和测试Agent、模型配置一致；相对A28主实验，模型配置仅增加`pseudo_expert.supervision_top_k=2`，其余模型配置、Trainer及训练seed=2一致。

| Diverse监督上限：各轨迹仍配自身未来 | 正式navtest PDMS | Δ对D8 A28 94.0420 | 最后一轮独立val |
| --- | ---: | ---: | ---: |
| H＋0.5D2 | [**93.1503**][r-GF-a28_diverse2] | -0.8917 | 92.0588 |
| H＋0.5D4 | [**93.8798**][r-GF-a28_diverse4] | -0.1622 | 92.9293 |
| H＋0.5D8：A28 | [**94.0420**][r-GF-a28_repeat] | +0.0000 | 93.0495 |

**D2正式navtest为93.1503，相对D8 A28为-0.8917，相对D4为-0.7295。** 配对95%区间分别为[-1.2876, -0.4754]、[-1.0967, -0.3408]，均不跨0。本轮D2→D4→D8的点估计为93.1503→93.8798→94.0420；D2落后较明确，D4−D8为−0.1622、区间[−0.4764,+0.1320]仍跨0，不能宣布D8稳定优于D4。

**D2的下降主要伴随进度降低，安全分项并未统一变差。** 相对D8，EP为-2.0979、TTC为-0.3046、NC为-0.0782个百分点；DAC为+0.2223、DDC为+1.0621，Comfort为-0.0247。相对D4，D2的EP也低2.1297个百分点。分项提示进度／安全取舍，不能直接把分项均值差拆成PDMS的因果贡献，亦不能仅凭最终选中轨迹定位到生成覆盖或Scorer排序。D2最后一轮独立val为92.0588，低于D4的92.9293和D8的93.0495，方向与最终navtest一致。

**这是Diverse轨迹与配对未来监督集合的消融。** 保留human，原轨迹源仍`top_k=8`，按原slot顺序选择前2条有效、非padding轨迹，每条仍使用自身未来视频；D2包含于D4。Diverse轨迹项仍按有效条数平均后乘0.5，并非总loss权重减至D8的四分之一。未来loss中的GT集合和human／Diverse平均占比也同时变化，因此不能把下降单独归因于轨迹监督条数或未来监督条数。Proposal仍64，动作仍4秒2Hz、8个pose，未来仍8帧×4个原生Register，共32R；当前DINOv3 LoRA、未来EMA、原预训练Action-DiT、continuous RoPE及Scorer读取预测R均保持。

当前结果支持保留D8作为A28默认监督集合；D4是否可在接近性能下减少训练成本仍需另测成本并重复训练。本轮每个监督上限只有一份训练权重，尚未形成独立训练seed统计，不能外推为所有轨迹源、架构或数据规模的单调规律。

95%区间以136个真实navtest log为单位配对重采样10,000次、seed2，按场景数加权；仅覆盖指定checkpoint和固定推理seed下的测试log不确定性，不包含独立训练seed或GPU训练数值方差。

[最新143份正式CSV、训测配置及配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261111_afternoon/evidence.json)。

GF-a28_diverse2证据：[CSV][r-GF-a28_diverse2] · [实际训练配置][c-GF-a28_diverse2] · [种子协议][s-GF-a28_diverse2] · [最终权重][k-GF-a28_diverse2]。

[r-GF-a28_diverse2]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_diverse2/gapfill_a28_diverse2_seed2_20261109_011831/2026.11.11.15.51.44.csv
[c-GF-a28_diverse2]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_diverse2/gapfill_a28_diverse2_seed2_20261109_011831/code/hydra/config.yaml
[s-GF-a28_diverse2]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_diverse2/gapfill_a28_diverse2_seed2_20261109_011831/seed_protocol.json
[k-GF-a28_diverse2]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_diverse2/gapfill_a28_diverse2_seed2_20261109_011831/lightning_logs/version_0/checkpoints/last.ckpt

## 25. 当前ViT全参数训练与平均Register正式结果（2026-11-12 11:21）

三组均完成全量navtrain 85,109场景、25轮／33,250次更新和8节点成功训测，18,179个val独立验证。正式navtest采用各自最终last.ckpt、逐场景seed2／FP32，均为相同12,146个有效、唯一场景。实际训练／测试Agent和模型配置一致。预训练原Action-DiT、原continuous RoPE、Proposal64、动作4秒2Hz共8个pose、H＋0.5D8及预测未来输入Scorer保持；未来仍覆盖8帧，token数按读出组改变。

| 新完成全量navtrain A28消融 | 正式navtest PDMS | Δ对A28 94.0420 | 136-log配对95%区间 | 最后一轮独立val |
| --- | ---: | ---: | --- | ---: |
| 当前DINOv3全参数训练＋未来EMA | [**91.2471**][r-GF-a28_full_vit_ema] | -2.7949 | [-3.4679, -2.1081] | 90.8444 |
| 当前DINOv3全参数训练＋未来永久冻结 | [**89.4255**][r-GF-a28_full_vit_frozen_future] | -4.6165 | [-5.4185, -3.8139] | 88.0610 |
| 每帧4个原生Register平均成1个，LoRA＋EMA | [**94.0220**][r-GF-a28_register_avg1] | -0.0201 | [-0.3482, +0.2864] | 93.0833 |

| 当前DINOv3训练方式 | 未来EMA：原生4R/帧 | 未来独立永久冻结：原生4R/帧 |
| --- | ---: | ---: |
| Q/V LoRA：原A28配方 | [**94.0420**][r-GF-a28_repeat] | 第一次[**94.1366**][r-GF-a28_frozen_future]；同seed重跑[**93.9632**][r-GF-a28_frozen_future_repeat] |
| 全参数训练，无LoRA | [**91.2471**][r-GF-a28_full_vit_ema] | [**89.4255**][r-GF-a28_full_vit_frozen_future] |

**在当前25轮与A28优化配方下，全参数训练明显低于LoRA。** 全参数＋EMA为91.2471，相对LoRA＋EMA A28为-2.7949、区间[-3.4679, -2.1081]；全参数＋冻结未来为89.4255，相对A28为-4.6165、区间[-5.4185, -3.8139]。同为冻结未来时，全参数组比LoRA冻结第一次／重跑分别低4.7111／4.5377，区间也均不跨0。当前结果支持保留LoRA；它不证明重新调整学习率、优化器分组和训练预算后，全参数微调仍必然更差。

实际全参数组为`use_lora=false, finetune=true, lora_rank=0, freeze_current_vit=false`，并非关闭LoRA后把当前ViT冻结。已有[真实权重初始化与优化器核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_full_vit_20261110/initialization_validation.json)确认无LoRA模块、303,154,176个原生ViT参数全部可训练并进入优化器，未来教师不进入优化器；两组无LoRA模型在同seed构造核验中的初始参数SHA256一致。该构造核验不是DLC训练初始权重的逐卡指纹。去掉LoRA还改变了初始化时的随机数消耗，因此与LoRA组比较不能假定其余任务头的初值逐位相同。当前结果是整套训练方式的比较，不是固定全部其它初值的纯参数子集对照。

**EMA效果依赖当前视觉训练方式。** 两组全参数模型之间，EMA−永久冻结为+1.8215，配对区间[+0.8884, +2.7819]不跨0；而LoRA下EMA为94.0420，冻结两次为94.1366／93.9632，已有对EMA的区间均跨0。不能把LoRA下“冻结与EMA接近”外推到全参数训练，也不能把新全参数结果写成EMA普遍必需。全参数EMA跟踪整个可训练原生ViT；LoRA EMA仍只更新有效Q/V权重，两种目标漂移范围不同。

全参数EMA比冻结未来的EP高4.3847、DAC高1.1362个百分点，但NC低0.6545、TTC低1.1362；总分提高同时存在安全／进度取舍。相对LoRA A28，全参数EMA的EP仅低0.0405，但NC低2.1530、TTC低4.6270；全参数冻结未来同时有EP低4.4252和TTC低3.4909。这说明两组下降的分项表现不同，不能仅凭总分或最后一个batch的未来loss指定训练根因。末轮独立val也分别只有90.8444／88.0610，与navtest下降方向一致。两组各只有一份训练权重，EMA差异尚未覆盖独立训练seed的方差。

**每帧平均成1个Register，当前点估计接近A28。** 94.0220相对原4个Register的94.0420为-0.0201，区间[-0.3482, +0.2864]跨0；最后一轮独立val为93.0833，也接近A28的93.0495。当前未看到保留4个独立Register读出相对整体均值的明确总分收益；这不是已经证明两者等价。

这组仍使用当前DINOv3 Q/V LoRA和未来EMA，ViT内部4个原生Register全部保留；只在教师读出后逐帧计算四个向量的平均，然后对平均后的表示加噪、预测和监督。未来预测总token数从8帧×4=32变为8帧×1=8，Scorer读取这8个预测token，flatten输入宽度由32,768变为8,192。DiT未来序列与Scorer投影形状同步改变，不能称为删除视觉编码器内部3个Register，也不能把它与patch pooling或减少未来时间帧混为一组。相对A28，NC为−0.1770、TTC为−0.3211，而DAC为+0.1317、EP为+0.1489，接近的总分仍含分项取舍。每帧2个平均Register正在训练，暂无正式成绩；尚不能建立1／2／4的完整趋势或宣称实测加速，吞吐、显存与训练重复需另行测量。

95%区间按136个真实navtest log配对重采样10,000次、seed2，按场景数加权，只描述指定checkpoint、固定推理seed下的测试log不确定性，不包含独立训练seed或GPU训练数值方差。

[最新146份正式CSV、训测配置及配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261112/evidence.json)。

GF-a28_full_vit_ema证据：[CSV][r-GF-a28_full_vit_ema] · [实际训练配置][c-GF-a28_full_vit_ema] · [种子协议][s-GF-a28_full_vit_ema] · [最终权重][k-GF-a28_full_vit_ema]。

GF-a28_full_vit_frozen_future证据：[CSV][r-GF-a28_full_vit_frozen_future] · [实际训练配置][c-GF-a28_full_vit_frozen_future] · [种子协议][s-GF-a28_full_vit_frozen_future] · [最终权重][k-GF-a28_full_vit_frozen_future]。

GF-a28_register_avg1证据：[CSV][r-GF-a28_register_avg1] · [实际训练配置][c-GF-a28_register_avg1] · [种子协议][s-GF-a28_register_avg1] · [最终权重][k-GF-a28_register_avg1]。

[r-GF-a28_full_vit_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_full_vit_ema/gapfill_a28_full_vit_ema_seed2_20261110_115035/2026.11.12.01.30.28.csv
[c-GF-a28_full_vit_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_full_vit_ema/gapfill_a28_full_vit_ema_seed2_20261110_115035/code/hydra/config.yaml
[s-GF-a28_full_vit_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_full_vit_ema/gapfill_a28_full_vit_ema_seed2_20261110_115035/seed_protocol.json
[k-GF-a28_full_vit_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_full_vit_ema/gapfill_a28_full_vit_ema_seed2_20261110_115035/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_full_vit_frozen_future]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_full_vit_frozen_future/gapfill_a28_full_vit_frozen_future_seed2_20261110_115035/2026.11.12.03.29.55.csv
[c-GF-a28_full_vit_frozen_future]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_full_vit_frozen_future/gapfill_a28_full_vit_frozen_future_seed2_20261110_115035/code/hydra/config.yaml
[s-GF-a28_full_vit_frozen_future]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_full_vit_frozen_future/gapfill_a28_full_vit_frozen_future_seed2_20261110_115035/seed_protocol.json
[k-GF-a28_full_vit_frozen_future]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_full_vit_frozen_future/gapfill_a28_full_vit_frozen_future_seed2_20261110_115035/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_register_avg1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_register_avg1/gapfill_a28_register_avg1_seed2_20261111_032356/2026.11.12.05.03.31.csv
[c-GF-a28_register_avg1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_register_avg1/gapfill_a28_register_avg1_seed2_20261111_032356/code/hydra/config.yaml
[s-GF-a28_register_avg1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_register_avg1/gapfill_a28_register_avg1_seed2_20261111_032356/seed_protocol.json
[k-GF-a28_register_avg1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_register_avg1/gapfill_a28_register_avg1_seed2_20261111_032356/lightning_logs/version_0/checkpoints/last.ckpt

### 全参数ViT低于LoRA的进一步核对（2026-11-12 11:53）

实际checkpoint确认当前ViT已训练、EMA正常更新／冻结教师不变；全参数组沿用单一AdamW参数组、ViT／DiT／Scorer峰值LR均2e-4且无梯度裁剪。全参数EMA末轮val候选平均／最佳分81.0752／99.3046高于LoRA的78.7643／99.2469，但选中分90.8444低于93.0495，选择损失8.4406高于6.1935，支持评分泛化问题；第14轮val最好92.4628，末轮退化1.6184。冻结未来组第7轮还出现总loss 15.0070、val降至67.1244的失稳。

4个navtrain场景、24张相同D8 Cosmos渲染缓存图片的小样本教师探针中，全参数EMA跨图片特征差异仅约LoRA的40.0%、跨轨迹差异约57.8%，未来loss变小也包含目标本身变得更相似。当前不能宣称全参数训练普遍更差、完全特征塌缩或某一因素已证明为唯一原因。详见[A28主表代码与曲线诊断](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/A28_FAMILY_HISTORY_AND_CURRENT_20261106.md)、[实际核验证据](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_full_vit_audit_20261112/diagnosis.json)及[训练诊断图](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_full_vit_audit_20261112/full_vit_diagnosis.png)。

## 26. A28：Proposal256／128独立重跑／128全量trainval（2026-11-12）

三组现均正式完成：navtrain256为94.4870、128重跑94.2674、trainval128为94.7908；训练与测试Proposal数分别一致。结果比较见文末，以下部署说明按安装时保留。

当前已完成的全量navtrain Proposal128正式navtest为94.4177，相对Proposal64主A28的94.0420为+0.3757。本次准备三组进一步验证，均从A28指定的原Action-DiT预训练初始化开始新训练，保留原continuous RoPE、当前DINOv3 ViT-L Q/V LoRA32、未来DINOv3 EMA原生4个Register/帧、H＋0.5D8轨迹监督及H＋D8配对未来监督，Scorer继续读取预测Register。动作始终4秒2Hz、8个pose；未来仍8帧×4R=32个token，不继承其它未来帧数、Register池化或全参数ViT消融。

| 编号／训练配置 | 初始化Proposal数：训练／val／测试一致 | 训练数据 | 验证用途 |
| --- | ---: | --- | --- |
| 1：[Proposal256](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_proposals256.yaml) | 256 | 全量navtrain 85,109场景 | 与64／128比较候选数增益 |
| 2：[Proposal128独立重跑](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_proposals128_repeat.yaml) | 128 | 全量navtrain 85,109场景 | 独立重训，验证上次128结果的同seed复现 |
| 3：[Proposal128全量trainval](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_proposals128_trainval.yaml) | 128 | 全量trainval 103,288场景 | 与navtrain Proposal128及已有trainval Proposal64比较 |

训练均固定seed2，在完整模型创建前设种子，DDP运行阶段沿用`2 + global_rank`；独立重跑也保持seed2，不是新的训练seed对照。8节点×8GPU、单卡batch1、global batch64、25轮、BF16 mixed训练与FP32 val、AdamW峰值LR2e-4保持当前A28配方；DiT关闭gradient checkpointing，推理K/V缓存继续开启。训后在主节点自动恢复本组最终last.ckpt，按逐场景seed2、FP32在独立navtest上正式测试。

第三组由共享入口显式选择`run_training_full.py`，在构建Dataset前合并、去重原train/val日志，不只是修改配置中的数据量标签。学习率调度开启按实际训练Dataset长度设置；配置初值为103,288。25轮下，navtrain预计33,250次更新，trainval预计40,350次更新，实际以Dataset和训练日志为准；数据量和更新预算同时增加。trainval的18,179个中间val场景已参与训练，只作为训练子集监控，不能与navtrain的独立val直接解释为泛化差异。

三个Agent配置分别继承现有预训练A28／Proposal128。共用训测分发器显式锁定Proposal256／128，防止通用测试脚本的64默认值或额外`agent.config.proposal_num`参数造成训测数量不同。独立重跑使用`a28_proposals128_repeat`单独实验名及输出目录，不读上次Proposal128的last.ckpt；新入口固定`auto_resume=false, train_ckpt_path=null, runtime.require_resume=false`。

```bash
# 1：全量navtrain，Proposal256
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_proposal_followup_train_eval.sh 1

# 2：全量navtrain，Proposal128独立重跑，seed2
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_proposal_followup_train_eval.sh 2

# 3：全量trainval，Proposal128
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_proposal_followup_train_eval.sh 3
```

每组命令在对应DLC的8个节点各执行一次；脚本内部负责torchrun，不要再套一层torchrun。各节点必须沿用相同`DRIVOR_RUN_ID`以及DLC提供的`MASTER_ADDR`／`NODE_RANK`；默认run ID包含独立variant和PAI job ID。以后再次手工重跑同一variant时，为全部节点统一指定新的`DRIVOR_RUN_ID`，避免复用旧输出目录。三组已于2026-11-12按用户指定顺序续到现有DLC；前置训测均已完成，三组已接棒，24节点及192个训练worker核验通过。实际队列使用下方的独立快照包装命令。

已完成三组训练／测试共六次真实入口的Hydra配置核对，确认完整模型配置一致、Proposal和seed固定、第三组实际选用trainval入口及数据合并函数；当前配置与上次已完成Proposal128保存的模型配置一致，256仅改变候选数。39项候选数／时间／监督配对回归检查通过，其中包含三组新配置的训练加噪、未来预测、loss反传及推理形状检查；这些检查不产出NAVSIM分数，也未启动正式训练。证据见[训测配置核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_proposal_followup_20261112/launcher_validation.json)和[trainval合并核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_proposal_followup_20261112/trainval_scope_validation.json)。


### 三组Proposal后续验证已续接（2026-11-12）

| DLC | 已完成的前置实验 | 新实验 | run ID | 当前状态 |
| --- | --- | --- | --- | --- |
| `dlc16mhamjyg8qtw` | 每帧1个平均Register | Proposal256，全量navtrain | `gapfill_a28_proposals256_seed2_20261112_134105` | 8节点／64 worker已启动 |
| `dlc18onp57b25zc1` | 当前ViT全参数训练＋未来永久冻结 | Proposal128独立重跑，全量navtrain | `gapfill_a28_proposals128_repeat_seed2_20261112_134105` | 8节点／64 worker已启动 |
| `dlcrd7vgrx8497pl` | 双端DINOv2＋EMA patch4 | Proposal128，全量trainval | `gapfill_a28_proposals128_trainval_seed2_20261112_134105` | 8节点／64 worker已启动 |

三组都位于各DLC原队列末尾，前置的8节点退出码全部为0、正式navtest均有12,146个唯一有效场景，24节点GPU在安装前全部空闲。因此本次续接已直接放行，三组进入新训练；每组使用独立源码[快照](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_proposal_followup_20261112_134105/source_snapshot)及独立run目录，从A28指定预训练初始化开始，不恢复前置checkpoint。核对时间：2026-11-12T13:50:07.230774+08:00。

实际包装命令（已由续接守护程序在对应8节点启动，勿重复执行）：

```bash
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_proposal_followup_20261112_134105/a28_proposals256.command.sh
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_proposal_followup_20261112_134105/a28_proposals128_repeat.command.sh
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_proposal_followup_20261112_134105/a28_proposals128_trainval.command.sh
```

训练与正式测试均固定seed2，候选数分别锁定256／128／128；全量trainval组使用实际合并train/val的训练入口，最终仍在独立navtest测试。本次快照训测六次配置核对保持整套A28预训练模型／原RoPE／LoRA32／未来EMA原生4R及加速设置，256仅改变候选数；128两组模型相同。实际192个训练worker的global rank覆盖各组0…63，WORLD_SIZE=64，run ID、Proposal数、seed及数据范围均正确。

两个旧DLC的原保留进程PID及启动标识保持一致。`dlc18onp57b25zc1`的原PID1已经缓存2026-11-13 01:30的截止时间，单改磁盘deadline不会延长运行中的等待；本次只对已完成训测的原保留进程采用受守护程序控制的暂停，不读取或修改其内存，不暂停新训练。已在8节点核实原保留进程处于暂停状态、守护程序心跳正常。新实验8节点训测成功且正式navtest完整后，保留24小时，再恢复旧入口；失败时持续保留供检查。本次续接自身成功后同样保留24小时，两个旧DLC的最终回收仍沿用原入口保留机制。

[六次快照训测配置核对](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_proposal_followup_queue_20261112/launcher_validation.json) · [24节点与实际训练进程核对](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_proposal_followup_queue_20261112/queue_verification.json) · [8节点保留接棒核对](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_proposal_followup_queue_20261112/retention_validation.json) · [三条正式续接记录](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_proposal_followup_queue_20261112/registered_continuations.json)。

## 27. 全量A28：当前帧与未来帧都读原生Register（2026-11-12）

状态：`a28_current_registers`已完成25轮／33,250步及8节点正式训测，navtest为[**92.9164**][r-GF-a28_current_registers]。相对A28仅改变当前scene读出；Proposal64、未来EMA原生4R×8帧和默认单向mask保持。

| 配方 | 当前视觉送入DiT／Scorer的scene K/V | 未来每帧目标／预测读出 | 未来教师 |
| --- | --- | --- | --- |
| 当前A28主实验 | 3024个原生patch，经1024→256的neck | 4个原生Register × 1024 | DINOv3 EMA |
| 本组`a28_current_registers` | **4个原生Register，经相同1024→256的neck** | **4个原生Register × 1024** | **DINOv3 EMA** |

当前仍采用DINOv3 ViT-L、1152×672输入、Q/V LoRA32和原GridMask。图像的42×72=3024个patch与CLS／4个Register仍一起经过全部ViT层，最终归一化后只读官方`x_storage_tokens`对应的四行，不读CLS，不增加scene queries，也不做patch或Register池化。当前这4个Register同时替换DiT cross-attention和Scorer的当前scene K/V；ego仍走原来的独立编码。读出开关不引入参数，当前ViT、neck、DiT、Scorer与EMA教师的初始化参数和随机数消耗保持相同。

未来教师仍复制当前原生ViT并按现有规则EMA更新，与当前读出使用哪个token无关；未来输入仍384×384，每帧取4个原生Register，8帧32R。加噪、未来预测、H＋D8配对监督、Register投影及Scorer输入均沿用A28。Scorer对预测轨迹和预测未来Register的detach保留，当前scene K/V继续反传到当前LoRA／neck。

训练为全量navtrain 85,109场景、8节点×8GPU、单卡batch1、25轮、AdamW峰值LR2e-4、BF16 mixed及FP32 val；保留当前加速配置（DiT关闭gradient checkpointing、推理K/V缓存开启）。完整模型创建前固定seed2，运行阶段沿用`2 + global_rank`；从A28指定Action-DiT预训练权重新训练，关闭自动resume。训后主节点自动恢复本组最终checkpoint，在独立navtest上按逐场景seed2／FP32测试。动作始终4秒2Hz、8个pose。

[训练配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_current_registers.yaml) · [Agent配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_a28_current_registers.yaml) · [训后自动测试脚本](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_current_register_train_eval.sh)。

```bash
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_current_register_train_eval.sh
```

命令在同一DLC的8个节点各执行一次，脚本负责torchrun；各节点共享同一`DRIVOR_RUN_ID`以及DLC提供的`MASTER_ADDR`／`NODE_RANK`。默认run ID为`gapfill_a28_current_registers_seed2_${PAI_JOB_ID:-run1}`；再次重跑时统一指定新的run ID。共享训练分发器已解除该组原先强制`native_patches`的问题，训练及测试均锁定`native_registers, num_scene_tokens=0`，并过滤相冲突的命令行读出参数。

这组同时改变当前读出类型与上下文token数量（3024→4）；正式结果应解释为当前全量patch换成4个原生Register的整体效果，不能视为相同token预算下的类型比较。准备阶段的读出／梯度／EMA／恢复推理检查只验证代码，不产生NAVSIM分数。实际入口配置核对见[核验证据](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_current_registers_20261112/launcher_validation.json)。

59项检查已通过，包含与官方归一化原生Register逐值对照、相同seed下完整模型／教师初始化及随机数状态一致、当前LoRA／neck反传、预测轨迹与未来Register评分detach、EMA optimizer-step更新和完整checkpoint恢复推理；既有patch、scene-query、Proposal／未来时间／D2-D4监督检查也通过。已查询新组和A28基线的训练／测试四次真实Hydra入口，确认整套模型仅改变当前读出、训测配置一致、seed2和读出开关不会被冲突参数覆盖。检查记录见[验证记录](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_current_registers_20261112/validation.json)。


### 当前原生Register实验已续接至`dlcsbo8i3ld3ajoc`

| DLC | 前置任务 | 新实验 | 当前状态 |
| --- | --- | --- | --- |
| `dlcsbo8i3ld3ajoc` | A28双向隔离mask，训练已结束、正式navtest进行中 | `a28_current_registers`：全量navtrain、当前4个原生R＋未来EMA每帧4R | 8/8节点等待前置训测完成 |

新run ID为`gapfill_a28_current_registers_seed2_20261112_153105`，已位于该DLC队列末尾。等待前置8节点退出码全部为0、navtest有12,146个唯一有效场景、8节点GPU空闲后，经全节点准备屏障自动启动。新组从A28原Action-DiT预训练权重重新初始化，恢复默认`register_reads_action`单向mask、Proposal64、H＋0.5D8、未来8帧32R；与前置隔离mask组不共享checkpoint，也不继承它的mask。训练与训后自动测试均固定seed2，val／正式测试使用FP32。

实际排队使用独立[源码快照](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_current_registers_20261112_153105/source_snapshot)和[包装命令](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_current_registers_20261112_153105/a28_current_registers.command.sh)，该命令已由8节点等待程序托管。训练／测试配置在快照入口再次核对通过，与已准备的模型一致；完整注册记录、等待程序PID及原有保留进程身份均已核验。前置失败或新组失败时持续保留供检查；新组训测成功后该续接等待程序保留24小时，旧容器保留入口继续保持。

[快照训测配置核对](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_current_registers_queue_20261112/launcher_validation.json) · [8节点续接核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_current_registers_queue_20261112/queue_verification.json) · [正式排队记录](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_current_registers_queue_20261112/registered_continuation.json)。核验时间：2026-11-12T15:35:01.467349+08:00。


## 双端V-JEPA2.1与DINOv2原生Register的独立重跑（2026-11-12）

| 实验 | 首轮正式PDMS，仅供对照 | 新DLC | 提交核验状态 |
| --- | ---: | --- | --- |
| 双端V-JEPA2.1 LoRA＋EMA，未来patch池化4个/帧 | 94.0718 | `dlc4ioah7ot9km2q` | 已完成正式训测；重跑成绩见最新结果表（2026-11-14 21:41） |
| 双端DINOv2 LoRA＋EMA，未来原生4个Register/帧 | 94.0391 | `dlc5cn2mjw2jpj0g` | 已完成正式训测；重跑成绩见最新结果表（2026-11-14 21:41） |

两组各8节点×8GPU，使用全量navtrain和25轮训练。新配置分别为[gapfill_a28_vjepa21_both_ema_patch4_repeat.yaml](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_vjepa21_both_ema_patch4_repeat.yaml)和[gapfill_a28_dinov2_ema_repeat.yaml](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_dinov2_ema_repeat.yaml)，仅新增重跑名称，整套模型配置已与首轮实际保存配置逐项比较一致。继续使用预训练原Action-DiT、原RoPE、Proposal64、H＋0.5D8、当前Q/V LoRA32和未来EMA；未来的池化／原生Register同时用于加噪和监督，预测未来token继续进入Scorer。

训练和训后FP32正式navtest均固定seed2，从预训练初始化重训，不恢复首轮checkpoint。每组使用独立run ID、输出目录和源码快照；8节点等待训练及12,146场景正式测试成功后直接退出，平台保留时间0，失败时也退出。共享目录中的日志、checkpoint和测试CSV保留。这里是同seed配方重复，不是更换训练seed的统计实验。

[统一启动脚本](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_dual_ema_repeat_train_eval.sh) · [V-JEPA2.1实际DLC命令](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_dual_ema_repeat_20261112_160049/vjepa21/job.command.sh) · [DINOv2实际DLC命令](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_dual_ema_repeat_20261112_160049/dinov2/job.command.sh) · [任务登记与平台核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_dual_ema_repeat_20261112_160049/registered_jobs.json) · [训测配置核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_dual_ema_repeat_20261112_160049/wrapper_validation.json) · [完成／失败即退出的生命周期检查](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_dual_ema_repeat_20261112_160049/lifecycle_validation.json)。

登记时间：2026-11-12T16:08:39.210820+08:00。配置查询与生命周期测试没有产生NAVSIM成绩；现已完成正式测试，V-JEPA2.1重跑94.0657、DINOv2重跑93.7801，与首轮的比较见最新结果表。

新独立DLC启动核验：截至2026-11-12T16:09:42.345639+08:00，`dlc4ioah7ot9km2q`和`dlc5cn2mjw2jpj0g`均为Running，16/16节点已运行各自训测入口，torchrun配置均为world_size=64；启动日志未见报错。此状态不代表已经产生正式测试结果。[启动核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_dual_ema_repeat_20261112_160049/startup_verification.json)。


## 全量A28：双端DINOv3 S／B／H+规模消融（2026-11-13）

| 当前与未来ViT | 特征宽度 | 续接DLC | 排在已有任务之后 | 训练配置 | 核验状态 |
| --- | ---: | --- | --- | --- | --- |
| ViT-S/16 | 384 | `dlc1aktix72nfi39` | `gapfill_a28_current_patch1_seed2_20261112_203549` | [配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_dinov3_vits_ema.yaml) | 正式测试完成93.5439，8/8节点退出码0 |
| ViT-B/16 | 768 | `dlcrd7vgrx8497pl` | `gapfill_a28_proposals128_trainval_seed2_20261112_134105` | [配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_dinov3_vitb_ema.yaml) | 正式测试完成93.4319，8/8节点退出码0 |
| ViT-H+/16 | 1280 | `dlcsbo8i3ld3ajoc` | `gapfill_a28_current_patch4_seed2_20261112_204423` | [配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_dinov3_vithplus_ema.yaml) | 正式测试完成93.4925，8/8节点退出码0 |

L/16沿用现有A28基线94.0420。三组仅更换当前官方DINOv3骨干和同架构EMA未来编码器，训练预算与完整模型配置已经和A28逐项核对；当前仍读取672×1152下的3024个原生patch，Q/V LoRA rank32，基础权重冻结，未来384×384读取每帧4个归一化原生Register，8帧共32个。特征宽度384／768／1280同时用于未来加噪、监督及预测输出；`register_encoder`／`register_head`和Scorer Register投影自动适配，Scorer展平输入分别12,288／24,576／40,960维，再投影至256。轨迹保持4秒2Hz、8pose，Proposal64；H＋0.5D8轨迹L1、H＋D8配对未来监督及预测Register评分detach均沿用A28。

使用全量navtrain 85,109场景，独立val 18,179场景，8节点×8GPU、全局batch64、25轮、33,250次更新、AdamW峰值LR2e-4。原Action-DiT加载A28预训练权重，hidden256、FFN1024、30层、24×128注意力，原continuous RoPE和默认`register_reads_action` mask，沿用BF16加速训练与KV cache。训练seed2在模型创建前设置，模型训练随机流2＋rank；val及训后正式navtest使用FP32，正式测试按场景seed2。独立run ID与目录，从预训练初始化重训，不恢复前置任务checkpoint；不会继承前置的Proposal128、trainval或当前patch池化设置。

H按官方**ViT-H+/16**实现：1280宽、32层、20heads和SwiGLU；不是把L加深或伪造普通ViT-H。S/B是384／768宽、12层、6／12heads的官方GELU MLP。三组均加载LVD-1689M的官方图像预训练权重，S复用已有文件，B/H+已从ModelScope的`facebook/dinov3-vitb16-pretrain-lvd1689m`、`facebook/dinov3-vith16plus-pretrain-lvd1689m`下载。全部来源张量严格消耗；H+的`gate_proj`／`up_proj`／`down_proj`映射到官方`w1`／`w2`／`w3`，保持`SiLU(gate) × up`。未加载下游任务头。

启动命令（每个DLC的8个节点各执行一次，脚本内部负责torchrun）：

```bash
# 1：双端ViT-S＋EMA
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_dinov3_scale_train_eval.sh s

# 2：双端ViT-B＋EMA
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_dinov3_scale_train_eval.sh b

# 3：双端ViT-H+＋EMA
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_dinov3_scale_train_eval.sh h
```

这些命令已由续接程序托管，无需再手工执行。默认NNODES=8、NPROC_PER_NODE=8，使用DLC注入的MASTER_ADDR和节点编号。后续再次手工重跑时，8个节点统一设置新的`DRIVOR_RUN_ID`；权重路径可分别通过`DRIVOR_DINOV3_VITS_WEIGHTS`、`DRIVOR_DINOV3_VITB_WEIGHTS`、`DRIVOR_DINOV3_VITHPLUS_WEIGHTS`指定。包装脚本固定模型名称、LoRA32、完整当前patch读出、Proposal64和seed2；训练结束后主节点自动准备最终checkpoint并做完整navtest。

续接等待前置8节点退出码全为0、正式navtest含12,146个唯一有效场景、8节点GPU空闲，再经过全节点准备屏障启动。已核验24个等待程序，原容器保留进程身份未改变。沿用这些旧DLC的保留策略：训练或测试失败时持续保留，新组成功后续接程序保留24小时，旧保留入口保持。此前两组新独立DLC的“完成立即释放”规则仅属于它们，不改变本次三个旧DLC的策略。

30项回归检查已通过，覆盖官方几何、H+门控MLP权重顺序、原S/L路径、LoRA反传、原生Register与EMA行为。实际加载S/B/H+全部预训练权重，逐block对照checkpoint的QKV与MLP表达式，最大差值均0；当前真实672×1152和未来384×384读出、LoRA梯度、EMA更新及未来stop-grad通过。另查询了快照中7份真实Hydra入口（A28基线及三组训测），确认整套A28配方和训测一致。检查使用合成输入，只验证代码，未产生NAVSIM分数。

[真实权重及读出核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_dinov3_scale_20261113/weights_validation.json) · [训测配置核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_dinov3_scale_20261113/launcher_validation.json) · [回归检查日志](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_dinov3_scale_20261113/pytest.log) · [24节点续接核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_dinov3_scale_20261113/queue_verification.json) · [任务注册](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_dinov3_scale_20261113/registered_continuations.json) · [实际命令和源码快照](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_dinov3_scale_20261113_125109)。

后续结果比较应解释为当前视觉编码能力、未来目标空间和可训练LoRA规模共同变化；H+还改变FFN类型。使用相同数据、种子和训练预算控制配方，不等于只改变参数量。核验时间：2026-11-13T12:55:39.848142+08:00。

## 最新12项正式结果及对应A28消融（2026-11-14 21:41）

本次新增12份最终last.ckpt的正式navtest：11份全量navtrain（85,109场景、25轮／33,250次更新、18,179独立val），1份trainval（103,288场景、25轮／40,350次更新，val只监控训练子集）。12组各8节点退出码均为0，正式测试均为相同12,146个有效、唯一场景，average与逐场景均值一致；逐场景seed2、FP32、checkpoint和实际训练／测试模型配置已核对一致。测试配置关闭DiT预训练二次加载，使用各自训练后的完整checkpoint。

| 新完成：全量navtrain A28消融 | 正式navtest PDMS | Δ对A28 94.0420 | 配对95%区间 | 末轮独立val PDMS |
| --- | ---: | ---: | --- | ---: |
| Proposal256 | [**94.4870**][r-GF-a28_proposals256] | +0.4450 | [+0.0878, +0.7780] | 93.9527 |
| Proposal128，同seed独立重跑 | [**94.2674**][r-GF-a28_proposals128_repeat] | +0.2254 | [-0.1696, +0.6032] | 93.4624 |
| 当前改读4个原生Register，未来原生4R | [**92.9164**][r-GF-a28_current_registers] | -1.1256 | [-1.4980, -0.7585] | 91.7562 |
| 当前patch池化1个，未来EMA原生4R | [**92.5637**][r-GF-a28_current_patch1] | -1.4783 | [-1.9326, -1.0452] | 91.6987 |
| 当前patch池化4个，未来EMA原生4R | [**92.8907**][r-GF-a28_current_patch4] | -1.1513 | [-1.6532, -0.6744] | 91.9064 |
| 当前patch池化16个，未来EMA原生4R | [**93.2535**][r-GF-a28_current_patch16] | -0.7885 | [-1.2572, -0.3553] | 92.5822 |
| 未来原生Register逐帧平均成2个 | [**93.8798**][r-GF-a28_register_avg2] | -0.1622 | [-0.4835, +0.1557] | 92.9806 |
| Action／Register双向隔离mask | [**93.9642**][r-GF-a28_block_diagonal] | -0.0778 | [-0.3681, +0.1926] | 93.0670 |
| 双端DINOv3 ViT-S/16，当前LoRA＋未来EMA | [**93.5439**][r-GF-a28_dinov3_vits_ema] | -0.4981 | [-0.8531, -0.1476] | 92.4431 |
| 双端DINOv2 LoRA＋EMA原生4R，同seed重跑 | [**93.7801**][r-GF-a28_dinov2_ema_repeat] | -0.2619 | [-0.6857, +0.1231] | 92.5297 |
| 双端V-JEPA2.1 LoRA＋EMA patch4，同seed重跑 | [**94.0657**][r-GF-a28_vjepa21_both_ema_patch4_repeat] | +0.0237 | [-0.4399, +0.4508] | 93.1099 |

| trainval单列 | 正式navtest PDMS | Δ对同范围Proposal64 | 末轮val：训练子集监测 |
| --- | ---: | ---: | ---: |
| A28，Proposal64 | [**94.7841**][r-GF-a28_trainval] | +0.0000 | 96.8356 |
| A28，Proposal128 | [**94.7908**][r-GF-a28_proposals128_trainval] | +0.0067 | 97.3683 |

**Proposal256是当前全量navtrain的最高点估计94.4870。** 对64个A28为+0.4450，区间[+0.0878, +0.7780]；128首次94.4177、重跑94.2674，对64分别+0.3757／+0.2254，重跑区间[-0.1696, +0.6032]。128重跑相对首次为-0.1503，区间[-0.4817, +0.1715]；256相对128首次／重跑为+0.0692／+0.2195，区间分别[-0.2611, +0.3817]／[-0.0530, +0.4922]。128两次均高于64的点估计，但重跑对64的区间跨0，256对128的两项区间也跨0，目前不能建立稳定胜负；训练、val与测试的Proposal数分别一致，当前缺少对应延迟／显存实测，不能宣称收益没有成本。

**trainval增加候选数没有出现同等幅度的收益。** 128个为94.7908，对同范围64个94.7841仅+0.0067，区间[-0.2973, +0.2982]；对128个navtrain重跑94.2674为+0.5234，区间[+0.1829, +0.8670]。navtrain→trainval还同时增加数据和更新次数；两个trainval末轮val均属于训练子集，不能拿它们与navtrain独立val直接排名。

**当前视觉读出预算的1／4／16／64个patch对照已补齐。** 正式PDMS依次为92.5637／92.8907／93.2535／93.7573；当前完整3024个patch的A28为94.0420，当前原生4个Register为92.9164。64−16为+0.5038，配对95%区间[+0.1702, +0.8641]；64−4为+0.8666，区间[+0.4447, +1.3147]。在这些已训练权重上，保留更多当前patch改善了成绩；64−完整patch为-0.2847，区间[-0.5948, +0.0212]跨0，不能宣布64个等价于完整patch或有稳定下降。同为4个当前token，patch4−原生Register4仍为−0.0257、区间[-0.4737, +0.3882]，不能把3024→4的下降归因于Register类型本身。这组只压缩当前scene K/V，未来均保持EMA原生4R/帧×8帧，动作始终4秒2Hz共8pose。ViT内部仍编码完整patch，池化发生在neck／DiT与Scorer读取前；没有延迟／显存实测，暂不能量化速度收益。

**每帧未来Register数量的点估计不单调。** 4个94.0420、平均成2个93.8798、平均成1个94.0220；2−4为-0.1622、区间[-0.4835, +0.1557]，2−1为-0.1422、区间[-0.3917, +0.1364]。加噪、未来预测、监督与Scorer分别一致使用32／16／8个未来token，动作仍8pose。少量差值不证明等价，也不证明两个token比一个差的机制；DiT未来序列和Scorer投影同步改变，仍需训练重复及成本测试。

**双向隔离mask为93.9642，与默认94.0420接近。** 隔离−默认为-0.0778、区间[-0.3681, +0.1926]；双向可见为94.0517，隔离−双向为-0.0875、区间[-0.3865, +0.2036]。默认是Action不读Register、Register读Action；隔离把两个交叉块都关掉，双向则都打开。这三组仍预测未来并把预测Register送入Scorer，因此隔离组不能当成A27（Scorer不读未来）或无未来baseline，也不能单凭总分相近证明未来已学到相同程度的轨迹条件信息。

**V-JEPA2.1重跑接近首轮，DINOv2重跑有明显点估计下降。** V-JEPA2.1首次94.0718→重跑94.0657，变化-0.0061、区间[-0.3115, +0.2947]；DINOv2原生Register首次94.0391→重跑93.7801，变化-0.2590、区间[-0.6216, +0.0739]。两项重复差的测试log区间均跨0；DINOv2的点估计下降须保留，但尚未建立稳定退化。实际模型配置与各自首轮一致，首次和重跑分别保留，不取最大值代替重复结果。两组仍是同训练seed2重新训练；固定测试seed不能保证CUDA训练逐位重复，也不能在本次仅更新结果的核验中指定某个后端为分差根因。双端DINOv2 EMA的patch4 93.6368对两次原生Register分别低0.4023／0.1433，后一次的配对区间[-0.4563, +0.1798]跨0；原来的点估计方向仍保留，但幅度明显依赖选哪次训练作参照。

**双端V-JEPA2.1已有三次完整训练结果，尚未显示稳定超过A28。** 首次94.0718→第一次重跑94.0657→第二次重跑93.9822，全幅0.0896点。第三次−首次为-0.0896、区间[-0.3801, +0.2030]；第三次−A28为-0.0598、区间[-0.4988, +0.3482]，均跨0。首两次略高于A28、第三次略低，不能将微小点估计写成V-JEPA2.1必然更好。三次实际模型配置相同，均是训练seed2的重复，不是三个独立训练seed；固定测试seed也不等于严格确定性训练。

**双端DINOv3规模对照已补齐：S／B／L／H+分别为93.5439／93.4319／94.0420／93.4925。** H+−L为-0.5495，136-log配对95%区间[-0.9404, -0.1715]不跨0；S−L为−0.4981、区间[-0.8531, -0.1476]，B−L为−0.6101、区间[-1.0918, -0.1461]。H+−S为-0.0514、区间[-0.4585, +0.3434]；H+−B为+0.0606、区间[-0.3860, +0.4965]；B−S为−0.1120、区间[-0.4769, +0.2393]，这三项区间均跨0。在当前A28固定配方和25轮预算下，L的这次成绩高于S／B／H+，S／B／H+之间尚未建立稳定排名，结果不随规模单调提高。这些实验同时更换当前骨干和EMA未来教师，目标宽度384／768／1024／1280、未来预测头及Scorer投影也随之适配；H+另使用官方SwiGLU。当前完整3024个patch、Q/V LoRA32、Proposal64、LR计划及训练轮数保持一致，但不是相同计算预算。因此不能只归因于当前编码器、参数量或EMA，也不能推广为更大的视觉模型普遍更差；配对区间不包含独立训练seed方差。

统计区间按相同12,146个场景、136个navtest log做10,000次配对bootstrap（seed2）；只反映指定训练权重的测试集差异，不包含独立训练seed方差。重跑仍为训练seed2，不能当作不同训练seed的重复。
[158份正式CSV、实际训测配置及136-log配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261114/evidence.json)。

GF-a28_proposals256证据：[正式CSV][r-GF-a28_proposals256] · [实际训练配置][c-GF-a28_proposals256] · [种子协议][s-GF-a28_proposals256] · [最终权重][k-GF-a28_proposals256]。

GF-a28_proposals128_repeat证据：[正式CSV][r-GF-a28_proposals128_repeat] · [实际训练配置][c-GF-a28_proposals128_repeat] · [种子协议][s-GF-a28_proposals128_repeat] · [最终权重][k-GF-a28_proposals128_repeat]。

GF-a28_current_registers证据：[正式CSV][r-GF-a28_current_registers] · [实际训练配置][c-GF-a28_current_registers] · [种子协议][s-GF-a28_current_registers] · [最终权重][k-GF-a28_current_registers]。

GF-a28_current_patch1证据：[正式CSV][r-GF-a28_current_patch1] · [实际训练配置][c-GF-a28_current_patch1] · [种子协议][s-GF-a28_current_patch1] · [最终权重][k-GF-a28_current_patch1]。

GF-a28_current_patch4证据：[正式CSV][r-GF-a28_current_patch4] · [实际训练配置][c-GF-a28_current_patch4] · [种子协议][s-GF-a28_current_patch4] · [最终权重][k-GF-a28_current_patch4]。

GF-a28_current_patch16证据：[正式CSV][r-GF-a28_current_patch16] · [实际训练配置][c-GF-a28_current_patch16] · [种子协议][s-GF-a28_current_patch16] · [最终权重][k-GF-a28_current_patch16]。

GF-a28_register_avg2证据：[正式CSV][r-GF-a28_register_avg2] · [实际训练配置][c-GF-a28_register_avg2] · [种子协议][s-GF-a28_register_avg2] · [最终权重][k-GF-a28_register_avg2]。

GF-a28_block_diagonal证据：[正式CSV][r-GF-a28_block_diagonal] · [实际训练配置][c-GF-a28_block_diagonal] · [种子协议][s-GF-a28_block_diagonal] · [最终权重][k-GF-a28_block_diagonal]。

GF-a28_dinov3_vits_ema证据：[正式CSV][r-GF-a28_dinov3_vits_ema] · [实际训练配置][c-GF-a28_dinov3_vits_ema] · [种子协议][s-GF-a28_dinov3_vits_ema] · [最终权重][k-GF-a28_dinov3_vits_ema]。

GF-a28_dinov2_ema_repeat证据：[正式CSV][r-GF-a28_dinov2_ema_repeat] · [实际训练配置][c-GF-a28_dinov2_ema_repeat] · [种子协议][s-GF-a28_dinov2_ema_repeat] · [最终权重][k-GF-a28_dinov2_ema_repeat]。

GF-a28_vjepa21_both_ema_patch4_repeat证据：[正式CSV][r-GF-a28_vjepa21_both_ema_patch4_repeat] · [实际训练配置][c-GF-a28_vjepa21_both_ema_patch4_repeat] · [种子协议][s-GF-a28_vjepa21_both_ema_patch4_repeat] · [最终权重][k-GF-a28_vjepa21_both_ema_patch4_repeat]。

GF-a28_proposals128_trainval证据：[正式CSV][r-GF-a28_proposals128_trainval] · [实际训练配置][c-GF-a28_proposals128_trainval] · [种子协议][s-GF-a28_proposals128_trainval] · [最终权重][k-GF-a28_proposals128_trainval]。

[c-GF-a28_block_diagonal]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_block_diagonal/gapfill_a28_block_diagonal_seed2_20261110_200958/code/hydra/config.yaml
[c-GF-a28_current_patch1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_current_patch1/gapfill_a28_current_patch1_seed2_20261112_203549/code/hydra/config.yaml
[c-GF-a28_current_patch16]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_current_patch16/gapfill_a28_current_patch16_seed2_20261112_203549/code/hydra/config.yaml
[c-GF-a28_current_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_current_patch4/gapfill_a28_current_patch4_seed2_20261112_204423/code/hydra/config.yaml
[c-GF-a28_current_registers]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_current_registers/gapfill_a28_current_registers_seed2_20261112_153105/code/hydra/config.yaml
[c-GF-a28_dinov2_ema_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov2_ema_repeat/gapfill_a28_dinov2_ema_repeat_seed2_20261112_160049/code/hydra/config.yaml
[c-GF-a28_dinov3_vits_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov3_vits_ema/gapfill_a28_dinov3_vits_ema_seed2_20261113_125109/code/hydra/config.yaml
[c-GF-a28_proposals128_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_proposals128_repeat/gapfill_a28_proposals128_repeat_seed2_20261112_134105/code/hydra/config.yaml
[c-GF-a28_proposals128_trainval]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_proposals128_trainval/gapfill_a28_proposals128_trainval_seed2_20261112_134105/code/hydra/config.yaml
[c-GF-a28_proposals256]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_proposals256/gapfill_a28_proposals256_seed2_20261112_134105/code/hydra/config.yaml
[c-GF-a28_register_avg2]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_register_avg2/gapfill_a28_register_avg2_seed2_20261111_032356/code/hydra/config.yaml
[c-GF-a28_vjepa21_both_ema_patch4_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vjepa21_both_ema_patch4_repeat/gapfill_a28_vjepa21_both_ema_patch4_repeat_seed2_20261112_160049/code/hydra/config.yaml
[k-GF-a28_block_diagonal]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_block_diagonal/gapfill_a28_block_diagonal_seed2_20261110_200958/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_current_patch1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_current_patch1/gapfill_a28_current_patch1_seed2_20261112_203549/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_current_patch16]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_current_patch16/gapfill_a28_current_patch16_seed2_20261112_203549/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_current_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_current_patch4/gapfill_a28_current_patch4_seed2_20261112_204423/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_current_registers]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_current_registers/gapfill_a28_current_registers_seed2_20261112_153105/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_dinov2_ema_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov2_ema_repeat/gapfill_a28_dinov2_ema_repeat_seed2_20261112_160049/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_dinov3_vits_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov3_vits_ema/gapfill_a28_dinov3_vits_ema_seed2_20261113_125109/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_proposals128_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_proposals128_repeat/gapfill_a28_proposals128_repeat_seed2_20261112_134105/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_proposals128_trainval]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_proposals128_trainval/gapfill_a28_proposals128_trainval_seed2_20261112_134105/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_proposals256]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_proposals256/gapfill_a28_proposals256_seed2_20261112_134105/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_register_avg2]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_register_avg2/gapfill_a28_register_avg2_seed2_20261111_032356/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_vjepa21_both_ema_patch4_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vjepa21_both_ema_patch4_repeat/gapfill_a28_vjepa21_both_ema_patch4_repeat_seed2_20261112_160049/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_block_diagonal]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_block_diagonal/gapfill_a28_block_diagonal_seed2_20261110_200958/2026.11.12.16.09.14.csv
[r-GF-a28_current_patch1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_current_patch1/gapfill_a28_current_patch1_seed2_20261112_203549/2026.11.13.20.27.59.csv
[r-GF-a28_current_patch16]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_current_patch16/gapfill_a28_current_patch16_seed2_20261112_203549/2026.11.14.18.54.16.csv
[r-GF-a28_current_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_current_patch4/gapfill_a28_current_patch4_seed2_20261112_204423/2026.11.14.10.12.11.csv
[r-GF-a28_current_registers]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_current_registers/gapfill_a28_current_registers_seed2_20261112_153105/2026.11.13.13.07.34.csv
[r-GF-a28_dinov2_ema_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov2_ema_repeat/gapfill_a28_dinov2_ema_repeat_seed2_20261112_160049/2026.11.13.17.19.03.csv
[r-GF-a28_dinov3_vits_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov3_vits_ema/gapfill_a28_dinov3_vits_ema_seed2_20261113_125109/2026.11.14.14.07.37.csv
[r-GF-a28_proposals128_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_proposals128_repeat/gapfill_a28_proposals128_repeat_seed2_20261112_134105/2026.11.13.21.59.26.csv
[r-GF-a28_proposals128_trainval]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_proposals128_trainval/gapfill_a28_proposals128_trainval_seed2_20261112_134105/2026.11.14.03.08.59.csv
[r-GF-a28_proposals256]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_proposals256/gapfill_a28_proposals256_seed2_20261112_134105/2026.11.14.13.42.44.csv
[r-GF-a28_register_avg2]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_register_avg2/gapfill_a28_register_avg2_seed2_20261111_032356/2026.11.12.23.28.25.csv
[r-GF-a28_vjepa21_both_ema_patch4_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa21_both_ema_patch4_repeat/gapfill_a28_vjepa21_both_ema_patch4_repeat_seed2_20261112_160049/2026.11.13.18.04.05.csv
[s-GF-a28_block_diagonal]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_block_diagonal/gapfill_a28_block_diagonal_seed2_20261110_200958/seed_protocol.json
[s-GF-a28_current_patch1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_current_patch1/gapfill_a28_current_patch1_seed2_20261112_203549/seed_protocol.json
[s-GF-a28_current_patch16]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_current_patch16/gapfill_a28_current_patch16_seed2_20261112_203549/seed_protocol.json
[s-GF-a28_current_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_current_patch4/gapfill_a28_current_patch4_seed2_20261112_204423/seed_protocol.json
[s-GF-a28_current_registers]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_current_registers/gapfill_a28_current_registers_seed2_20261112_153105/seed_protocol.json
[s-GF-a28_dinov2_ema_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov2_ema_repeat/gapfill_a28_dinov2_ema_repeat_seed2_20261112_160049/seed_protocol.json
[s-GF-a28_dinov3_vits_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov3_vits_ema/gapfill_a28_dinov3_vits_ema_seed2_20261113_125109/seed_protocol.json
[s-GF-a28_proposals128_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_proposals128_repeat/gapfill_a28_proposals128_repeat_seed2_20261112_134105/seed_protocol.json
[s-GF-a28_proposals128_trainval]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_proposals128_trainval/gapfill_a28_proposals128_trainval_seed2_20261112_134105/seed_protocol.json
[s-GF-a28_proposals256]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_proposals256/gapfill_a28_proposals256_seed2_20261112_134105/seed_protocol.json
[s-GF-a28_register_avg2]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_register_avg2/gapfill_a28_register_avg2_seed2_20261111_032356/seed_protocol.json
[s-GF-a28_vjepa21_both_ema_patch4_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa21_both_ema_patch4_repeat/gapfill_a28_vjepa21_both_ema_patch4_repeat_seed2_20261112_160049/seed_protocol.json

## 双端V-JEPA2.1 ViT-L：第三次训练／第二次重跑（2026-11-15 00:59）

本组第三次训练已完成25轮及最终last.ckpt正式测试，PDMS为[**93.9822**][r-GF-a28_vjepa21_both_ema_patch4_repeat2]；首轮94.0718、第一次重跑94.0657继续保留，三次比较见本次新增最终权重结果节。

全量navtrain 85,109场景、25轮／33,250次更新、8节点×8GPU；预训练原Action-DiT＋原continuous RoPE、Proposal64、H＋0.5D8、当前V-JEPA2.1 ViT-L Q/V LoRA32、未来同型号EMA（0.999）、未来384×384原生patch空间2×2池化4个/帧，8帧共32个未来token且输入Scorer。未来仍沿用A28联合去噪及vMSE loss；本次未切换为无噪声的直接L1特征预测。

沿用第一次重跑的同一源码快照与模型配置，3,680份文件哈希已核验；独立run ID为`gapfill_a28_vjepa21_both_ema_patch4_repeat2_seed2_20261115_005632`，从预训练初始化训练，不恢复任何前次checkpoint。训练seed2，val及正式navtest为FP32，正式测试按场景固定seed2。训练与完整12,146场景正式测试结束后直接退出释放，保留时间0；CPFS保存日志、权重及测试结果。

[实际沿用配置](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_dual_ema_repeat_20261112_160049/source_snapshot/DrivoR/navsim/planning/script/config/training/gapfill_a28_vjepa21_both_ema_patch4_repeat.yaml) · [实际启动命令](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vjepa21_both_ema_repeat2_20261115_005632/vjepa21/job.command.sh) · [训测配置核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vjepa21_both_ema_repeat2_20261115_005632/wrapper_validation.json) · [源码快照核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vjepa21_both_ema_repeat2_20261115_005632/snapshot_reuse_validation.json) · [任务登记](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vjepa21_both_ema_repeat2_20261115_005632/registered_jobs.json) · [节点进度](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vjepa21_both_ema_repeat2_20261115_005632/vjepa21/node_state)。


## A28生成／Query直接对齐三组消融（2026-11-15，已提交／续接）

三组都继承**当前加速复现版A28**：全量navtrain 85,109场景，独立18,179场景val；原预训练Action-DiT（hidden256、FFN1024、30层、24头、head_dim128），原continuous RoPE，Action在前、Register在后。当前DINOv3 ViT-L用Q/V LoRA32，未来同型号ViT用EMA0.999，未来目标仍为每帧4个原生Register；动作始终4秒2Hz／8个pose，未来8帧／32个Register。Proposal64、H＋0.5D8、未来loss_weight1.0、Scorer读取预测Register并detach两种预测，均继承A28。

| 组别 | Action输入与预测 | Register输入与预测 | Action监督 | 未来监督 | 最终测试DiT前向次数 |
| --- | --- | --- | --- | --- | --- |
| A28对照 | 加噪轨迹，flow去噪 | 加噪未来特征，flow去噪 | human L1＋0.5D8 L1 | 原vMSE | 10 |
| 1：`a28_register_query_l1` | 保留A28 flow | 可学习query直接预测 | 保留A28 | 干净教师特征L1，无sigma分母／时间权重 | 10，仅Action做Euler更新 |
| 2：`a28_action_query_l1` | 可学习query直接预测 | 保留A28 flow | human L1＋0.5D8 L1 | 保留原vMSE | 10，仅Register做Euler更新 |
| 3：`a28_both_query_l1` | 可学习query直接预测 | 可学习query直接预测 | human L1＋0.5D8 L1 | 干净教师特征L1，无sigma分母／时间权重 | 1 |

**这里的“对齐”包含取消该分支的加噪输入和去噪采样，并非只换loss。** A28的Action本来就以预测干净轨迹的物理坐标L1进行监督，只是仍采用噪声输入与10步flow采样；第2、3组修改的是Action输入和生成路径。Register的直接对齐则同时把原vMSE改为`x_l1`。

对齐分支以可学习query替代输入编码器：Action query为`[64,8,256]`，未来query为`[64,32,256]`，每个候选都有独立query，保留原输出head与未来time/slot embedding。未来第`4*f+q`个输出对齐教师的第f帧第q个原生Register。H与各D8 GT仍按A28的轨迹距离各自选最近候选，同一个候选索引用于该GT的未来特征监督；不把query行号硬绑定到某条D8 GT。

训练和测试都只向对齐分支提供query，GT轨迹与教师特征仅作为监督目标；该分支的adaLN噪声时间固定为0。仍做flow的分支保持随机训练时间和原10步推理时间表。混合实验每步重新使用同一组query，Euler仅更新flow分支；因此“10次前向”不代表query分支也在去噪。原mask继续是Action看不见Register、Register可以看Action，未来query仍可通过该通路读取对应候选的动作上下文。

为使比较可控，先完成整个A28模型与Scorer的初始化，再用独立、由训练seed派生的随机流初始化query；不改变全局初始化随机状态。三组共享参数与query初值相同，不活跃的query和被绕过的输入编码器冻结，避免DDP未使用参数。固定seed不要求三种训练路径消耗完全相同的噪声随机数。

训练配置：

- [实验1：Action生成＋Register对齐](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_register_query_l1.yaml)
- [实验2：Action对齐＋Register生成](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_action_query_l1.yaml)
- [实验3：两端对齐](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_both_query_l1.yaml)

启动命令（8节点×8GPU的DLC中每节点执行一次；脚本已包含训练后的正式navtest）：

```bash
# 1. Action按A28生成，Register用query直接L1对齐
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_generation_alignment_train_eval.sh 1

# 2. Register按A28生成，Action用query直接L1对齐
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_generation_alignment_train_eval.sh 2

# 3. Action和Register都用query直接L1对齐
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_generation_alignment_train_eval.sh 3
```

训练seed2、25轮、33,250次更新、global batch64、AdamW与原warmup/cosine设置；继续使用BF16训练和现有SDPA/KV缓存加速，val及正式navtest为FP32，正式测试沿用逐场景seed2。启动脚本锁定分支模式、loss、Proposal64和H＋0.5D8，并将相关模型参数同时传给训练和最终测试；checkpoint还保存分支模式，不匹配的配置即使使用非严格加载也会明确报错。独立重跑时应另设唯一`DRIVOR_RUN_ID`，从A28预训练初始化开始，不恢复已训练checkpoint。

已通过115项相关行为／回归测试及6次真实Hydra训测配置查询，包含梯度、EMA、缓存加速、仅flow分支Euler更新和checkpoint模式一致性检查；尚未测量本三组的NAVSIM性能。当前第1组已创建新DLC，第2、3组已续接到指定DLC；均尚无正式测试结果。验证记录见[核验记录](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_generation_alignment_20261115/validation.json)。

## A28生成／Query直接对齐：已提交与续接（2026-11-15 02:31）

| 实验 | 执行位置 | 启动条件／状态 | 实际配置 |
| --- | --- | --- | --- |
| 1：Action生成＋Register query L1对齐 | 新DLC `dlcs5s8p794zl6wr` | 已完成25轮＋最终正式测试，PDMS 93.8044 | [配置](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_generation_alignment_20261115_022607/source_snapshot/DrivoR/navsim/planning/script/config/training/gapfill_a28_register_query_l1.yaml) |
| 2：Action query L1对齐＋Register生成 | `dlc16mhamjyg8qtw` | 已完成25轮＋最终正式测试，PDMS 93.8881 | [配置](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_generation_alignment_20261115_022607/source_snapshot/DrivoR/navsim/planning/script/config/training/gapfill_a28_action_query_l1.yaml) |
| 3：Action／Register均query L1对齐 | `dlcsbo8i3ld3ajoc` | 已完成25轮＋最终正式测试，PDMS 93.8164 | [配置](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_generation_alignment_20261115_022607/source_snapshot/DrivoR/navsim/planning/script/config/training/gapfill_a28_both_query_l1.yaml) |

全量navtrain 85,109场景，25轮／33,250次更新，8节点×8GPU、Proposal64、H＋0.5D8；预训练原Action-DiT、原continuous RoPE、当前DINOv3 ViT-L Q/V LoRA32与未来EMA原生4R×8帧。三组均训练seed2，val和正式navtest为FP32，正式测试逐场景seed2；Scorer继续读取并detach轨迹及预测Register。

对齐分支不接收GT或教师特征作为输入，使用可学习query、固定噪声时间0，训练和测试均不加噪或做Euler更新；未来对齐使用干净特征L1。另一个生成分支沿用A28加噪和10步flow；两端对齐只执行一次DiT前向。初始化为原预训练Action-DiT，从头训练，不恢复已训练A28 checkpoint。

三个实验共享本次独立源码快照，共3,710份文件已核验，冻结版本与此前115项通过测试的实现一致；冻结脚本的6次真实Hydra训测配置查询均通过，恶意覆盖seed、Proposal及分支模式也不会改变锁定配方。续接要求前驱8节点全部成功结束且12,146场景正式CSV完整有效，已有训练和原保留进程不变。新独立任务训测结束直接释放；两个续接容器沿用24小时保留及出错保留以便检查的安排。三组最终正式PDMS为93.8044／93.8881／93.8164；相对A28及组间配对区间均跨0。

[新任务登记](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_generation_alignment_20261115_022607/registered_jobs.json) · [续接登记](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_generation_alignment_20261115_022607/registered_continuations.json) · [16节点续接核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_generation_alignment_20261115_022607/queue_verification.json) · [冻结训测配置核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_generation_alignment_20261115_022607/wrapper_validation.json) · [源码快照核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_generation_alignment_20261115_022607/snapshot_validation.json)。

## 当前patch64与双端DINOv3 ViT-B：新正式结果（2026-11-15 11:21）

本次新增两份全量navtrain正式结果：85,109训练场景、18,179独立val场景、8节点×8GPU、25轮／33,250次更新，使用最终last.ckpt。两组各8节点退出码均为0；正式navtest均为相同12,146个有效、唯一场景，average与逐场景均值一致。实际模型配置核对：patch64相对A28只增加当前8×8池化；ViT-B只更换DINOv3型号和官方权重路径，派生维度按该骨干适配。训练seed2、逐场景测试seed2／FP32及训测模型配置一致，测试配置禁用DiT预训练二次加载。

| 新完成：全量navtrain A28消融 | 正式navtest PDMS | Δ对A28 94.0420 | 配对95%区间 | 末轮独立val PDMS |
| --- | ---: | ---: | --- | ---: |
| 当前DINOv3 ViT-L原生patch池化64个，未来EMA原生4R | [**93.7573**][r-GF-a28_current_patch64] | -0.2847 | [-0.5948, +0.0212] | 92.8419 |
| 双端DINOv3 ViT-B/16，当前LoRA＋未来EMA原生4R | [**93.4319**][r-GF-a28_dinov3_vitb_ema] | -0.6101 | [-1.0918, -0.1461] | 92.7290 |

**当前视觉读出预算的1／4／16／64个patch对照已补齐。** 正式PDMS依次为92.5637／92.8907／93.2535／93.7573；当前完整3024个patch的A28为94.0420，当前原生4个Register为92.9164。64−16为+0.5038，配对95%区间[+0.1702, +0.8641]；64−4为+0.8666，区间[+0.4447, +1.3147]。在这些已训练权重上，保留更多当前patch改善了成绩；64−完整patch为-0.2847，区间[-0.5948, +0.0212]跨0，不能宣布64个等价于完整patch或有稳定下降。同为4个当前token，patch4−原生Register4仍为−0.0257、区间[-0.4737, +0.3882]，不能把3024→4的下降归因于Register类型本身。这组只压缩当前scene K/V，未来均保持EMA原生4R/帧×8帧，动作始终4秒2Hz共8pose。ViT内部仍编码完整patch，池化发生在neck／DiT与Scorer读取前；没有延迟／显存实测，暂不能量化速度收益。

**双端DINOv3规模对照已补齐：S／B／L／H+分别为93.5439／93.4319／94.0420／93.4925。** H+−L为-0.5495，136-log配对95%区间[-0.9404, -0.1715]不跨0；S−L为−0.4981、区间[-0.8531, -0.1476]，B−L为−0.6101、区间[-1.0918, -0.1461]。H+−S为-0.0514、区间[-0.4585, +0.3434]；H+−B为+0.0606、区间[-0.3860, +0.4965]；B−S为−0.1120、区间[-0.4769, +0.2393]，这三项区间均跨0。在当前A28固定配方和25轮预算下，L的这次成绩高于S／B／H+，S／B／H+之间尚未建立稳定排名，结果不随规模单调提高。这些实验同时更换当前骨干和EMA未来教师，目标宽度384／768／1024／1280、未来预测头及Scorer投影也随之适配；H+另使用官方SwiGLU。当前完整3024个patch、Q/V LoRA32、Proposal64、LR计划及训练轮数保持一致，但不是相同计算预算。因此不能只归因于当前编码器、参数量或EMA，也不能推广为更大的视觉模型普遍更差；配对区间不包含独立训练seed方差。

| 新结果证据 | 正式测试 | 实际训练配置／最终权重 |
| --- | --- | --- |
| GF-a28_current_patch64 | [CSV][r-GF-a28_current_patch64] · [种子协议][s-GF-a28_current_patch64] | [配置][c-GF-a28_current_patch64] · [last.ckpt][k-GF-a28_current_patch64] |
| GF-a28_dinov3_vitb_ema | [CSV][r-GF-a28_dinov3_vitb_ema] · [种子协议][s-GF-a28_dinov3_vitb_ema] | [配置][c-GF-a28_dinov3_vitb_ema] · [last.ckpt][k-GF-a28_dinov3_vitb_ema] |

[160份正式CSV、实际训测配置与136-log配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261115/evidence.json)。统计按136个navtest log、10,000次配对bootstrap（seed2）计算；区间只覆盖指定checkpoint的测试集差异，不包含独立训练seed方差。半量及trainval本次没有新增正式结果。

[c-GF-a28_current_patch64]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_current_patch64/gapfill_a28_current_patch64_seed2_20261112_203549/code/hydra/config.yaml
[c-GF-a28_dinov3_vitb_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov3_vitb_ema/gapfill_a28_dinov3_vitb_ema_seed2_20261113_125109/code/hydra/config.yaml
[k-GF-a28_current_patch64]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_current_patch64/gapfill_a28_current_patch64_seed2_20261112_203549/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_dinov3_vitb_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov3_vitb_ema/gapfill_a28_dinov3_vitb_ema_seed2_20261113_125109/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_current_patch64]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_current_patch64/gapfill_a28_current_patch64_seed2_20261112_203549/2026.11.15.10.40.35.csv
[r-GF-a28_dinov3_vitb_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov3_vitb_ema/gapfill_a28_dinov3_vitb_ema_seed2_20261113_125109/2026.11.14.21.50.29.csv
[s-GF-a28_current_patch64]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_current_patch64/gapfill_a28_current_patch64_seed2_20261112_203549/seed_protocol.json
[s-GF-a28_dinov3_vitb_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov3_vitb_ema/gapfill_a28_dinov3_vitb_ema_seed2_20261113_125109/seed_protocol.json

## 全量A28：当前与未来均永久冻结Wan2.2 VAE（2026-11-15 14:13）


本组双端冻结VAE已完成25轮及最终last.ckpt正式测试，PDMS为[**81.4411**][r-GF-a28_vae_both_frozen_patch4]，末轮独立val为77.9322；与仅未来VAE的对照见本次新增结果节。


两端均加载与既有未来VAE组一致的官方Wan2.2-TI2V-5B VAE权重，永久冻结，不创建LoRA，也不做EMA。当前帧保持672×1152，取独立单帧的确定性scaled posterior mean，得到42×72网格、3024个48维latent token，经可训练Linear(48,256)送入DiT和Scorer。当前端沿用A28的GridMask；先还原共享特征加载器的ImageNet归一化，再转为Wan的[-1,1]像素。未来端保持384×384，每帧原生latent空间2×2池化得到4个48维token，8帧共32个；加噪输入、预测头、未来loss及Scorer均使用该表示。每帧独立编码，不采样posterior，不压缩时间。


其余沿用当前A28：全量navtrain85,109场景，独立val18,179场景，8节点×8GPU、25轮／33,250次更新，Proposal64，4秒2Hz共8pose，H＋0.5D8轨迹L1及H＋D8配对未来监督；原Action-DiT预训练、原continuous RoPE、默认Register读Action的单向mask，生成分支仍为原加噪和10步flow。当前投影层、DiT、Scorer正常训练；Scorer输入轨迹及预测未来token继续detach。训练seed2在模型创建前设置，val及训后正式navtest使用FP32，navtest逐场景seed2；从预训练初始化重新训练，不恢复已训A28权重。


直接对照为“当前DINOv3 ViT-L LoRA＋冻结未来Wan VAE patch4” **93.7713**；主A28为94.0420。这组还没有正式PDMS，不能判断换成双端VAE后的收益。官方VAE当前和未来接口实测通过，新增7项与既有31项检查通过，覆盖冻结、投影反传、Scorer detach、无EMA以及完整checkpoint恢复。权重接口检查使用合成像素，只验证shape与梯度，没有生成NAVSIM成绩。冻结源码共3,716份文件，包含外部Wan VAE源文件；真实Hydra训测配置一致性查询通过。


启动命令（8节点中每节点启动一次）：


```bash

bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_vae_both_frozen_train_eval.sh

```


[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_vae_both_frozen_patch4.yaml) · [DLC实际冻结配置](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vae_both_frozen_20261115_140743/source_snapshot/DrivoR/navsim/planning/script/config/training/gapfill_a28_vae_both_frozen_patch4.yaml) · [任务登记](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vae_both_frozen_20261115_140743/registered_jobs.json) · [训测配置核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vae_both_frozen_20261115_140743/wrapper_validation.json) · [官方权重接口核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vae_both_frozen_20261115_140743/real_weight_validation.json)。新任务训练和正式测试结束直接释放，无额外保留；日志、checkpoint及结果留在共享目录。

## 每帧1个Register、共8个未来token：独立重跑（2026-11-15 15:34）


每帧1个Register重跑已完成25轮及最终正式测试，PDMS为[**93.9654**][r-GF-a28_register_avg1_repeat]；首次94.0220继续保留，重跑−首次为−0.0566。


复用首轮冻结训练源码及同一D8数据根目录，未修改训练实现；真实Hydra查询确认完整模型和Trainer参数与首轮一致，仅输出目录使用新run ID。当前仍为DINOv3 ViT-L Q/V LoRA32，未来为同型号EMA原生Register，每帧将4个归一化Register求平均成1个，8帧共8个、每个1024维；未来加噪、预测、监督和Scorer都使用这8个。预测轨迹及预测Register送Scorer时继续detach。


全量navtrain85,109场景、独立val18,179场景，8节点×8GPU、25轮／33,250次更新、Proposal64；原Action-DiT预训练、原continuous RoPE、默认单向mask、H＋0.5D8轨迹L1及H＋D8未来监督。训练seed2，val和正式navtest使用FP32，正式测试逐场景seed2；从预训练初始化重新训练，不恢复首轮或A28已训练checkpoint。训练后自动测试，结束后直接释放，无额外保留。


这是相同训练seed2的再次训练，不能视为跨训练seed重复，也不保证CUDA训练逐位一致。本组最终正式CSV已完整覆盖12,146场景，成绩与首次分别保留。


[首轮同版本配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_register_pool_count_20261111_032356/source_snapshot/DrivoR/navsim/planning/script/config/training/gapfill_a28_register_avg1.yaml) · [本次启动脚本](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_register_avg1_repeat_20261115_152746/register_avg1/experiment.command.sh) · [任务登记](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_register_avg1_repeat_20261115_152746/registered_jobs.json) · [训测与首轮配置核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_register_avg1_repeat_20261115_152746/wrapper_validation.json) · [首轮冻结源码核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_register_avg1_repeat_20261115_152746/snapshot_validation.json)。

## A28：H＋D16／D32轨迹与配对未来监督（2026-11-16 03:07）


两组为独立新DLC，全量navtrain85,109场景，独立val18,179场景，8节点×8GPU，25轮／33,250次更新。原Action-DiT预训练初始化、原continuous RoPE、当前DINOv3 ViT-L Q/V LoRA32、未来同型号EMA原生Register、Proposal64；保持动作4秒2Hz共8pose，未来8帧×4个Register共32个预测token。训练seed2，val与navtest为FP32，正式navtest逐场景seed2。各组训完自动测试，结束直接释放。


| 实验 | Diverse监督上限 | human加Diverse未来监督上限 | DLC | 状态 | 配置 |
| --- | ---: | ---: | --- | --- | --- |
| H＋0.5D16 | 16 | 17 | `dlcrzb2mjb8uazqk` | 运行中；尚无正式PDMS | [配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_diverse16.yaml) |
| H＋0.5D32 | 32 | 33 | `dlct39g5nza48zj9` | 运行中；尚无正式PDMS | [配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_diverse32.yaml) |

按原D2／D4／D8口径，同时扩展Diverse轨迹L1与对应未来监督，human保持。Diverse轨迹loss继续按有效条数平均后乘0.5；未来loss仍按有效GT／帧平均，因此human在未来平均项中的相对占比随有效Diverse数改变。不是只增加未来目标而保留D8轨迹loss。


0～7号槽位复用旧D8生成视频；8～31号槽位使用新增24条视频，保留全局槽位编号。D16使用新目录的8～15号槽位，这些视频的生成源是D32；读取时按槽位校验D16与D32的轨迹、候选ID、标签和41帧世界坐标运动一致。旧D8历史3帧补充场景的软链接合并来源也已检查。每组独立mixed_v2 RGB缓存，缺失有效视频或配对错误会报错，padding始终屏蔽。

两组轨迹源均检查全部103,288个train／val场景的完成标记；新视频512个生成进程全部COMPLETE，共2,276,786个新视频，383个场景没有有效新增轨迹。16／32是上限，不能把不足的场景补成重复监督；新增槽位8～15也可能有空位，而16号以后的槽位仍有效，因此必须保留原始slot mask，不能按生成视频数打包或重编号。

新增候选来自expanded_pool，D8是保留前缀，D16是D32前16槽位。该对照检验增加这批真实生成轨迹及未来后的总体效果；监督数量、增量候选的内容分布及未来loss中human相对占比共同变化。完成后应与D2／D4／D8并列，不能只由数量解释结果。


数据加载使用每GPU2个worker、prefetch1，控制D32每样本108MiB未来RGB的驻留量；batch、优化器、LR、教师chunk32、加速KV缓存均保持A28。60项相关测试及真实旧／新／稀疏／完整32条／history3视频读取检查通过，真实Hydra的四次训测查询确认模型配置一致。源码冻结3,726份文件；这些检查没有产生NAVSIM成绩。

启动命令（DLC内每节点执行一次；本次已提交）：

```bash
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_diverse16_32_train_eval.sh 16
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_diverse16_32_train_eval.sh 32
```

[任务登记](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_diverse16_32_20261116/registered_jobs.json) · [数据覆盖](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_diverse16_32_20261116/data_inventory_validation.json) · [真实视频读取](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_diverse16_32_20261116/real_reader_validation.json) · [训测配置校验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_diverse16_32_20261116/wrapper_validation.json)。

## 双端DINOv3 ViT-H+：新正式结果（2026-11-16 04:55）

新增H+已完成全量navtrain85,109场景、25轮／33,250次更新，独立val18,179场景；8节点退出码均为0。正式navtest为与既有实验相同的12,146个有效、唯一场景，使用最终last.ckpt、逐场景seed2／FP32，average与逐场景均值一致。实际训测Agent及模型配置一致，测试仅禁用DiT预训练重复加载；相对A28只更换DINOv3型号与官方预训练权重路径，派生维度由H+骨干适配。

| 双端DINOv3：全量navtrain，当前LoRA＋未来EMA原生Register | 正式navtest PDMS | Δ对A28 ViT-L | 末轮独立val |
| --- | ---: | ---: | ---: |
| ViT-S/16 | [**93.5439**][r-GF-a28_dinov3_vits_ema] | -0.4981 | 92.4431 |
| ViT-B/16 | [**93.4319**][r-GF-a28_dinov3_vitb_ema] | -0.6101 | 92.7290 |
| ViT-L/16：A28 | [**94.0420**][r-GF-a28_repeat] | +0.0000 | 93.0495 |
| ViT-H+/16 | [**93.4925**][r-GF-a28_dinov3_vithplus_ema] | -0.5495 | 92.9667 |

**双端DINOv3规模对照已补齐：S／B／L／H+分别为93.5439／93.4319／94.0420／93.4925。** H+−L为-0.5495，136-log配对95%区间[-0.9404, -0.1715]不跨0；S−L为−0.4981、区间[-0.8531, -0.1476]，B−L为−0.6101、区间[-1.0918, -0.1461]。H+−S为-0.0514、区间[-0.4585, +0.3434]；H+−B为+0.0606、区间[-0.3860, +0.4965]；B−S为−0.1120、区间[-0.4769, +0.2393]，这三项区间均跨0。在当前A28固定配方和25轮预算下，L的这次成绩高于S／B／H+，S／B／H+之间尚未建立稳定排名，结果不随规模单调提高。这些实验同时更换当前骨干和EMA未来教师，目标宽度384／768／1024／1280、未来预测头及Scorer投影也随之适配；H+另使用官方SwiGLU。当前完整3024个patch、Q/V LoRA32、Proposal64、LR计划及训练轮数保持一致，但不是相同计算预算。因此不能只归因于当前编码器、参数量或EMA，也不能推广为更大的视觉模型普遍更差；配对区间不包含独立训练seed方差。

H+相对L的分项变化：TTC -1.1032点，NC −0.3211、DAC −0.2058；EP +0.1823、DDC +0.2099，Comfort不变。总分下降伴随TTC与碰撞／可行驶区域合规降低，并非各分项全面下降；这些分项尚不能定位到当前编码器或未来目标的单独作用。

[H+正式CSV][r-GF-a28_dinov3_vithplus_ema] · [实际训练配置][c-GF-a28_dinov3_vithplus_ema] · [最终权重][k-GF-a28_dinov3_vithplus_ema] · [测试种子协议][s-GF-a28_dinov3_vithplus_ema]。[161份正式结果、配置与136-log配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261116/evidence.json)。bootstrap按136个log、10,000次配对重采样、seed2计算。半量及trainval本次无新增正式结果。

[c-GF-a28_dinov3_vithplus_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov3_vithplus_ema/gapfill_a28_dinov3_vithplus_ema_seed2_20261113_125109/code/hydra/config.yaml
[k-GF-a28_dinov3_vithplus_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov3_vithplus_ema/gapfill_a28_dinov3_vithplus_ema_seed2_20261113_125109/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_dinov3_vithplus_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov3_vithplus_ema/gapfill_a28_dinov3_vithplus_ema_seed2_20261113_125109/2026.11.15.17.41.54.csv
[s-GF-a28_dinov3_vithplus_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov3_vithplus_ema/gapfill_a28_dinov3_vithplus_ema_seed2_20261113_125109/seed_protocol.json

<!-- A28_LOCAL_MULTI_SEED_20261116_BEGIN -->
## A28：固定同一checkpoint的多测试种子补测（2026-11-16）

两组均补测seed0／1／3／4，seed2沿用原正式结果；全量navtrain训练、同一checkpoint，12146个真实navtest场景、FP32、逐场景固定随机种子。冻结未来ViT组只测最新重跑checkpoint。此次新增8次测试、0次训练，不计入独立训练实验数量。

| 固定checkpoint | seed0 | seed1 | seed2原结果 | seed3 | seed4 | 5种子均值±样本标准差 | 最低～最高 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 每帧1个Register、总共8个；当前LoRA＋未来EMA（首次checkpoint） | 94.1305 | 94.1169 | 94.0220 | 94.0798 | 93.9961 | 94.0691±0.0586 | 93.9961～94.1305 |
| 当前LoRA＋独立永久冻结未来DINOv3；每帧4个、总共32个（最新重跑checkpoint） | 93.8771 | 93.8586 | 93.9632 | 93.8646 | 93.9116 | 93.8950±0.0433 | 93.8586～93.9632 |

**解释范围。** 这里测的是固定权重对测试噪声的敏感性，不是训练种子消融。两次冻结未来ViT训练的原正式结果94.1366／93.9632都用seed2；因此此次换测试种子的波动不能直接证明原来的0.1734点差距来自未固定测试种子。表中两行的未来token数量和教师更新方式均不同，也不能当作只改一个变量的优劣对照。

本机使用各自原训练源码快照和同版本环境，只移动输入文件路径并调整GPU／CPU工作进程数。两份checkpoint各抽8个真实场景做seed2复核，预测轨迹与旧预测逐位一致，分项指标差异不超过1e-12。

证据：[逐种子成绩及CSV路径](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_multiseed_eval_20261116/results.json)；[seed2复核](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_multiseed_eval_20261116/reproduction_validation.json)；[配置与checkpoint](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_multiseed_eval_20261116/manifest.json)。
<!-- A28_LOCAL_MULTI_SEED_20261116_END -->

## 单human轨迹＋单human未来，未来不进Scorer（2026-11-16）

已提交独立8机×8卡DLC `dlc1prl9fvraf9tj`，提交核验状态 `Queuing`。继承A29/A28预训练ActionDiT和连续RoPE，关闭D8轨迹；human物理X-L1匹配同一候选的human未来register vMSE，未来只作辅助监督，Scorer只读轨迹及当前条件。全量navtrain 85,109场景、25轮、seed=2、BF16训练；自动进行12,146场景seed=2/FP32 navtest。尚无正式成绩。

Run ID：`gapfill_a28_single_human_future_aux_seed2_20261116_170131`。配置：[agent](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_a28_single_human_future_aux.yaml)；提交与验证：[记录](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_single_human_future_aux_20261116_170131/README.md)。训练／测试结束后释放新任务资源。

<!-- A28_QUARTER_NAVTRAIN_20261116_BEGIN -->
### A28：新增1/4 navtrain对照（2026-11-16 17:13）

11月16日启动64卡DLC **`dlckzbrbfoxt2z2v`**；现已完成25轮和完整正式navtest。2026-11-23更新：原FP32成绩**91.2330**，同最终权重BF16＋Flash／2步为**91.2172**，见[BF16数据量消融](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/PAPER_TABLE_ORDER_BF16_FLASH_2STEP_RESULTS_20261117.md)。该节更新成绩，历史快照的训练总数不据此整体重算。运行标识：`gapfill_quarter_a28_seed2_20261116_165844`。

| 相同当前代码的预训练A28／原RoPE | 训练场景 | 独立val | 25轮优化器更新数 | seed2／FP32 navtest PDMS |
| --- | ---: | ---: | ---: | ---: |
| 1/4 navtrain | **21,278** | 18,179 | **8,325** | [**91.2330**](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_quarter_a28/gapfill_quarter_a28_seed2_20261116_165844/2026.11.17.03.55.37.csv) |
| 1/2 navtrain复现 | 42,555 | 18,179 | 16,625 | **93.2537** |
| 全量navtrain再次复现 | 85,109 | 18,179 | 33,250 | **94.0420** |

1/4集合由既有半量集合再次进行各log内的时间交替抽样，严格包含于半量集合，保留全部978个训练log；同一log内每隔4个原始训练场景取一个，log边界按原半量抽样的确定性配额取整。原始训练／验证log列表、数据加载几何及18,179个val场景均保持一致。[划分核验](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_quarter/validation.json)。

模型直接使用半量／全量复现的同一个预训练原Action-DiT agent：当前DINOv3 ViT-L Q/V LoRA32、未来EMA0.999原生4个Register/帧×8帧、H＋0.5D8轨迹L1及H＋D8未来监督、Scorer读取预测Register、Proposal64、原continuous RoPE、BF16加速训练。轨迹仍为4秒2Hz、8个pose。训练为8节点×8GPU、每卡batch1、梯度累积1、global batch64、25轮；scheduler实际场景数21,278，warmup832步，总更新8,325步。初始化seed2在模型创建之前设置；后续训练随机流沿用2＋rank。独立val与训练后正式navtest均用FP32，最终navtest按逐场景seed2评测完整12,146场景。

这是相同epoch配方的数据规模对照；数据量、优化器步数、EMA更新次数和LR日程长度一起改变，不能据此分离纯数据效应。trainval继续在原有单独表中比较，避免把训练子集val作为独立验证。

[训练配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_quarter_a28.yaml) · [训练后自动测试脚本](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_quarter_train_eval.sh) · [冻结代码与提交记录](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_navtrain_quarter_20261116_165844/prepared.json) · [真实启动入口三次配置核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_navtrain_quarter_20261116_165844/wrapper_validation.json)。

```bash
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_quarter_train_eval.sh
```

这条命令由DLC在8个节点各执行一次，固定seed2并从A28预训练初始化重新训练，不恢复已有实验checkpoint；rank0训练结束后恢复本次完整checkpoint并自动正式测试。新DLC在训练、测试结束后释放，不修改原有DLC的续接队列。
<!-- A28_QUARTER_NAVTRAIN_20261116_END -->

## 六份训练完成后的最终权重结果（2026-11-17 01:27）

本次只新增完成训练后最终 **last.ckpt** 的六份正式测试结果，逐epoch checkpoint补测不加入本次汇总，也不增加训练实验计数。六组均为全量navtrain85,109场景、独立val18,179场景、25轮／33,250次更新、8节点×8GPU；训练seed2，正式navtest为同样12,146个有效、唯一场景的逐场景seed2／FP32。三组Query改变生成模式和适用loss；每帧1R组未来共8个token；双端VAE两端都冻结且不创建LoRA／EMA；V-JEPA2.1组仍为当前LoRA＋未来EMA patch4。动作始终4秒2Hz、8个pose，Proposal64，预测轨迹与未来表征仍detach后送入Scorer。

| 新完成实验：全量navtrain | 最终last.ckpt navtest PDMS | Δ对A28 94.0420 | 136-log配对95%区间 | 训练末轮独立val |
| --- | ---: | ---: | --- | ---: |
| Action生成＋Register Query L1对齐 | [**93.8044**][r-GF-a28_register_query_l1] | -0.2376 | [-0.5672, +0.0625] | 92.6835 |
| Action Query L1对齐＋Register生成 | [**93.8881**][r-GF-a28_action_query_l1] | -0.1539 | [-0.4331, +0.1191] | 93.0985 |
| Action／Register均Query L1对齐 | [**93.8164**][r-GF-a28_both_query_l1] | -0.2256 | [-0.5955, +0.0909] | 93.1036 |
| 双端Wan2.2 VAE均冻结 | [**81.4411**][r-GF-a28_vae_both_frozen_patch4] | -12.6009 | [-14.3465, -10.8841] | 77.9322 |
| 每帧1个Register、共8个未来token：独立重跑 | [**93.9654**][r-GF-a28_register_avg1_repeat] | -0.0766 | [-0.4400, +0.2513] | 92.9929 |
| 双端V-JEPA2.1＋EMA patch4：第三次训练 | [**93.9822**][r-GF-a28_vjepa21_both_ema_patch4_repeat2] | -0.0598 | [-0.4988, +0.3482] | 93.2534 |

训练末轮val来自训练期间的独立验证，不是本次新做逐epoch navtest；其协议与正式navtest不同。

| Action分支 | Register分支 | 未来loss | 最终navtest PDMS | Δ对A28 |
| --- | --- | --- | ---: | ---: |
| Flow生成 | Flow生成 | vMSE | [**94.0420**][r-GF-a28_repeat] | +0.0000 |
| Flow生成 | Query直接对齐 | 干净特征L1 | [**93.8044**][r-GF-a28_register_query_l1] | -0.2376 |
| Query直接对齐 | Flow生成 | vMSE | [**93.8881**][r-GF-a28_action_query_l1] | -0.1539 |
| Query直接对齐 | Query直接对齐 | 干净特征L1 | [**93.8164**][r-GF-a28_both_query_l1] | -0.2256 |

**Query对齐三组没有建立优于A28的证据。** Register Query为93.8044、Action Query为93.8881、双Query为93.8164；相对Flow／Flow A28分别-0.2376、-0.1539、-0.2256，配对区间[-0.5672, +0.0625]、[-0.4331, +0.1191]、[-0.5955, +0.0909]均跨0。Action Query−Register Query为+0.0837、区间[-0.2816, +0.4662]；双Query−Action Query为-0.0717、区间[-0.4215, +0.2360]，也不能建立三组间稳定排名。改动不止输入是否加噪：对齐支路使用可学习query、timestep=0和直接输出；Register Query同时把未来loss由vMSE改为干净特征L1，loss量级不能与原A28直接比较。双Query结构上只做一次DiT前向，混合模式仍为生成支路执行10步；尚无这些新Query配置的实际耗时测试，不能套用此前Proposal Flow配置的测时数字。

**每帧1个Register已完成两次训练，均接近A28。** 首次94.0220、重跑93.9654，重跑−首次为-0.0566、区间[-0.3382, +0.2048]；重跑−4R A28为-0.0766、区间[-0.4400, +0.2513]；重跑−每帧2R为+0.0856、区间[-0.2239, +0.3726]，三项均跨0。这是原生4个Register逐帧平均成1个、8帧共8个预测token，未来教师仍为EMA；不是永久冻结未来ViT。首次与重跑分别保留，未取最高分替代重复结果。

| 双端V-JEPA2.1，当前LoRA＋未来EMA patch4 | 最终navtest PDMS | Δ对A28 |
| --- | ---: | ---: |
| 首次 | [**94.0718**][r-GF-a28_vjepa21_both_ema_patch4] | +0.0298 |
| 第一次重跑 | [**94.0657**][r-GF-a28_vjepa21_both_ema_patch4_repeat] | +0.0237 |
| 第二次重跑／第三次训练 | [**93.9822**][r-GF-a28_vjepa21_both_ema_patch4_repeat2] | -0.0598 |

**双端V-JEPA2.1已有三次完整训练结果，尚未显示稳定超过A28。** 首次94.0718→第一次重跑94.0657→第二次重跑93.9822，全幅0.0896点。第三次−首次为-0.0896、区间[-0.3801, +0.2030]；第三次−A28为-0.0598、区间[-0.4988, +0.3482]，均跨0。首两次略高于A28、第三次略低，不能将微小点估计写成V-JEPA2.1必然更好。三次实际模型配置相同，均是训练seed2的重复，不是三个独立训练seed；固定测试seed也不等于严格确定性训练。

| 当前视觉 | 未来视觉／读出 | 最终navtest PDMS | Δ对A28 |
| --- | --- | ---: | ---: |
| DINOv3 LoRA | DINOv3 EMA原生Register | [**94.0420**][r-GF-a28_repeat] | +0.0000 |
| DINOv3冻结 | DINOv3冻结原生Register | [**92.5646**][r-GF-a28_frozen_both] | -1.4775 |
| DINOv3 LoRA | 冻结Wan VAE patch4 | [**93.7713**][r-GF-a28_vae_patch4] | -0.2707 |
| 冻结Wan VAE，无LoRA | 冻结Wan VAE patch4，无EMA | [**81.4411**][r-GF-a28_vae_both_frozen_patch4] | -12.6009 |

**双端冻结VAE明显低于现有A28视觉方案，不能与“仅未来VAE”混为一谈。** 新组合81.4411，相对A28为-12.6009、区间[-14.3465, -10.8841]；当前DINOv3 LoRA＋未来冻结VAE为93.7713，双端VAE相对它为-12.3302、区间[-13.9906, -10.6648]；双端DINOv3均冻结为92.5646，双端VAE相对它为-11.1235、区间[-12.7462, -9.5467]，三项区间均不跨0。新组训练末轮独立val已为77.9322，低分不只在训练后navtest出现。当前端同时从DINOv3语义patch＋LoRA换成冻结VAE的48维latent和可训练投影，未来也换为冻结VAE patch4；结果反映该双端配置在25轮A28配方下的整体效应，不能单独归因于未来VAE、取消EMA或参数量。已核对25轮／33,250更新、8节点成功退出、最终checkpoint及完整固定seed正式CSV；本次结果归档没有进一步隔离表征、优化或实现方面的原因。

| 新结果证据 | 最终正式测试 | 实际训练配置／最终权重 |
| --- | --- | --- |
| Action生成＋Register Query L1对齐 | [CSV][r-GF-a28_register_query_l1] · [种子协议][s-GF-a28_register_query_l1] | [实际配置][c-GF-a28_register_query_l1] · [last.ckpt][k-GF-a28_register_query_l1] |
| Action Query L1对齐＋Register生成 | [CSV][r-GF-a28_action_query_l1] · [种子协议][s-GF-a28_action_query_l1] | [实际配置][c-GF-a28_action_query_l1] · [last.ckpt][k-GF-a28_action_query_l1] |
| Action／Register均Query L1对齐 | [CSV][r-GF-a28_both_query_l1] · [种子协议][s-GF-a28_both_query_l1] | [实际配置][c-GF-a28_both_query_l1] · [last.ckpt][k-GF-a28_both_query_l1] |
| 双端Wan2.2 VAE均冻结 | [CSV][r-GF-a28_vae_both_frozen_patch4] · [种子协议][s-GF-a28_vae_both_frozen_patch4] | [实际配置][c-GF-a28_vae_both_frozen_patch4] · [last.ckpt][k-GF-a28_vae_both_frozen_patch4] |
| 每帧1个Register、共8个未来token：独立重跑 | [CSV][r-GF-a28_register_avg1_repeat] · [种子协议][s-GF-a28_register_avg1_repeat] | [实际配置][c-GF-a28_register_avg1_repeat] · [last.ckpt][k-GF-a28_register_avg1_repeat] |
| 双端V-JEPA2.1＋EMA patch4：第三次训练 | [CSV][r-GF-a28_vjepa21_both_ema_patch4_repeat2] · [种子协议][s-GF-a28_vjepa21_both_ema_patch4_repeat2] | [实际配置][c-GF-a28_vjepa21_both_ema_patch4_repeat2] · [last.ckpt][k-GF-a28_vjepa21_both_ema_patch4_repeat2] |

[167份最终结果索引、新配置核验及配对统计](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261117/evidence.json)。新增六份均核对训练／测试模型配置一致，测试仅关闭预训练重复加载；两个重复实验与各自上一轮模型配置相同。95%区间按136个navtest log、10,000次配对bootstrap、seed2计算，只覆盖指定checkpoint的测试log差异，不包含独立训练seed方差。半量navtrain及trainval本次无新增最终结果。

[c-GF-a28_action_query_l1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_action_query_l1/gapfill_a28_action_query_l1_seed2_20261115_022607/code/hydra/config.yaml
[c-GF-a28_both_query_l1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_both_query_l1/gapfill_a28_both_query_l1_seed2_20261115_022607/code/hydra/config.yaml
[c-GF-a28_register_avg1_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_register_avg1/gapfill_a28_register_avg1_repeat_seed2_20261115_152746/code/hydra/config.yaml
[c-GF-a28_register_query_l1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_register_query_l1/gapfill_a28_register_query_l1_seed2_20261115_022607/code/hydra/config.yaml
[c-GF-a28_vae_both_frozen_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vae_both_frozen_patch4/gapfill_a28_vae_both_frozen_patch4_seed2_20261115_140743/code/hydra/config.yaml
[c-GF-a28_vjepa21_both_ema_patch4_repeat2]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vjepa21_both_ema_patch4_repeat/gapfill_a28_vjepa21_both_ema_patch4_repeat2_seed2_20261115_005632/code/hydra/config.yaml
[k-GF-a28_action_query_l1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_action_query_l1/gapfill_a28_action_query_l1_seed2_20261115_022607/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_both_query_l1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_both_query_l1/gapfill_a28_both_query_l1_seed2_20261115_022607/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_register_avg1_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_register_avg1/gapfill_a28_register_avg1_repeat_seed2_20261115_152746/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_register_query_l1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_register_query_l1/gapfill_a28_register_query_l1_seed2_20261115_022607/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_vae_both_frozen_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vae_both_frozen_patch4/gapfill_a28_vae_both_frozen_patch4_seed2_20261115_140743/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_vjepa21_both_ema_patch4_repeat2]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vjepa21_both_ema_patch4_repeat/gapfill_a28_vjepa21_both_ema_patch4_repeat2_seed2_20261115_005632/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_action_query_l1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_action_query_l1/gapfill_a28_action_query_l1_seed2_20261115_022607/2026.11.16.10.50.01.csv
[r-GF-a28_both_query_l1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_both_query_l1/gapfill_a28_both_query_l1_seed2_20261115_022607/2026.11.16.13.27.41.csv
[r-GF-a28_register_avg1_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_register_avg1/gapfill_a28_register_avg1_repeat_seed2_20261115_152746/2026.11.16.19.23.08.csv
[r-GF-a28_register_query_l1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_register_query_l1/gapfill_a28_register_query_l1_seed2_20261115_022607/2026.11.16.08.02.17.csv
[r-GF-a28_vae_both_frozen_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vae_both_frozen_patch4/gapfill_a28_vae_both_frozen_patch4_seed2_20261115_140743/2026.11.16.18.58.47.csv
[r-GF-a28_vjepa21_both_ema_patch4_repeat2]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa21_both_ema_patch4_repeat/gapfill_a28_vjepa21_both_ema_patch4_repeat2_seed2_20261115_005632/2026.11.17.00.51.39.csv
[s-GF-a28_action_query_l1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_action_query_l1/gapfill_a28_action_query_l1_seed2_20261115_022607/seed_protocol.json
[s-GF-a28_both_query_l1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_both_query_l1/gapfill_a28_both_query_l1_seed2_20261115_022607/seed_protocol.json
[s-GF-a28_register_avg1_repeat]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_register_avg1/gapfill_a28_register_avg1_repeat_seed2_20261115_152746/seed_protocol.json
[s-GF-a28_register_query_l1]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_register_query_l1/gapfill_a28_register_query_l1_seed2_20261115_022607/seed_protocol.json
[s-GF-a28_vae_both_frozen_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vae_both_frozen_patch4/gapfill_a28_vae_both_frozen_patch4_seed2_20261115_140743/seed_protocol.json
[s-GF-a28_vjepa21_both_ema_patch4_repeat2]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa21_both_ema_patch4_repeat/gapfill_a28_vjepa21_both_ema_patch4_repeat2_seed2_20261115_005632/seed_protocol.json

## A28生成／Query直接对齐：BF16最终权重复测（2026-11-23）

三组使用原训练源码与第25轮完整权重；全量85,109场景训练、seed2、64候选，完整12,146场景navtest。本节BF16结果对同口径94.1422计算差值，原历史FP32／10步结果另保留。

| Action分支 | Register分支 | 未来监督 | 实际DiT前向次数 | NC | DAC | EP | TTC | PDMS | Δ对BF16 A28 | 来源 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Flow | Flow | vMSE | 2 | 98.8474 | 98.7980 | 91.9610 | 96.0728 | 94.1422 | +0.0000 | [S01][r-a28_repeat_last] |
| Flow | Query L1 | 干净特征L1 | 2 | 98.6004 | 98.6580 | 91.6034 | 95.5788 | 93.6782 | -0.4639 | [S65][r-a28_register_query_l1_last] |
| Query L1 | Flow | vMSE | 2 | 98.6827 | 98.6827 | 92.2813 | 95.2659 | 93.8543 | -0.2878 | [S66][r-a28_action_query_l1_last] |
| Query L1 | Query L1 | 干净特征L1 | 1 | 98.5510 | 98.7897 | 92.4949 | 94.9860 | 93.8525 | -0.2897 | [S67][r-a28_both_query_l1_last] |

三组Query的PDMS点估计均低于Flow／Flow基线：Register Query、Action Query、双Query分别为93.6782、93.8543、93.8525。Action Query与双Query只差+0.0018分；本批是单份最终权重、seed2的复测，没有新增多训练种子或配对置信区间，不能据此建立稳定排名，也不沿用历史FP32的区间。

Query支路使用可学习query、timestep＝0与直接读出；Register Query还将未来监督由vMSE改为干净特征L1。因此这组检验的是生成方式与适用监督的组合。混合模式仍由Flow支路执行2次DiT前向；**双Query仅1次直接前向、0步去噪**，配置中的`num_inference_steps: 2`对它不产生两次调用。尚无本批Query配置的实际时延测量，调用次数不能直接换算为倍数加速。

1/4与1/2规模、随机256宽与预训练1024宽、原生Wan2.1重跑及双端VAE的其余6项复测已同步到[BF16消融主文档](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/PAPER_TABLE_ORDER_BF16_FLASH_2STEP_RESULTS_20261117.md)和[A28家族汇总](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/A28_FAMILY_HISTORY_AND_CURRENT_20261106.md)。

[r-a28_register_query_l1_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_query_datasize_bf16_flash2_20261123/a28_register_query_l1_last/result.json

[r-a28_action_query_l1_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_query_datasize_bf16_flash2_20261123/a28_action_query_l1_last/result.json

[r-a28_both_query_l1_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_query_datasize_bf16_flash2_20261123/a28_both_query_l1_last/result.json

[r-a28_repeat_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_repeat_last/result.json

## D8轨迹loss权重的BF16最终权重复测（2026-11-23）

全量navtrain85,109场景、25轮／33,250次更新，两份原训练agent配置仅D8轨迹权重不同。推理统一为BF16＋Flash、2步、逐场景seed2、64候选；完整12,146个相同有效navtest场景。Human物理X-L1、H＋D8未来监督、未来loss权重及Register进入Scorer保持原样。

| D8轨迹项权重 | BF16 navtest PDMS | Δ对BF16 A28 | 完整结果 |
| --- | ---: | ---: | --- |
| 0.5（A28主基线） | 94.1422 | +0.0000 | [result](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_repeat_last/result.json) |
| 1.0 | 93.8752 | -0.2669 | [result](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/loss_bf16_flash2_local_20261123/gf_a28_d8_weight1_last/result.json) |

权重0.5→1.0的本次PDMS变化-0.2669分，为既有训练权重的点估计。权重1.0原FP32／10步结果93.9214单独保留；新旧推理协议同时改变精度、注意力和步数。此前三组Query已完成新测试，本次另补历史轨迹loss链条与M17半量Register X-L1及其基线，详情见[BF16 loss消融](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/PAPER_TABLE_ORDER_BF16_FLASH_2STEP_RESULTS_20261117.md)与[6项本地复测报告](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/loss_bf16_flash2_local_20261123/REPORT.md)。未增加训练次数或多训练种子结论。
