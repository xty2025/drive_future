# A28主实验与消融总结：全量navtrain主表、半量和trainval对照

正式结果截至 **2026-11-17 01:27（北京时间）**。本次新增六份完整训练＋最终last.ckpt结果：三项生成／Query对齐、双端冻结VAE、每帧1个Register重跑、双端V-JEPA2.1第三次训练。逐epoch checkpoint补测不加入本次更新；首轮和重跑分列，半量／全量navtrain／trainval继续分开。

**主表统一对最新A28 94.0420计算差值。** 全量navtrain当前最高点估计为Proposal256 94.4870，128首次／重跑为94.4177／94.2674。trainval Proposal128为94.7908，与同范围64个94.7841接近。当前patch池化1／4／16／64个成绩已补齐，64个为93.7573；双端DINOv3 ViT-B为93.4319；DINOv2与V-JEPA2.1重跑分别93.7801／94.0657。 本次Register=1重跑93.9654；双端V-JEPA2.1三次为94.0718／94.0657／93.9822；三组Query均未建立高于A28的证据，双端冻结VAE明显下降至81.4411。

A23/A27/A29/A30分别消融未来分支、Scorer输入或未来监督范围；A31同时改变DiT初始化和位置编码。历史A23/A27/A28链条为93.9745→93.7682→94.2847，当前A27两次为94.1242／93.6870，对应A23 93.8339、A28 94.0420；历史与当前训练分列，未统一测试种子的旧分数仅作参考。

**2026-11-23补充：9项BF16复测已完成。** 下方新增5.17节按DiT初始化／容量、双端特征、Query监督与数据量总结，使用BF16主基线94.1422；原有历史主表继续使用FP32基线94.0420。新增的是已有最终权重的推理记录，不直接增加历史训练计数。完整分项与证据在[BF16结果文档](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/PAPER_TABLE_ORDER_BF16_FLASH_2STEP_RESULTS_20261117.md)。

## A28主实验与消融

**A28是整个消融系列的主实验。** A23/A27/A29/A30、DiT随机初始化与位置编码、DINOv2/v3冻结patch教师、SAM/V-JEPA/VAE替换、双端编码器和后续D8权重等实验均纳入A28系列主表。统一以最新全量navtrain A28再次复现 **94.0420**计算Δ；首轮94.0309作为重复记录。所有Δ由未舍入分数计算。

默认配方：预训练原Action-DiT、当前DINOv3 ViT-L的Q/V LoRA训练、EMA未来原生4个Register/帧、H＋0.5D8轨迹L1、H＋D8未来监督、预测Register进入Scorer、原continuous RoPE与现有加速设置。已完成项均为25轮训练、最终权重的逐场景seed2/FP32 navtest，12,146场景全部有效。

### 全量navtrain：A28主实验消融表

**全部归入A28消融系列，训练统一为全量navtrain 85,109场景，18,179个val场景独立验证。** 随机初始化、学习PE、未来编码器替换和双端视觉替换均是A28的消融方向；初始化／位置另列一栏。Δ统一对主实验94.0420，表示整套配置的总分差；具体改动的效应仍对各自同配方基线比较。A29/A30仅减少未来监督，保留H＋D8轨迹。

| 消融问题 | A28消融实验 | DiT初始化／位置 | 未来分支或其它改动 | navtest PDMS | Δ对A28 94.0420 |
| --- | --- | --- | --- | ---: | ---: |
| 基线与重复 | 仅human、无未来baseline（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_human_only_no_future.yaml)） | 预训练／原RoPE | 仅human L1；删除D8及整个未来分支；Scorer不读R | [**92.7323**][r-GF-a28_human_only_no_future] | -1.3097 |
| 基线与重复 | A28（主实验） | 预训练／原RoPE | 预训练原DiT＋EMA原生Register＋Register进入Scorer | [**94.0420**][r-GF-a28_repeat] | +0.0000 |
| 基线与重复 | A28首轮复现 | 预训练／原RoPE | 相同A28配方的首轮当前代码复现 | [**94.0309**][r-new-A28] | -0.0111 |
| 基线与重复 | A27再次复验（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a27_repeat.yaml)） | 预训练／原RoPE | H＋D8未来仅辅助监督，Scorer不读R | [**93.6870**][r-GF-a27_repeat] | -0.3550 |
| 未来监督／Scorer | A23 | 预训练／原RoPE | 删除整个未来分支及loss，Scorer不读R | [**93.8339**][r-new-A23] | -0.2081 |
| 未来监督／Scorer | A27 | 预训练／原RoPE | 保留H＋D8未来辅助监督，Scorer不读R | [**94.1242**][r-new-A27] | +0.0822 |
| 未来监督／Scorer | A29 | 预训练／原RoPE | 仅H未来辅助监督，Scorer不读R；H＋D8轨迹保留 | [**93.9020**][r-new-A29] | -0.1400 |
| 未来监督／Scorer | A30 | 预训练／原RoPE | 仅H未来监督，Scorer仍读R；H＋D8轨迹保留 | [**93.8645**][r-new-A30] | -0.1775 |
| 未来监督／轨迹监督 | 随机DiT：仅H、无未来 | 随机／无RoPE＋学习PE | 删除整个未来分支与D8轨迹监督，仅保留H；Scorer不读R | [**92.9005**][r-NPE-human_only] | -1.1415 |
| 未来监督／轨迹监督 | 随机DiT：H＋D8、无未来 | 随机／无RoPE＋学习PE | 保留H＋0.5D8轨迹监督，删除未来分支；Scorer不读R | [**93.6308**][r-NPE-human_diverse8] | -0.4112 |
| 未来监督／轨迹监督 | 随机DiT原RoPE：无未来 | 随机／原RoPE | 保留H＋0.5D8轨迹监督，删除整个未来分支；Scorer不读R | [**93.5346**][r-GF-original_random_no_register] | -0.5074 |
| 未来监督／轨迹监督 | 随机DiT原RoPE：未来仅辅助 | 随机／原RoPE | 保留H＋D8未来监督，Scorer不读R | [**93.6144**][r-GF-original_random_register_aux] | -0.4276 |
| 未来监督／轨迹监督 | A28：D8轨迹loss权重1.0（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_d8_weight1.yaml)） | 预训练／原RoPE | D8轨迹L1权重0.5→1.0；其它沿用A28 | [**93.9214**][r-GF-a28_d8_weight1] | -0.1206 |
| 未来教师更新 | 共享实时未来ViT | 预训练／原RoPE | 未来直接用当前ViT实时权重，未来stop-grad，不用EMA | [**93.8786**][r-GF-a28_shared_vit] | -0.1634 |
| 未来教师更新 | 冻结未来DINOv3 | 预训练／原RoPE | 仅冻结未来DINOv3教师，不做EMA；当前LoRA仍训练，原生4R | [**94.1366**][r-GF-a28_frozen_future] | +0.0946 |
| 未来教师更新 | 冻结未来DINOv3，再次重跑 | 预训练／原RoPE | 同配方从头重训；独立冻结未来教师，无EMA，当前LoRA仍训练 | [**93.9632**][r-GF-a28_frozen_future_repeat] | -0.0788 |
| Register数量 | 每帧4个原生Register平均成1个（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_register_avg1.yaml)） | 预训练／原RoPE | 当前LoRA＋未来EMA；预测/监督/Scorer共8个未来token；在`dlc16mhamjyg8qtw`完成训测 | [**94.0220**][r-GF-a28_register_avg1] | -0.0201 |
| Register数量／重复 | 每帧1个Register、共8个未来token：独立重跑（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_register_pool_count_20261111_032356/source_snapshot/DrivoR/navsim/planning/script/config/training/gapfill_a28_register_avg1.yaml)） | 预训练／原RoPE | 首轮同版本源码及配方，当前LoRA＋未来EMA，原生4R逐帧平均成1个；独立DLC `dlc1hlwcnf39rqdu` | [**93.9654**][r-GF-a28_register_avg1_repeat] | -0.0766 |
| Register数量 | 每帧4个原生Register平均成2个（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_register_avg2.yaml)） | 预训练／原RoPE | 当前LoRA＋未来EMA；预测/监督/Scorer共16个未来token；已接`dlc1aktix72nfi39`末尾 | [**93.8798**][r-GF-a28_register_avg2] | -0.1622 |
| 未来编码器／读出 | 冻结未来DINOv2 | 预训练／原RoPE | 当前保持DINOv3，未来换冻结DINOv2 ViT-L，原生4R/帧 | [**93.6771**][r-GF-a28_dinov2_frozen] | -0.3649 |
| 未来编码器／读出 | 冻结未来DINOv2＋patch4（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_dinov2_frozen_patch4.yaml)） | 预训练／原RoPE | 沿用冻结DINOv2原生Register组，仅将未来读出改为原生patch池化4个/帧；25轮及固定seed正式测试完成 | [**94.0556**][r-GF-a28_dinov2_frozen_patch4] | +0.0136 |
| 未来编码器／读出 | SAM1 patch4 | 预训练／原RoPE | 未来独立冻结SAM1 ViT-L，原生patch池化4个/帧；当前DINOv3 LoRA | [**93.7514**][r-GF-a28_sam1_patch4] | -0.2906 |
| 未来编码器／读出 | SAM3 patch4 | 预训练／原RoPE | 未来独立冻结SAM3官方图像主干，原生patch池化4个/帧；当前DINOv3 LoRA | [**93.8918**][r-GF-a28_sam3_patch4] | -0.1502 |
| 未来编码器／读出 | V-JEPA2 patch4 | 预训练／原RoPE | 未来独立冻结V-JEPA2 ViT-L，原生patch池化4个/帧；当前DINOv3 LoRA | [**93.7260**][r-GF-a28_vjepa2_patch4] | -0.3160 |
| 未来编码器／读出 | V-JEPA2.1 patch4 | 预训练／原RoPE | 未来独立冻结V-JEPA2.1 ViT-L，原生patch池化4个/帧 | [**94.0265**][r-GF-a28_vjepa21_patch4] | -0.0155 |
| 未来编码器／读出 | Wan VAE patch4 | 预训练／原RoPE | 未来改为冻结Wan2.2 VAE patch池化4个/帧，目标宽48 | [**93.7713**][r-GF-a28_vae_patch4] | -0.2707 |
| 当前及未来视觉 | 双端Wan2.2 VAE均冻结（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_vae_both_frozen_patch4.yaml)） | 预训练／原RoPE | 当前原生3024个48维latent＋可训练neck；未来冻结VAE patch4×8帧，无LoRA／EMA；独立DLC `dlc1y8hatn60ym5l` | [**81.4411**][r-GF-a28_vae_both_frozen_patch4] | -12.6009 |
| 随机配方：未来表征 | A32：DINOv3 EMA patch4 | 随机／无RoPE＋学习PE | EMA DINOv3原生patch池化4个/帧；Scorer读未来token | [**93.4703**][r-NPE-dino_patch4] | -0.5717 |
| 随机配方：未来表征 | A33：Wan VAE patch4 | 随机／无RoPE＋学习PE | 未来冻结Wan VAE，patch池化4个/帧、宽48；Scorer读未来token | [**93.5978**][r-NPE-vae_patch4] | -0.4442 |
| 随机配方：未来表征 | 冻结未来DINOv3＋patch4 | 随机／无RoPE＋学习PE | 当前DINOv3 LoRA；未来独立冻结DINOv3，原生patch池化4个/帧 | [**93.1478**][r-PT-dinov3_frozen] | -0.8942 |
| 随机配方：未来表征 | 冻结未来DINOv2＋patch4 | 随机／无RoPE＋学习PE | 当前DINOv3 LoRA；未来独立冻结DINOv2，原生patch池化4个/帧 | [**93.6196**][r-PT-dinov2_frozen] | -0.4224 |
| 随机配方：未来表征 | SAM1冻结未来patch4 | 随机／无RoPE＋学习PE | 当前DINOv3 LoRA；未来独立冻结SAM1，原生patch池化4个/帧 | [**93.4949**][r-PT-sam1_frozen] | -0.5472 |
| 随机配方：未来表征 | SAM3冻结未来patch4 | 随机／无RoPE＋学习PE | 当前DINOv3 LoRA；未来独立冻结SAM3，原生patch池化4个/帧 | [**93.6047**][r-PT-sam3_frozen] | -0.4373 |
| 随机配方：未来表征 | V-JEPA2冻结未来patch4 | 随机／无RoPE＋学习PE | 当前DINOv3 LoRA；未来独立冻结V-JEPA2，原生patch池化4个/帧 | [**93.0120**][r-PT-vjepa2_frozen] | -1.0300 |
| 随机配方：未来表征 | V-JEPA2.1冻结未来patch4 | 随机／无RoPE＋学习PE | 当前DINOv3 LoRA；未来独立冻结V-JEPA2.1，原生patch池化4个/帧 | [**93.5363**][r-PT-vjepa21_frozen] | -0.5058 |
| 当前视觉读出 | 当前＋未来原生Register（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_current_registers.yaml)） | 预训练／原RoPE | 当前scene K/V改为4个原生Register；当前LoRA、未来EMA原生4R、Proposal64及H＋0.5D8保持；已接`dlcsbo8i3ld3ajoc`隔离mask训测之后 | [**92.9164**][r-GF-a28_current_registers] | -1.1256 |
| 当前视觉读出 | 当前patch池化1个（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_current_patch1.yaml)） | 预训练／原RoPE | 当前native patches在neck前1×1平均池化；当前LoRA、未来EMA原生4R×8帧、Proposal64与H＋0.5D8保持 | [**92.5637**][r-GF-a28_current_patch1] | -1.4783 |
| 当前视觉读出 | 当前patch池化4个（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_current_patch4.yaml)） | 预训练／原RoPE | 当前native patches在neck前2×2平均池化；当前LoRA、未来EMA原生4R×8帧、Proposal64与H＋0.5D8保持 | [**92.8907**][r-GF-a28_current_patch4] | -1.1513 |
| 当前视觉读出 | 当前patch池化16个（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_current_patch16.yaml)） | 预训练／原RoPE | 当前native patches在neck前4×4平均池化；当前LoRA、未来EMA原生4R×8帧、Proposal64与H＋0.5D8保持 | [**93.2535**][r-GF-a28_current_patch16] | -0.7885 |
| 当前视觉读出 | 当前patch池化64个（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_current_patch64.yaml)） | 预训练／原RoPE | 当前native patches在neck前8×8平均池化；当前LoRA、未来EMA原生4R×8帧、Proposal64与H＋0.5D8保持 | [**93.7573**][r-GF-a28_current_patch64] | -0.2847 |
| 当前及未来视觉 | 双端DINOv3 ViT-S/16＋EMA原生Register（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_dinov3_vits_ema.yaml)） | 预训练／原RoPE | 当前Q/V LoRA32、未来同型号EMA；每帧4R×384；已接`dlc1aktix72nfi39`现有队列末尾，Proposal64及当前3024个完整patch | [**93.5439**][r-GF-a28_dinov3_vits_ema] | -0.4981 |
| 当前及未来视觉 | 双端DINOv3 ViT-B/16＋EMA原生Register（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_dinov3_vitb_ema.yaml)） | 预训练／原RoPE | 当前Q/V LoRA32、未来同型号EMA；每帧4R×768；已完成25轮及正式测试，Proposal64及当前3024个完整patch | [**93.4319**][r-GF-a28_dinov3_vitb_ema] | -0.6101 |
| 当前及未来视觉 | 双端DINOv3 ViT-H+/16＋EMA原生Register（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_dinov3_vithplus_ema.yaml)） | 预训练／原RoPE | 当前Q/V LoRA32、未来同型号EMA；每帧4R×1280；已完成25轮及正式测试，Proposal64及当前3024个完整patch | [**93.4925**][r-GF-a28_dinov3_vithplus_ema] | -0.5495 |
| 当前及未来视觉 | 双端DINOv2 EMA | 预训练／原RoPE | 当前/未来均换DINOv2 ViT-L，当前LoRA训练，未来EMA原生4R/帧 | [**94.0391**][r-GF-a28_dinov2_ema] | -0.0029 |
| 当前及未来视觉 | 双端DINOv2＋EMA原生Register，独立重跑（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_dinov2_ema_repeat.yaml)） | 预训练／原RoPE | 当前DINOv2 ViT-L/14 reg4 LoRA32；未来EMA原生4R/帧；新DLC `dlc5cn2mjw2jpj0g`，同seed2从头重训，训测完成即释放 | [**93.7801**][r-GF-a28_dinov2_ema_repeat] | -0.2619 |
| 当前及未来视觉 | 冻结当前及未来ViT | 预训练／原RoPE | 当前/未来DINOv3均冻结，当前不创建LoRA | [**92.5646**][r-GF-a28_frozen_both] | -1.4775 |
| 当前及未来视觉 | 双端DINOv2 EMA patch4（随机DiT） | 随机／无RoPE＋学习PE | 当前DINOv2 LoRA；未来DINOv2 EMA，原生patch池化4个/帧 | [**93.0266**][r-PT-dinov2_ema] | -1.0154 |
| 当前及未来视觉 | 双端DINOv3＋EMA patch4（[配置][c-GF-a28_dino_patch4]） | 预训练／原RoPE | 当前DINOv3 ViT-L Q/V LoRA32；未来DINOv3 EMA，原生patch空间2×2池化4个/帧，8帧32个未来token，Scorer读取预测未来token | [**93.9413**][r-GF-a28_dino_patch4] | -0.1007 |
| 当前及未来视觉 | 双端DINOv2 EMA patch4（预训练DiT）（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_dinov2_ema_patch4.yaml)） | 预训练／原RoPE | 当前DINOv2 LoRA；未来DINOv2 EMA，原生patch池化4个/帧 | [**93.6368**][r-GF-a28_dinov2_ema_patch4] | -0.4052 |
| 当前及未来视觉 | 双端SAM1＋EMA patch4（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_sam1_both_ema_patch4.yaml)） | 预训练／原RoPE | 当前SAM1 LoRA；未来SAM1 EMA，原生patch池化4个/帧 | [**92.5093**][r-GF-a28_sam1_both_ema_patch4] | -1.5327 |
| 当前及未来视觉 | 双端SAM3＋EMA patch4（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_sam3_both_ema_patch4.yaml)） | 预训练／原RoPE | 当前SAM3 LoRA；未来SAM3 EMA，原生patch池化4个/帧 | [**93.1880**][r-GF-a28_sam3_both_ema_patch4] | -0.8540 |
| 当前及未来视觉 | 双端V-JEPA2＋EMA patch4（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_vjepa2_both_ema_patch4.yaml)） | 预训练／原RoPE | 当前V-JEPA2 LoRA；未来V-JEPA2 EMA，原生patch池化4个/帧 | [**91.3867**][r-GF-a28_vjepa2_both_ema_patch4] | -2.6553 |
| 当前及未来视觉 | 双端V-JEPA2.1＋EMA patch4（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_vjepa21_both_ema_patch4.yaml)） | 预训练／原RoPE | 当前V-JEPA2.1 LoRA；未来V-JEPA2.1 EMA，原生patch池化4个/帧 | [**94.0718**][r-GF-a28_vjepa21_both_ema_patch4] | +0.0298 |
| 当前及未来视觉 | 双端V-JEPA2.1＋EMA patch4，独立重跑（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_vjepa21_both_ema_patch4_repeat.yaml)） | 预训练／原RoPE | 当前V-JEPA2.1 ViT-L LoRA32；未来EMA原生patch空间2×2池化4个/帧；新DLC `dlc4ioah7ot9km2q`，同seed2从头重训，训测完成即释放 | [**94.0657**][r-GF-a28_vjepa21_both_ema_patch4_repeat] | +0.0237 |
| 当前及未来视觉 | 双端V-JEPA2.1＋EMA patch4，第三次训练／第二次重跑（[配置](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_dual_ema_repeat_20261112_160049/source_snapshot/DrivoR/navsim/planning/script/config/training/gapfill_a28_vjepa21_both_ema_patch4_repeat.yaml)） | 预训练／原RoPE | 同第一次重跑源码与配方；新独立DLC `dlc16kc83vwcfxoy`，25轮／seed2，训测结束释放 | [**93.9822**][r-GF-a28_vjepa21_both_ema_patch4_repeat2] | -0.0598 |
| 当前及未来视觉 | 当前DINOv3全参数训练＋未来EMA（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_full_vit_ema.yaml)） | 预训练／原RoPE | 当前不创建LoRA，全部ViT参数训练；未来EMA原生4R/帧；在`dlc1aktix72nfi39`完成训测 | [**91.2471**][r-GF-a28_full_vit_ema] | -2.7949 |
| 当前及未来视觉 | 当前DINOv3全参数训练＋未来永久冻结（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_full_vit_frozen_future.yaml)） | 预训练／原RoPE | 当前不创建LoRA，全部ViT参数训练；未来永久冻结原生4R/帧；在`dlc18onp57b25zc1`完成训测 | [**89.4255**][r-GF-a28_full_vit_frozen_future] | -4.6165 |
| DiT初始化／位置 | A31 | 随机／无RoPE＋学习PE | DiT随机初始化＋无RoPE＋Action学习PE；保留原生Register与Scorer输入 | [**93.4454**][r-A31] | -0.5966 |
| DiT初始化／位置 | 随机DiT＋原RoPE | 随机／原RoPE | 原Action-DiT改为随机初始化，保留原RoPE和原生R | [**93.2825**][r-GF-original_random_rope] | -0.7595 |
| DiT初始化／位置 | 预训练DiT＋学习PE | 预训练／无RoPE＋学习PE | 预训练DiT去RoPE，Action使用学习PE，保留原生R | [**93.7786**][r-A28-pretrained_no_rope] | -0.2634 |
| token顺序／可见性 | Register前置 | 预训练／原RoPE | Register放Action前，保持单向mask；连续RoPE相位随顺序变化 | [**93.8193**][r-GF-a28_register_first] | -0.2228 |
| token顺序／可见性 | 双向注意力 | 预训练／原RoPE | Action与Register双向可见 | [**94.0517**][r-GF-a28_bidirectional] | +0.0097 |
| token顺序／可见性 | Action与Register双向隔离（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_block_diagonal.yaml)） | 预训练／原RoPE | 两个交叉块均禁止；保留LoRA、未来EMA/H＋D8监督及Scorer输入R；已接`dlcsbo8i3ld3ajoc`的D2之后 | [**93.9642**][r-GF-a28_block_diagonal] | -0.0778 |
| DiT主干 | 原生Wan2.1 1.3B | 官方Wan2.1预训练／原RoPE | 加载原生Wan2.1 1.3B主干，维度对齐官方；保留A28任务配方 | [**84.3662**][r-GF-wan21_1p3b] | -9.6758 |
| Proposal数量 | Proposal16（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_proposals16.yaml)） | 预训练／原RoPE | 初始化候选64→16；未来32R不变；`dlc1aktix72nfi39` | [**92.7522**][r-GF-a28_proposals16] | -1.2898 |
| Proposal数量 | Proposal32（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_proposals32.yaml)） | 预训练／原RoPE | 初始化候选64→32；未来32R不变；`dlc16mhamjyg8qtw` | [**93.5364**][r-GF-a28_proposals32] | -0.5056 |
| Proposal数量 | Proposal128（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_proposals128.yaml)） | 预训练／原RoPE | 初始化候选64→128；未来32R不变；`dlcsbo8i3ld3ajoc` | [**94.4177**][r-GF-a28_proposals128] | +0.3757 |
| Proposal数量 | Proposal256（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_proposals256.yaml)） | 预训练／原RoPE | 未来32R、当前LoRA＋未来EMA、H＋0.5D8；在`dlc16mhamjyg8qtw`接棒新训练，训测均256 | [**94.4870**][r-GF-a28_proposals256] | +0.4450 |
| Proposal数量 | Proposal128独立重跑（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_proposals128_repeat.yaml)） | 预训练／原RoPE | 未来32R、当前LoRA＋未来EMA、H＋0.5D8；在`dlc18onp57b25zc1`接棒新训练，训测均128 | [**94.2674**][r-GF-a28_proposals128_repeat] | +0.2254 |
| 未来时间网格 | 未来4秒1Hz（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_future_4s1hz.yaml)） | 预训练／原RoPE | 仅未来分支用+1/+2/+3/+4秒，共16R；动作仍8pose，Proposal64；`dlc1aktix72nfi39` | [**93.9100**][r-GF-a28_future_4s1hz] | -0.1320 |
| 未来时间网格 | 未来2秒2Hz（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_future_2s2hz.yaml)） | 预训练／原RoPE | 仅未来分支用+0.5/+1/+1.5/+2秒，共16R；动作仍8pose，Proposal64；`dlc16mhamjyg8qtw` | [**93.7108**][r-GF-a28_future_2s2hz] | -0.3312 |
| Diverse轨迹数量 | H＋0.5D2（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_diverse2.yaml)） | 预训练／原RoPE | 监督2条有效Diverse及各自对应未来；Proposal64，未来32R；`dlcsbo8i3ld3ajoc` | [**93.1503**][r-GF-a28_diverse2] | -0.8917 |
| Diverse轨迹数量 | H＋0.5D4（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_diverse4.yaml)） | 预训练／原RoPE | 监督4条有效Diverse及各自对应未来；Proposal64，未来32R；`dlc18onp57b25zc1` | [**93.8798**][r-GF-a28_diverse4] | -0.1622 |
| Diverse轨迹数量 | H＋0.5D16（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_diverse16.yaml)） | 预训练／原RoPE | 原D8槽位复用＋新增对应未来，监督上限16；Proposal64、未来32R；独立DLC `dlcrzb2mjb8uazqk` | —（已提交，尚无完整正式CSV） | — |
| Diverse轨迹数量 | H＋0.5D32（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_diverse32.yaml)） | 预训练／原RoPE | 原D8槽位复用＋新增对应未来，监督上限32；Proposal64、未来32R；独立DLC `dlct39g5nza48zj9` | —（已提交，尚无完整正式CSV） | — |
| 生成／对齐 | Action生成＋Register query L1对齐（[配置](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_generation_alignment_20261115_022607/source_snapshot/DrivoR/navsim/planning/script/config/training/gapfill_a28_register_query_l1.yaml)） | 预训练／原RoPE | Action保留flow；Register改无噪query与干净L1；新DLC `dlcs5s8p794zl6wr` | [**93.8044**][r-GF-a28_register_query_l1] | -0.2376 |
| 生成／对齐 | Action query L1对齐＋Register生成（[配置](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_generation_alignment_20261115_022607/source_snapshot/DrivoR/navsim/planning/script/config/training/gapfill_a28_action_query_l1.yaml)） | 预训练／原RoPE | 沿用H＋0.5D8与Scorer读R；续到 `dlc16mhamjyg8qtw`，8节点已挂接 | [**93.8881**][r-GF-a28_action_query_l1] | -0.1539 |
| 生成／对齐 | Action／Register均query L1对齐（[配置](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_generation_alignment_20261115_022607/source_snapshot/DrivoR/navsim/planning/script/config/training/gapfill_a28_both_query_l1.yaml)） | 预训练／原RoPE | 沿用H＋0.5D8与Scorer读R；续到 `dlcsbo8i3ld3ajoc`，8节点已挂接 | [**93.8164**][r-GF-a28_both_query_l1] | -0.2256 |

2026-11-10新增排队记录：A28双向隔离mask已续在`dlcsbo8i3ld3ajoc`的D2训练及正式测试之后，8/8节点续接已验证；新组恢复A28的H＋0.5D8，仅修改attention mask。训练及测试均seed2，训测使用同一mask。详见[现有配置说明第21节](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/DRIVOR_ACTION_DIT_METHOD17_GAPFILL.md#21-全量a28action与未来register互相不可见2026-11-10)。截至2026-11-12 11:21，双向隔离第21/25轮训练，尚无其正式成绩。 最新截至2026-11-14 21:41已完成93.9642，详见最新结果比较。

2026-11-11新增排队记录：每帧1个／2个平均Register分别续到`dlc16mhamjyg8qtw`的未来2秒2Hz之后、`dlc1aktix72nfi39`的当前ViT全参数训练＋EMA之后；16节点续接已验证。新组都使用原A28的LoRA＋EMA、8个未来帧及默认单向mask，保持动作8pose。截至2026-11-12 11:21，每帧1个平均Register已完成94.0220；全参数ViT＋EMA已完成91.2471，每帧2个平均Register已接棒第12轮训练，尚无其正式分数。 最新截至2026-11-14 21:41每帧2个已完成93.8798，参见当前Register数量对照。

2026-11-12新增续接：`a28_current_registers`已接`dlcsbo8i3ld3ajoc`队列末尾，前置为双向隔离mask的`gapfill_a28_block_diagonal_seed2_20261110_200958`。前置训练已结束、主节点正在正式navtest，新组8节点均为`waiting_predecessor`，等待8个节点成功退出、12,146场景正式CSV完整且GPU空闲后启动。沿用全量navtrain／预训练A28、Proposal64、当前LoRA与未来EMA原生4R、H＋0.5D8及seed2，仅改变当前读出。核验时间：2026-11-12T15:35:01.467349+08:00。

2026-11-12新增独立重跑：双端V-JEPA2.1＋EMA patch4（原94.0718）提交至`dlc4ioah7ot9km2q`，双端DINOv2＋EMA原生Register（原94.0391）提交至`dlc5cn2mjw2jpj0g`。两组各8节点×8GPU，与各自首轮实际模型配置一致，均为全量navtrain、预训练原Action-DiT／原RoPE、Proposal64、H＋0.5D8、25轮、训练及正式测试seed2；从预训练初始化重新训练，不恢复首轮checkpoint。测试完成后8节点直接退出，保留时间为0；失败时也退出，日志、权重和测试文件留在共享目录。现已完成新正式成绩：DINOv2重跑93.7801、V-JEPA2.1重跑94.0657；旧成绩与新成绩分别保留。[独立任务登记与核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_dual_ema_repeat_20261112_160049/registered_jobs.json)。核验时间：2026-11-12T16:08:39.210820+08:00。

2026-11-13新增视觉规模消融：双端DINOv3 S/B/H+三组已依次续到`dlc1aktix72nfi39`／`dlcrd7vgrx8497pl`／`dlcsbo8i3ld3ajoc`的现有队列末尾，前置分别为当前patch池化1个、Proposal128 trainval、当前patch池化4个；24/24节点等待程序已核验。新组都恢复A28的全量navtrain、Proposal64、当前完整patch、原Action-DiT预训练／原RoPE、H＋0.5D8、当前Q/V LoRA32和未来EMA原生4R×8帧；训练与FP32正式测试seed2，从预训练权重重新初始化。未来宽度分别384／768／1280，预测头和Scorer随之匹配。这些是当前视觉与未来目标同时更换的规模消融；H+还保留官方SwiGLU，不能把结果解释为只改变参数数量。截至2026-11-16 04:55，S／B／H+正式测试均完成，分别93.5439／93.4319／93.4925；完整比较见5.15。[配置／启动说明](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/DRIVOR_ACTION_DIT_METHOD17_GAPFILL.md) · [24节点续接核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_dinov3_scale_20261113/queue_verification.json)。

主表共**76项已归档正式结果、2项尚未归档完整最终测试的实验**（共78行）。本次新增6项全量navtrain训练＋最终last.ckpt结果；主表待测行为D16／D32。截至该历史快照，另准备的1/4 navtrain及单human＋单human未来辅助实验尚无最终正式成绩；1/4已在2026-11-23补齐FP32 91.2330与BF16 91.2172，见数据量说明及5.17节。半量及trainval本次无新增；子表复用主表条目，不额外计数。

**以下九个子表只列全量navtrain、预训练原Action-DiT＋原RoPE的A28消融，统一对主实验94.0420计算差值。** 每表保留A28基线；已完成项均为逐场景seed2／FP32 navtest。随机配方继续列在主表，不另列子表。结果核对截至2026-11-17 01:27；本次填入完成行，并新增生成／Query对齐子表9。



### 子表1：未来预测与监督（A23、A27、A28、A29、A30）

当前DINOv3 LoRA、DiT结构保持相同；除单列的仅human、无未来baseline和D8权重1.0外，轨迹监督均为H＋0.5D8。这里比较是否预测未来、未来loss覆盖H还是H＋D8，以及预测未来token是否送入Scorer；未来分支存在时使用EMA DINOv3原生4个Register/帧。

| 实验 | 未来预测分支 | 未来loss监督范围 | Scorer读预测R | navtest PDMS | Δ对A28 94.0420 |
| --- | --- | --- | --- | ---: | ---: |
| 仅human、无未来baseline（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_human_only_no_future.yaml)） | 无 | 无 | 否 | [**92.7323**][r-GF-a28_human_only_no_future] | -1.3097 |
| A23：无未来 | 无 | 无 | 否 | [**93.8339**][r-new-A23] | -0.2081 |
| A27：未来仅辅助 | 有 | H＋D8 | 否 | [**94.1242**][r-new-A27] | +0.0822 |
| A27：第二次独立重跑 | 有 | H＋D8 | 否 | [**93.6870**][r-GF-a27_repeat] | -0.3550 |
| **A28：主实验** | 有 | H＋D8 | 是 | [**94.0420**][r-GF-a28_repeat] | +0.0000 |
| A29：仅H未来辅助 | 有 | 仅H | 否 | [**93.9020**][r-new-A29] | -0.1400 |
| A30：仅H未来并输入Scorer | 有 | 仅H | 是 | [**93.8645**][r-new-A30] | -0.1775 |
| A28：D8轨迹权重1.0 | 有 | H＋D8（未来loss不变） | 是 | [**93.9214**][r-GF-a28_d8_weight1] | -0.1206 |

新增单human baseline为92.7323；A23−单human为+1.1016，A28−A23为+0.2081，配对区间见5.7。对应比较：上次A27−A23为+0.2903、A28−A27为−0.0822；第二次A27−A23为−0.1469、A28−A27为+0.3550。两次A27相差−0.4372，当前不能将94.1242单独选作稳定最佳。A30−A29为−0.0375；D8轨迹权重1.0相对A28为−0.1206。A29/A30只去掉D8未来监督，D8轨迹监督仍保留。

### 子表2：未来教师更新方式

当前DINOv3 ViT-L的LoRA持续训练，未来均读取DINOv3原生4个Register/帧；H＋D8未来监督及Scorer输入保持相同。三组未来编码均不直接回传梯度，区别在于未来编码器权重如何更新。

| 实验／教师模式 | 未来编码器实际权重 | 未来目标是否随训练变化 | navtest PDMS | Δ对A28 94.0420 |
| --- | --- | --- | ---: | ---: |
| **A28：EMA** | 当前ViT有效权重的EMA副本，decay=0.999 | 平滑变化 | [**94.0420**][r-GF-a28_repeat] | +0.0000 |
| A28：EMA首轮复现 | 当前ViT有效权重的EMA副本 | 平滑变化 | [**94.0309**][r-GF-original_pretrained_rope] | -0.0111 |
| 实时共享当前ViT，未来stop-grad | 每步使用当前ViT的实时权重，含LoRA | 每步变化 | [**93.8786**][r-GF-a28_shared_vit] | -0.1634 |
| 独立、永久冻结未来ViT | 独立DINOv3预训练权重，之后不更新 | 固定 | [**94.1366**][r-GF-a28_frozen_future] | +0.0946 |
| 独立、永久冻结未来ViT：同配方重跑 | 同一初始权重方案，从头训练当前LoRA、DiT和Scorer | 固定 | [**93.9632**][r-GF-a28_frozen_future_repeat] | -0.0788 |

永久冻结两次相对EMA主实验分别为+0.0946／−0.0788，点估计方向反转；实时共享为−0.1634。两次冻结对EMA的配对区间均跨0，不能宣布冻结或EMA稳定更好。同训练seed2的两次冻结相差−0.1734，具体比较见5.9；实时共享与永久冻结仍是不同模式。当前和未来ViT均冻结另列在子表4。

**当前LoRA＋独立永久冻结未来DINOv3的A28已完整跑过2次（首次＋1次重跑）**，分别94.1366／93.9632，相差−0.1734。两次都是未来8帧、每帧4个原生Register，共32个token；每帧平均成1个的8-token实验使用EMA，属于另一项消融。

全参数训练下的EMA／冻结未来已完成91.2471／89.4255，EMA增量+1.8215；当前训练方式也改变，单独放入子表4和5.12，不能与本表LoRA模式混算更新效果。

### 子表3：未来编码器与读出

当前帧统一保持DINOv3 ViT-L LoRA，只比较未来编码器及目标读出。未来输入384×384、8帧、每帧4个token；对表中读出的同一表示加噪并计算未来loss，Scorer继续读取预测未来token。教师更新方式和目标宽度分别标注。

**预训练A28＋原RoPE的冻结DINOv2 patch4现已完成94.0556，与原生Register 93.6771构成同配方读出对照。** 两项均保持当前DINOv3 LoRA、未来官方DINOv2 ViT-L/14 reg4永久冻结。旧随机DiT＋无RoPE/学习PE的冻结DINOv2 patch4为[93.6196][r-PT-dinov2_frozen]，同旧配方冻结DINOv3 patch4为[93.1478][r-PT-dinov3_frozen]，旧结果继续保留在主表，不另列随机配方小表。新旧初始化和位置方案不同，不能合并成一次实验。

| 未来编码器／实验 | 教师更新 | 每帧目标读出 | navtest PDMS | Δ对A28 94.0420 |
| --- | --- | --- | ---: | ---: |
| **A28：DINOv3 ViT-L** | EMA | 原生4 Register × 1024 | [**94.0420**][r-GF-a28_repeat] | +0.0000 |
| DINOv3 ViT-L，独立冻结 | 永久冻结 | 原生4 Register × 1024 | [**94.1366**][r-GF-a28_frozen_future] | +0.0946 |
| DINOv3 ViT-L，独立冻结：同配方重跑 | 永久冻结 | 原生4 Register × 1024 | [**93.9632**][r-GF-a28_frozen_future_repeat] | -0.0788 |
| 双端DINOv3 ViT-L，未来patch4 | EMA | patch空间2×2池化，4 × 1024 | [**93.9413**][r-GF-a28_dino_patch4] | -0.1007 |
| DINOv2 ViT-L/14 reg4 | 永久冻结 | 原生4 Register × 1024 | [**93.6771**][r-GF-a28_dinov2_frozen] | -0.3649 |
| DINOv2 ViT-L/14，patch4（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_dinov2_frozen_patch4.yaml)） | 永久冻结 | patch空间2×2池化，4 × 1024 | [**94.0556**][r-GF-a28_dinov2_frozen_patch4] | +0.0136 |
| SAM1 ViT-L | 永久冻结 | patch空间2×2池化，4 × 1024 | [**93.7514**][r-GF-a28_sam1_patch4] | -0.2906 |
| SAM3官方图像主干 | 永久冻结 | patch空间2×2池化，4 × 1024 | [**93.8918**][r-GF-a28_sam3_patch4] | -0.1502 |
| V-JEPA2 ViT-L | 永久冻结 | patch空间2×2池化，4 × 1024 | [**93.7260**][r-GF-a28_vjepa2_patch4] | -0.3160 |
| V-JEPA2.1 ViT-L | 永久冻结 | patch空间2×2池化，4 × 1024 | [**94.0265**][r-GF-a28_vjepa21_patch4] | -0.0155 |
| Wan2.2 VAE | 永久冻结 | 逐帧posterior mean，patch池化4 × 48 | [**93.7713**][r-GF-a28_vae_patch4] | -0.2707 |

**冻结DINOv2的patch对照已补齐：93.6771→94.0556，提高+0.3785。** 两份实际配置除未来目标从原生Register改为原生patch的2×2池化外一致，仍使用同一个官方ViT-L/14 reg4骨干、永久冻结、384×384、4×1024目标；这不是换成无Register版本的DINOv2权重。相对A28仅+0.0136，区间[-0.2914,+0.3146]跨0，不能宣布已超过主实验。 这里已将SAM/V-JEPA与相同冻结、相同patch4读出的DINOv2直接比较：DINOv2目前点估计最高，V-JEPA2.1相近；这些教师间差值的配对区间均跨0，不能建立稳定排名。冻结DINOv3现有94.1366是原生Register，DINOv3 patch4现有93.9413是EMA，预训练A28＋冻结DINOv3 patch4仍缺，不能把它们当成完全同条件的冻结patch编码器对照。旧随机DiT＋学习PE的冻结DINOv2 patch4 93.6196继续独立保留。 新的完整对照和配对区间见5.8。

### 子表4：当前与未来视觉编码器

这组同时比较当前视觉与未来教师的配置，DiT仍沿用预训练原Action-DiT和原RoPE。与子表3的单独未来教师替换分组列出；当前端是否训练LoRA、未来端是否EMA更新以及目标读出都保留在表中。

| 实验 | 当前帧编码器／训练 | 未来编码器／更新 | 每帧未来读出 | navtest PDMS | Δ对A28 94.0420 |
| --- | --- | --- | --- | ---: | ---: |
| **A28：双端DINOv3** | DINOv3 LoRA | DINOv3 EMA | 原生4 Register × 1024 | [**94.0420**][r-GF-a28_repeat] | +0.0000 |
| 双端DINOv3 ViT-S/16，原生Register（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_dinov3_vits_ema.yaml)） | DINOv3 ViT-S/16 LoRA32，完整patch | 同型号EMA | 原生4 Register × 384 | [**93.5439**][r-GF-a28_dinov3_vits_ema] | -0.4981 |
| 双端DINOv3 ViT-B/16，原生Register（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_dinov3_vitb_ema.yaml)） | DINOv3 ViT-B/16 LoRA32，完整patch | 同型号EMA | 原生4 Register × 768 | [**93.4319**][r-GF-a28_dinov3_vitb_ema] | -0.6101 |
| 双端DINOv3 ViT-H+/16，原生Register（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_dinov3_vithplus_ema.yaml)） | DINOv3 ViT-H+/16 LoRA32，完整patch | 同型号EMA | 原生4 Register × 1280 | [**93.4925**][r-GF-a28_dinov3_vithplus_ema] | -0.5495 |
| 当前与未来都读原生Register（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_current_registers.yaml)） | DINOv3 LoRA，当前读4个原生R | DINOv3 EMA | 原生4 Register × 1024 | [**92.9164**][r-GF-a28_current_registers] | -1.1256 |
| 双端DINOv2，原生Register | DINOv2 LoRA | DINOv2 EMA | 原生4 Register × 1024 | [**94.0391**][r-GF-a28_dinov2_ema] | -0.0029 |
| 双端DINOv2＋EMA原生Register，独立重跑（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_dinov2_ema_repeat.yaml)） | DINOv2 LoRA32 | DINOv2 EMA | 原生4 Register × 1024 | [**93.7801**][r-GF-a28_dinov2_ema_repeat] | -0.2619 |
| 当前与未来DINOv3均冻结 | DINOv3冻结，无LoRA | DINOv3永久冻结 | 原生4 Register × 1024 | [**92.5646**][r-GF-a28_frozen_both] | -1.4775 |
| 双端Wan2.2 VAE均冻结（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_vae_both_frozen_patch4.yaml)） | Wan VAE永久冻结，无LoRA；完整3024个latent | Wan VAE永久冻结，无EMA | 原生latent空间2×2池化，4 × 48 | [**81.4411**][r-GF-a28_vae_both_frozen_patch4] | -12.6009 |
| 双端DINOv3，patch4（[配置][c-GF-a28_dino_patch4]） | DINOv3 ViT-L Q/V LoRA32 | DINOv3 ViT-L EMA | 原生patch空间2×2池化，4 × 1024 | [**93.9413**][r-GF-a28_dino_patch4] | -0.1007 |
| 双端DINOv2，patch4（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_dinov2_ema_patch4.yaml)） | DINOv2 LoRA | DINOv2 EMA | patch空间2×2池化，4 × 1024 | [**93.6368**][r-GF-a28_dinov2_ema_patch4] | -0.4052 |
| 双端SAM1，patch4（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_sam1_both_ema_patch4.yaml)） | SAM1 LoRA | SAM1 EMA | patch空间2×2池化，4 × 1024 | [**92.5093**][r-GF-a28_sam1_both_ema_patch4] | -1.5327 |
| 双端SAM3，patch4（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_sam3_both_ema_patch4.yaml)） | SAM3 LoRA | SAM3 EMA | patch空间2×2池化，4 × 1024 | [**93.1880**][r-GF-a28_sam3_both_ema_patch4] | -0.8540 |
| 双端V-JEPA2，patch4（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_vjepa2_both_ema_patch4.yaml)） | V-JEPA2 LoRA | V-JEPA2 EMA | patch空间2×2池化，4 × 1024 | [**91.3867**][r-GF-a28_vjepa2_both_ema_patch4] | -2.6553 |
| 双端V-JEPA2.1，patch4（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_vjepa21_both_ema_patch4.yaml)） | V-JEPA2.1 LoRA | V-JEPA2.1 EMA | patch空间2×2池化，4 × 1024 | [**94.0718**][r-GF-a28_vjepa21_both_ema_patch4] | +0.0298 |
| 双端V-JEPA2.1＋EMA patch4，独立重跑（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_vjepa21_both_ema_patch4_repeat.yaml)） | V-JEPA2.1 LoRA32 | V-JEPA2.1 EMA | patch空间2×2池化，4 × 1024 | [**94.0657**][r-GF-a28_vjepa21_both_ema_patch4_repeat] | +0.0237 |
| 双端V-JEPA2.1＋EMA patch4，第三次训练／第二次重跑（[配置](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_dual_ema_repeat_20261112_160049/source_snapshot/DrivoR/navsim/planning/script/config/training/gapfill_a28_vjepa21_both_ema_patch4_repeat.yaml)） | V-JEPA2.1 LoRA32 | V-JEPA2.1 EMA | patch空间2×2池化，4 × 1024 | [**93.9822**][r-GF-a28_vjepa21_both_ema_patch4_repeat2] | -0.0598 |
| 当前DINOv3全参数训练＋未来EMA（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_full_vit_ema.yaml)） | DINOv3全参数训练，无LoRA | DINOv3EMA | 原生4 Register × 1024 | [**91.2471**][r-GF-a28_full_vit_ema] | -2.7949 |
| 当前DINOv3全参数训练＋未来永久冻结（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_full_vit_frozen_future.yaml)） | DINOv3全参数训练，无LoRA | DINOv3永久冻结 | 原生4 Register × 1024 | [**89.4255**][r-GF-a28_full_vit_frozen_future] | -4.6165 |

**双端DINOv3＋EMA patch4为93.9413，相对原生Register A28为−0.1007。** 这就是既有`GF-a28_dino_patch4`：当前端DINOv3 ViT-L Q/V LoRA32，未来端为它的EMA副本；未来原生patch池化成每帧4个，8帧共32个预测token，Scorer继续读取预测未来token。当前视觉读出沿用A28，只改变未来目标读出。它同时属于子表3的未来读出对照和本表的双端patch编码器参考，复用同一份结果，不新增实验计数。

双端DINOv2原生Register首次94.0391与A28接近，重跑93.7801低0.2619；两次需同时保留。双端DINOv3均冻结92.5646仍下降1.4775，未来教师可固定不能推出当前LoRA也可省去。DINOv2未来patch读出的冻结与EMA配方继续分别比较，最新重复对照见5.13。

[此前配置、正式CSV与教师直接配对统计](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_teacher_comparison_20261108/evidence.json) · [本次V-JEPA2.1正式结果与配对统计](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261108_followup/evidence.json)。子表复用主表中的实验与A28基线，不新增结果计数。

新增全参数训练两组只改变当前ViT训练方式及对应未来教师更新：不创建LoRA；未来仍是原生Register，保持8帧32R。已分别接在未来4秒1Hz和D4监督实验之后，新组恢复A28的未来8帧、H＋0.5D8，不继承前置任务消融。训练和测试均固定seed2；正式结果为EMA 91.2471／永久冻结89.4255，明显低于当前LoRA配方；配置与对照见5.12，原始配置与16节点排布见[现有配置说明第20节](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/DRIVOR_ACTION_DIT_METHOD17_GAPFILL.md#20-a28当前dinov3-vit-l全参数训练未来ema永久冻结2026-11-10)。

**当前视觉读出预算的1／4／16／64个patch对照已补齐。** 正式PDMS依次为92.5637／92.8907／93.2535／93.7573；当前完整3024个patch的A28为94.0420，当前原生4个Register为92.9164。64−16为+0.5038，配对95%区间[+0.1702, +0.8641]；64−4为+0.8666，区间[+0.4447, +1.3147]。在这些已训练权重上，保留更多当前patch改善了成绩；64−完整patch为-0.2847，区间[-0.5948, +0.0212]跨0，不能宣布64个等价于完整patch或有稳定下降。同为4个当前token，patch4−原生Register4仍为−0.0257、区间[-0.4737, +0.3882]，不能把3024→4的下降归因于Register类型本身。这组只压缩当前scene K/V，未来均保持EMA原生4R/帧×8帧，动作始终4秒2Hz共8pose。ViT内部仍编码完整patch，池化发生在neck／DiT与Scorer读取前；没有延迟／显存实测，暂不能量化速度收益。


#### 当前视觉读出预算：未来保持EMA原生4R/帧

| 当前读出 | 当前scene K/V token数 | 正式navtest PDMS | Δ对A28 |
| --- | ---: | ---: | ---: |
| **A28：完整原生patch** | 3024 | [**94.0420**][r-GF-a28_repeat] | +0.0000 |
| 原生patch平均池化1个 | 1 | [**92.5637**][r-GF-a28_current_patch1] | -1.4783 |
| 原生patch平均池化4个 | 4 | [**92.8907**][r-GF-a28_current_patch4] | -1.1513 |
| 原生patch平均池化16个 | 16 | [**93.2535**][r-GF-a28_current_patch16] | -0.7885 |
| 原生4个Register | 4 | [**92.9164**][r-GF-a28_current_registers] | -1.1256 |
| 原生patch平均池化64个 | 64 | [**93.7573**][r-GF-a28_current_patch64] | -0.2847 |

**当前视觉读出预算的1／4／16／64个patch对照已补齐。** 正式PDMS依次为92.5637／92.8907／93.2535／93.7573；当前完整3024个patch的A28为94.0420，当前原生4个Register为92.9164。64−16为+0.5038，配对95%区间[+0.1702, +0.8641]；64−4为+0.8666，区间[+0.4447, +1.3147]。在这些已训练权重上，保留更多当前patch改善了成绩；64−完整patch为-0.2847，区间[-0.5948, +0.0212]跨0，不能宣布64个等价于完整patch或有稳定下降。同为4个当前token，patch4−原生Register4仍为−0.0257、区间[-0.4737, +0.3882]，不能把3024→4的下降归因于Register类型本身。这组只压缩当前scene K/V，未来均保持EMA原生4R/帧×8帧，动作始终4秒2Hz共8pose。ViT内部仍编码完整patch，池化发生在neck／DiT与Scorer读取前；没有延迟／显存实测，暂不能量化速度收益。

**V-JEPA2.1重跑接近首轮，DINOv2重跑有明显点估计下降。** V-JEPA2.1首次94.0718→重跑94.0657，变化-0.0061、区间[-0.3115, +0.2947]；DINOv2原生Register首次94.0391→重跑93.7801，变化-0.2590、区间[-0.6216, +0.0739]。两项重复差的测试log区间均跨0；DINOv2的点估计下降须保留，但尚未建立稳定退化。实际模型配置与各自首轮一致，首次和重跑分别保留，不取最大值代替重复结果。两组仍是同训练seed2重新训练；固定测试seed不能保证CUDA训练逐位重复，也不能在本次仅更新结果的核验中指定某个后端为分差根因。双端DINOv2 EMA的patch4 93.6368对两次原生Register分别低0.4023／0.1433，后一次的配对区间[-0.4563, +0.1798]跨0；原来的点估计方向仍保留，但幅度明显依赖选哪次训练作参照。

**双端V-JEPA2.1已有三次完整训练结果，尚未显示稳定超过A28。** 首次94.0718→第一次重跑94.0657→第二次重跑93.9822，全幅0.0896点。第三次−首次为-0.0896、区间[-0.3801, +0.2030]；第三次−A28为-0.0598、区间[-0.4988, +0.3482]，均跨0。首两次略高于A28、第三次略低，不能将微小点估计写成V-JEPA2.1必然更好。三次实际模型配置相同，均是训练seed2的重复，不是三个独立训练seed；固定测试seed也不等于严格确定性训练。

**双端冻结VAE明显低于现有A28视觉方案，不能与“仅未来VAE”混为一谈。** 新组合81.4411，相对A28为-12.6009、区间[-14.3465, -10.8841]；当前DINOv3 LoRA＋未来冻结VAE为93.7713，双端VAE相对它为-12.3302、区间[-13.9906, -10.6648]；双端DINOv3均冻结为92.5646，双端VAE相对它为-11.1235、区间[-12.7462, -9.5467]，三项区间均不跨0。新组训练末轮独立val已为77.9322，低分不只在训练后navtest出现。当前端同时从DINOv3语义patch＋LoRA换成冻结VAE的48维latent和可训练投影，未来也换为冻结VAE patch4；结果反映该双端配置在25轮A28配方下的整体效应，不能单独归因于未来VAE、取消EMA或参数量。已核对25轮／33,250更新、8节点成功退出、最终checkpoint及完整固定seed正式CSV；本次结果归档没有进一步隔离表征、优化或实现方面的原因。

**双端DINOv3规模对照已补齐：S／B／L／H+分别为93.5439／93.4319／94.0420／93.4925。** H+−L为-0.5495，136-log配对95%区间[-0.9404, -0.1715]不跨0；S−L为−0.4981、区间[-0.8531, -0.1476]，B−L为−0.6101、区间[-1.0918, -0.1461]。H+−S为-0.0514、区间[-0.4585, +0.3434]；H+−B为+0.0606、区间[-0.3860, +0.4965]；B−S为−0.1120、区间[-0.4769, +0.2393]，这三项区间均跨0。在当前A28固定配方和25轮预算下，L的这次成绩高于S／B／H+，S／B／H+之间尚未建立稳定排名，结果不随规模单调提高。这些实验同时更换当前骨干和EMA未来教师，目标宽度384／768／1024／1280、未来预测头及Scorer投影也随之适配；H+另使用官方SwiGLU。当前完整3024个patch、Q/V LoRA32、Proposal64、LR计划及训练轮数保持一致，但不是相同计算预算。因此不能只归因于当前编码器、参数量或EMA，也不能推广为更大的视觉模型普遍更差；配对区间不包含独立训练seed方差。


### 子表5：初始化Proposal数量

训练、val和正式测试均使用表中的候选数；H＋0.5D8、动作8pose、未来8帧32R、DINOv3 LoRA／EMA和Scorer输入保持A28配置。各组从头独立训练。

| Proposal数 | 正式navtest PDMS | Δ对A28 94.0420 | 状态 |
| ---: | ---: | ---: | --- |
| 64：A28主实验 | [**94.0420**][r-GF-a28_repeat] | +0.0000 | 已完成 |
| 16 | [**92.7522**][r-GF-a28_proposals16] | -1.2898 | 已完成；训测均16 |
| 32 | [**93.5364**][r-GF-a28_proposals32] | -0.5056 | 已完成；训测均32 |
| 128 | [**94.4177**][r-GF-a28_proposals128] | +0.3757 | 已完成；训测均128 |
| 256 | [**94.4870**][r-GF-a28_proposals256] | +0.4450 | 已完成；训测均256 |
| 128：独立重跑 | [**94.2674**][r-GF-a28_proposals128_repeat] | +0.2254 | 已完成；训测均128，仍为seed2 |

**Proposal256是当前全量navtrain的最高点估计94.4870。** 对64个A28为+0.4450，区间[+0.0878, +0.7780]；128首次94.4177、重跑94.2674，对64分别+0.3757／+0.2254，重跑区间[-0.1696, +0.6032]。128重跑相对首次为-0.1503，区间[-0.4817, +0.1715]；256相对128首次／重跑为+0.0692／+0.2195，区间分别[-0.2611, +0.3817]／[-0.0530, +0.4922]。128两次均高于64的点估计，但重跑对64的区间跨0，256对128的两项区间也跨0，目前不能建立稳定胜负；训练、val与测试的Proposal数分别一致，对应本地FP32延迟／显存实测已补齐，见Proposal推理耗时补测；收益需要结合推理成本评估。


2026-11-12部署的三组现均完成：navtrain Proposal256 [**94.4870**][r-GF-a28_proposals256]、Proposal128重跑[**94.2674**][r-GF-a28_proposals128_repeat]、trainval Proposal128 [**94.7908**][r-GF-a28_proposals128_trainval]。所有组训测候选数一致；trainval结果在下方数据规模表和第6节单列。原始部署与命令见[配置说明第26节](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/DRIVOR_ACTION_DIT_METHOD17_GAPFILL.md)。

<!-- A28_PROPOSAL_LATENCY_20261116_BEGIN -->
#### Proposal数量：本地逐模块推理耗时（2026-11-16）

本次计时使用各组已训练的最终checkpoint，Proposal16／32／64（A28主实验）／128首次／256分别独占本地GPU0–4，并行启动；每个worker分配互不重叠的4个CPU core，PyTorch线程数1。硬件均为A100-SXM4-80GB，FP32、batch1、逐场景seed2、原10步Joint采样及推理K/V缓存。五组使用同样10个真实navtest场景，完整模型先warm-up20轮，再测100轮（每场景10次）；模块计时另外预热5轮并测100轮。

完整推理从已驻留GPU的当前图像和ego特征开始，覆盖当前视觉编码、Joint Action/Register生成、Scorer打分和最终轨迹选择，至CUDA同步完成为止。数据读取/归一化、H2D、checkpoint加载、NAVSIM oracle与CPU导出另属测试管线，本表衡量模型本身的延迟。未来表征由Joint DiT生成，训练用EMA教师不参与本次前向。下表PDMS沿用已有12,146场景正式navtest，本次新增的是时间测量。

| Proposal数 | 已有正式PDMS | 完整推理均值±标准差，ms | P95，ms | 当前ViT含neck，ms | Joint DiT完整10步，ms | Scorer总计，ms | 峰值allocated，GiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 92.7522 | 881.98 ± 0.37 | 882.86 | 171.74 | 710.03 | 3.90 | 5.37 |
| 32 | 93.5364 | 1317.06 ± 10.87 | 1316.26 | 171.71 | 1139.55 | 4.58 | 5.44 |
| 64 | 94.0420 | 2191.89 ± 0.50 | 2192.30 | 171.97 | 2015.72 | 4.51 | 5.57 |
| 128 | 94.4177 | 4014.73 ± 1.44 | 4017.68 | 171.41 | 3838.81 | 4.20 | 5.84 |
| 256 | 94.4870 | 7646.93 ± 1.42 | 7649.99 | 171.68 | 7470.71 | 4.53 | 6.37 |

完整推理列为perf_counter墙钟时间，前后CUDA同步；模块列来自另外一轮CUDA事件测量。父模块已经包含其子项，不能重复相加。两轮对相同输入的选中轨迹逐位一致。峰值allocated包含完整agent的驻留参数与临时张量，不是nvidia-smi的reserved显存。

| 模块，CUDA事件均值ms | 16 | 32 | 64 | 128 | 256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 当前ViT含neck | 171.74 | 171.71 | 171.97 | 171.41 | 171.68 |
| 当前视觉neck，仅子项 | 0.12 | 0.12 | 0.12 | 0.12 | 0.12 |
| Ego编码 | 0.06 | 0.06 | 0.06 | 0.06 | 0.06 |
| Joint采样总计，含下列3项 | 710.03 | 1139.55 | 2015.72 | 3838.81 | 7470.71 |
| Joint场景K/V缓存构建 | 21.99 | 22.00 | 22.02 | 21.97 | 22.00 |
| Joint DiT网络10次forward合计 | 687.66 | 1117.08 | 1993.08 | 3815.70 | 7446.53 |
| Joint DiT网络平均每步 | 68.77 | 111.71 | 199.31 | 381.57 | 744.65 |
| Joint噪声、schedule、Euler及其他 | 0.38 | 0.46 | 0.61 | 1.14 | 2.18 |
| Scorer总计，含下列4项 | 3.90 | 4.58 | 4.51 | 4.20 | 4.53 |
| Scorer轨迹/Register输入投影 | 0.14 | 0.14 | 0.16 | 0.17 | 0.21 |
| Scorer四层Attention | 3.32 | 3.08 | 3.77 | 3.43 | 3.48 |
| Scorer各预测头 | 0.14 | 0.17 | 0.18 | 0.16 | 0.23 |
| Scorer融合、排序、选轨迹及其他 | 0.31 | 1.20 | 0.41 | 0.44 | 0.61 |

16个相对64个的完整推理耗时为0.40×；32个相对64个的完整推理耗时为0.60×；128个相对64个的完整推理耗时为1.83×；256个相对64个的完整推理耗时为3.49×。这些倍率基于同一节点上独占GPU的实测条件。

采用Proposal16/32/128的保存代码快照统一计时，保留各组实际测试配置；256的相关前向方法与该快照一致，64加载A28主实验权重，五组state_dict均strict=True完整恢复。[汇总CSV](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_proposal_inference_timing_20261116_213917/summary.csv) · [完整结果及统计](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_proposal_inference_timing_20261116_213917/results.json) · [配置、权重及输入核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_proposal_inference_timing_20261116_213917/manifest.json)。
<!-- A28_PROPOSAL_LATENCY_20261116_END -->

<!-- A28_PROPOSAL_DLC_LATENCY_20261116_BEGIN -->
#### Proposal数量：单机8卡DLC复测与本地对照（2026-11-16）

DLC `dlciuccuj5xkfcj7`：单节点分配8张卡及64 CPU，每组独占GPU0–4之一，并各绑定4个互不重叠的CPU核心；GPU5–7闲置。实际GPU为 **NVIDIA A100-SXM4-80GB**，CPU为 `Intel(R) Xeon(R) Processor @ 2.90GHz`，PyTorch `2.7.1+cu128`。

沿用本地同一份benchmark代码、源码快照、五组checkpoint以及10个真实navtest输入，文件SHA256核验后将运行环境、权重和输入全部放入节点本地磁盘。FP32、batch1、逐场景seed2、10步Joint采样、推理K/V缓存；先warm-up20次，再完整计时100次；另预热5次并进行100次模块计时，每场景各10次。

| Proposal数 | 本地完整推理均值±标准差，ms | DLC完整推理均值±标准差，ms | DLC−本地，ms | 相对差异 |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 881.98 ± 0.37 | 879.42 ± 0.79 | -2.56 | -0.290% |
| 32 | 1317.06 ± 10.87 | 1313.11 ± 0.51 | -3.95 | -0.300% |
| 64 | 2191.89 ± 0.50 | 2187.48 ± 0.62 | -4.41 | -0.201% |
| 128 | 4014.73 ± 1.44 | 4009.12 ± 0.88 | -5.61 | -0.140% |
| 256 | 7646.93 ± 1.42 | 7648.96 ± 1.70 | +2.03 | +0.027% |

| 模块均值，本地→DLC，ms | 16 | 32 | 64 | 128首次 | 256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 当前ViT含neck | 171.74→171.28 | 171.71→171.33 | 171.97→171.57 | 171.41→171.29 | 171.68→171.61 |
| Joint完整10步 | 710.03→704.63 | 1139.55→1137.63 | 2015.72→2012.11 | 3838.81→3833.56 | 7470.71→7473.19 |
| Joint K/V缓存 | 21.99→21.98 | 22.00→21.99 | 22.02→22.03 | 21.97→22.00 | 22.00→22.03 |
| Joint DiT网络10次forward | 687.66→682.25 | 1117.08→1115.19 | 1993.08→1989.46 | 3815.70→3810.41 | 7446.53→7448.99 |
| Scorer总计 | 3.90→3.84 | 4.58→4.50 | 4.51→4.07 | 4.20→4.26 | 4.53→4.54 |
| Scorer四层Attention | 3.32→3.30 | 3.08→3.07 | 3.77→3.38 | 3.43→3.45 | 3.48→3.51 |

| DLC模块，CUDA事件均值ms | 16 | 32 | 64 | 128首次 | 256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 当前ViT含neck | 171.28 | 171.33 | 171.57 | 171.29 | 171.61 |
| 当前视觉neck，仅子项 | 0.12 | 0.12 | 0.12 | 0.12 | 0.12 |
| Ego编码 | 0.05 | 0.06 | 0.06 | 0.06 | 0.06 |
| Joint采样总计 | 704.63 | 1137.63 | 2012.11 | 3833.56 | 7473.19 |
| Joint场景K/V缓存构建 | 21.98 | 21.99 | 22.03 | 22.00 | 22.03 |
| Joint DiT网络10次forward合计 | 682.25 | 1115.19 | 1989.46 | 3810.41 | 7448.99 |
| Joint DiT网络平均每步 | 68.23 | 111.52 | 198.95 | 381.04 | 744.90 |
| Joint噪声、schedule、Euler及其他 | 0.39 | 0.45 | 0.62 | 1.15 | 2.17 |
| Scorer总计 | 3.84 | 4.50 | 4.07 | 4.26 | 4.54 |
| Scorer轨迹/Register输入投影 | 0.12 | 0.13 | 0.13 | 0.16 | 0.22 |
| Scorer四层Attention | 3.30 | 3.07 | 3.38 | 3.45 | 3.51 |
| Scorer预测头 | 0.14 | 0.17 | 0.18 | 0.18 | 0.21 |
| Scorer融合、排序、选轨迹及其他 | 0.28 | 1.14 | 0.39 | 0.46 | 0.59 |

完整推理为CUDA同步后的墙钟时间；模块耗时为另外一轮CUDA事件测量，父项含其子项，不能重复相加。计时覆盖GPU驻留输入至当前视觉编码、Joint DiT、Scorer及最终轨迹选择；数据读取、H2D、权重加载、NAVSIM oracle及CPU导出另属测试管线。两轮选中轨迹逐位一致。本次补的是推理耗时，正式PDMS仍采用此前完整navtest成绩。

**复测结论：五组完整推理均值的差异均小于0.30%，本地与DLC得到相同的耗时规律。** 16／32／64／128组DLC分别快约0.290%／0.300%／0.201%／0.140%；256组DLC慢约0.027%。因此，本次计时没有显示出本地CPU进程使模型推理显著变慢；小幅均值变化不能单独归因到CPU。

本地32 Proposal组有一次 **1424.45ms** 的慢迭代，DLC最大值为 **1315.40ms**；标准差从 **10.87ms** 降到 **0.51ms**。对应中位数为1315.87→1313.26ms，说明DLC这组减少了长尾波动，但没有明显提高常规迭代速度。所有统计均保留完整100次测量，没有剔除该慢迭代，也不能仅凭它确定CPU是原因。

逐模块对照：当前ViT含neck稳定在约171–172ms，Joint K/V缓存约22ms，Scorer约3.8–4.6ms。Scorer64组相对降幅约9.82%，但绝对只减少0.44ms；对约2187ms的完整推理影响很小。主要成本仍来自Joint DiT的10次forward，Proposal增大时耗时接近线性上升。DLC上128和256个Proposal相对64个的完整推理分别为 **1.83×**、**3.50×**，与本地结论一致。

比较口径是GPU驻留输入至最终轨迹选择的模型推理；数据读取、H2D及NAVSIM oracle未计入，不能据此判断整条测试管线是否受CPU影响。完整推理和模块计时来自两个独立阶段，模块表用于定位成本，不能拿跨阶段均值严格相加。两边均为A100-SXM4-80GB、PyTorch2.7.1+cu128和同样的精度设置，模型权重、10个真实场景及benchmark代码均已核对一致。

![Proposal本地与DLC耗时对比](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_proposal_timing_single8_20261116_222355/local_vs_dlc_timing.png)

[对比CSV](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_proposal_timing_single8_20261116_222355/local_comparison.csv) · [逐模块对比CSV](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_proposal_timing_single8_20261116_222355/local_module_comparison.csv) · [完整对比核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_proposal_timing_single8_20261116_222355/local_comparison.json) · [DLC原始结果](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_proposal_timing_single8_20261116_222355/results.json) · [机器配置](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_proposal_timing_single8_20261116_222355/hardware.json)。
<!-- A28_PROPOSAL_DLC_LATENCY_20261116_END -->

### 子表6：每帧未来Register数量

当前与未来ViT内部均保留4个原生Register，只在未来EMA读出后逐帧平均成1／2个，不做时间池化或patch pooling。Proposal64、H＋0.5D8、动作4秒2Hz及未来8帧保持A28配方；加噪、未来监督和Scorer输入均使用同一缩减数量，Scorer投影宽度随之改变。

| 每帧Register读出 | 未来总token数 | navtest PDMS | Δ对A28 94.0420 | 排布 |
| --- | ---: | ---: | ---: | --- |
| 4个原生Register：A28 | 32 | [**94.0420**][r-GF-a28_repeat] | +0.0000 | 已完成 |
| 四个整体平均→1个 | 8 | [**94.0220**][r-GF-a28_register_avg1] | -0.0201 | 已完成，训测均每帧1个 |
| 四个原生Register平均→1个：独立重跑 | 8 | [**93.9654**][r-GF-a28_register_avg1_repeat] | -0.0766 | 已完成25轮及最终正式测试；训练seed2 |
| 前两个/后两个分别平均→2个 | 16 | [**93.8798**][r-GF-a28_register_avg2] | -0.1622 | 已完成，训测均每帧2个 |

两组训练及测试均固定seed2，独立从A28预训练初始化开始；前置训练配方不会传入。配置、启动命令及16节点排布见[现有配置说明第22节](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/DRIVOR_ACTION_DIT_METHOD17_GAPFILL.md#22-全量a28四个原生register平均为每帧12个2026-11-11)。子表复用主表条目，不额外计数。

**每帧未来Register数量的点估计不单调。** 4个94.0420、平均成2个93.8798、平均成1个94.0220；2−4为-0.1622、区间[-0.4835, +0.1557]，2−1为-0.1422、区间[-0.3917, +0.1364]。加噪、未来预测、监督与Scorer分别一致使用32／16／8个未来token，动作仍8pose。少量差值不证明等价，也不证明两个token比一个差的机制；DiT未来序列和Scorer投影同步改变，仍需训练重复及成本测试。

**每帧1个Register已完成两次训练，均接近A28。** 首次94.0220、重跑93.9654，重跑−首次为-0.0566、区间[-0.3382, +0.2048]；重跑−4R A28为-0.0766、区间[-0.4400, +0.2513]；重跑−每帧2R为+0.0856、区间[-0.2239, +0.3726]，三项均跨0。这是原生4个Register逐帧平均成1个、8帧共8个预测token，未来教师仍为EMA；不是永久冻结未来ViT。首次与重跑分别保留，未取最高分替代重复结果。


### 子表7：未来预测时间网格

动作始终4秒2Hz、8个pose。只改变未来分支；当前LoRA／未来EMA、H＋0.5D8、Proposal64及Scorer读取预测R保持，未来token数和投影宽度同步改变。

| 未来时间范围／频率 | 未来时间戳（秒） | 未来帧／总R | navtest PDMS | Δ对A28 94.0420 |
| --- | --- | ---: | ---: | ---: |
| 4秒2Hz：A28 | 0.5、1、1.5、2、2.5、3、3.5、4 | 8／32 | [**94.0420**][r-GF-a28_repeat] | +0.0000 |
| 4秒1Hz | 1、2、3、4 | 4／16 | [**93.9100**][r-GF-a28_future_4s1hz] | -0.1320 |
| 2秒2Hz | 0.5、1、1.5、2 | 4／16 | [**93.7108**][r-GF-a28_future_2s2hz] | -0.3312 |

4帧两组均未超过8帧A28；4秒1Hz比2秒2Hz高0.1993，配对区间跨0，不能宣布覆盖4秒稳定更好。相对A28还改变未来token数及Scorer投影输入，完整比较见5.10。

### 子表8：Diverse轨迹及配对未来监督数量

始终保留human；D2／D4从原D8源按slot顺序取前N条有效、非padding轨迹；新增D16／D32使用嵌套expanded_pool源，保留旧D8前缀，每条未来监督仍对应自身轨迹。轨迹Diverse项按有效条数平均后乘0.5；Proposal64、动作8pose及未来8帧32R保持。

| 监督范围 | 轨迹loss | 未来loss监督 | navtest PDMS | Δ对A28 94.0420 | 状态 |
| --- | --- | --- | ---: | ---: | --- |
| H＋D8：A28 | L1(H)＋0.5L1(D8) | H＋有效D8 | [**94.0420**][r-GF-a28_repeat] | +0.0000 | 已完成 |
| H＋D4 | L1(H)＋0.5L1(D4) | H＋有效D4 | [**93.8798**][r-GF-a28_diverse4] | -0.1622 | 已完成 |
| H＋D2 | L1(H)＋0.5L1(D2) | H＋有效D2 | [**93.1503**][r-GF-a28_diverse2] | -0.8917 | 已完成 |
| H＋D16 | L1(H)＋0.5L1(D16) | H＋有效D16，逐槽位配对 | — | — | 已提交；上限16，保留稀疏有效mask |
| H＋D32 | L1(H)＋0.5L1(D32) | H＋有效D32，逐槽位配对 | — | — | 已提交；上限32，保留稀疏有效mask |

**D2正式navtest为93.1503，相对D8 A28为-0.8917，相对D4为-0.7295。** 配对95%区间分别为[-1.2876, -0.4754]、[-1.0967, -0.3408]，均不跨0。本轮D2→D4→D8的点估计为93.1503→93.8798→94.0420；D2落后较明确，D4−D8为−0.1622、区间[−0.4764,+0.1320]仍跨0，不能宣布D8稳定优于D4。 配置和分项核验见5.11。

### 子表9：生成与Query L1对齐

| Action分支 | Register分支 | 未来loss | 最终navtest PDMS | Δ对A28 |
| --- | --- | --- | ---: | ---: |
| Flow生成 | Flow生成 | vMSE | [**94.0420**][r-GF-a28_repeat] | +0.0000 |
| Flow生成 | Query直接对齐 | 干净特征L1 | [**93.8044**][r-GF-a28_register_query_l1] | -0.2376 |
| Query直接对齐 | Flow生成 | vMSE | [**93.8881**][r-GF-a28_action_query_l1] | -0.1539 |
| Query直接对齐 | Query直接对齐 | 干净特征L1 | [**93.8164**][r-GF-a28_both_query_l1] | -0.2256 |

**Query对齐三组没有建立优于A28的证据。** Register Query为93.8044、Action Query为93.8881、双Query为93.8164；相对Flow／Flow A28分别-0.2376、-0.1539、-0.2256，配对区间[-0.5672, +0.0625]、[-0.4331, +0.1191]、[-0.5955, +0.0909]均跨0。Action Query−Register Query为+0.0837、区间[-0.2816, +0.4662]；双Query−Action Query为-0.0717、区间[-0.4215, +0.2360]，也不能建立三组间稳定排名。改动不止输入是否加噪：对齐支路使用可学习query、timestep=0和直接输出；Register Query同时把未来loss由vMSE改为干净特征L1，loss量级不能与原A28直接比较。双Query结构上只做一次DiT前向，混合模式仍为生成支路执行10步；尚无这些新Query配置的实际耗时测试，不能套用此前Proposal Flow配置的测时数字。

### 注意力mask对照：全量navtrain，保留未来及Scorer输入

| Self-attention mask | Action读Register | Register读Action | 正式navtest PDMS | Δ对A28 |
| --- | --- | --- | ---: | ---: |
| A28默认 | 否 | 是 | [**94.0420**][r-GF-a28_repeat] | +0.0000 |
| 双向可见 | 是 | 是 | [**94.0517**][r-GF-a28_bidirectional] | +0.0097 |
| 双向隔离 | 否 | 否 | [**93.9642**][r-GF-a28_block_diagonal] | -0.0778 |

**双向隔离mask为93.9642，与默认94.0420接近。** 隔离−默认为-0.0778、区间[-0.3681, +0.1926]；双向可见为94.0517，隔离−双向为-0.0875、区间[-0.3865, +0.2036]。默认是Action不读Register、Register读Action；隔离把两个交叉块都关掉，双向则都打开。这三组仍预测未来并把预测Register送入Scorer，因此隔离组不能当成A27（Scorer不读未来）或无未来baseline，也不能单凭总分相近证明未来已学到相同程度的轨迹条件信息。


### 半量navtrain与trainval：A28数据规模对照表

已完成的半量和trainval两项保持A28网络及任务loss，改变训练范围。另列本次trainval Proposal128：保持128候选navtrain组的模型，扩大到trainval。Δ仍相对上表全量navtrain、64候选主实验 **94.0420**；场景数和25轮的优化步数同时变化。

| 实验／训练范围 | 训练场景 | 25轮更新数 | navtest PDMS | Δ对全量A28 |
| --- | ---: | ---: | ---: | ---: |
| A28半量navtrain复现 | 42,555 | 16,625 | [**93.2537**][r-H-a28-reproduction] | -0.7883 |
| A28全量trainval复现 | 103,288 | 40,350 | [**94.7841**][r-GF-a28_trainval] | +0.7421 |
| A28全量trainval Proposal128（[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_proposals128_trainval.yaml)） | 103,288 | 40,350 | [**94.7908**][r-GF-a28_proposals128_trainval] | +0.7488 |

trainval包含原val场景，其轮末val只作训练子集监测；表中PDMS仍来自独立navtest。历史版本及原分组的详细分析继续保留在后续章节。


### 冻结未来DINOv3：再次重跑已续接（2026-11-09）

前次正式navtest为 **94.1366**，当前A28 EMA主实验为 **94.0420**，差 **+0.0946**；不是90.14。两份结果均核对12,146个有效、唯一场景。已有配对95%区间跨0，仍需重复训练检查稳定性，不能把单次较高分数认定为冻结必然更好。

本次继续使用全量navtrain 85,109场景、独立val 18,179场景、预训练原Action-DiT＋原continuous RoPE、H＋0.5D8、25轮及64卡全局batch=64。当前DINOv3 ViT-L的Q/V LoRA继续训练；未来ViT是初始化时复制并合并LoRA的独立固定副本，`teacher_mode=frozen`，取原生4个Register/帧，预测Register继续送进Scorer。这不是实时共享当前ViT或patch pooling。已将实际训练/测试启动配置与前次保存配置逐项核对，Agent、Trainer和DataLoader一致；保留关闭DiT梯度检查点、教师batch=32及推理K/V缓存的加速设置。

新run为 `gapfill_a28_frozen_future_repeat_seed2_20261109_002556`，使用独立目录，从头训练、不恢复前次checkpoint。训练seed=2，模型采样按2＋global rank；最终测试仍为逐场景seed=2／FP32。相同训练seed的重复不等于新增独立训练seed，当前CUDA数值执行设置保持原配方。

已在 `dlc18onp57b25zc1` 的8个节点安装并核对续接程序，完成条件是 `gapfill_a28_vjepa21_both_ema_patch4_seed2_20261107_222940` 全部8节点成功退出且最终navtest完整。截至2026-11-09 10:36，该前置实验已完成94.0718，冻结未来DINOv3复跑已接棒训练，尚无本次正式测试成绩。 后续截至2026-11-10 10:00，冻结复跑已完成正式测试93.9632，H＋0.5D4已接棒；结果及比较见5.9。独立DLC原入口的保留截止最初延长到 **2026-11-12 00:31（北京时间）**；2026-11-09又将H＋0.5D4续在冻结复跑之后，原入口截止进一步延长到 **2026-11-13 01:30（北京时间）**。续接自身完成后保留24小时；最新七组排布见[配置说明第15节](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/DRIVOR_ACTION_DIT_METHOD17_GAPFILL.md#15-a28-proposal数未来时间网格与diverse轨迹数消融2026-11-09)。

实际续接启动命令（每节点执行一次，节点编号由DLC提供）：

```bash
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_frozen_future_repeat_20261109_002556/a28_frozen_future.command.sh
```

[训练配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_frozen_future.yaml) · [冻结教师配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_a28_frozen_future.yaml) · [启动配置核对](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_frozen_future_repeat_20261109/launcher_validation.json) · [8节点续接核对](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_frozen_future_repeat_20261109/queue_verification.json)。尚无本次正式测试分数；前次94.1366继续保留。


### 仅human、无未来baseline：补齐D8轨迹监督对照（2026-11-08）

这组补齐同配方的单human轨迹baseline：**全量navtrain、预训练原Action-DiT＋原连续RoPE、当前DINOv3 ViT-L Q/V LoRA、仅human物理X-L1、无整个未来分支**。每场景仍生成64条候选，human在候选中选最近的一条回归；仅1条GT监督不意味着只生成1条候选。总loss为`L1(H) + Lscore`，不读D8轨迹、未来RGB、Register目标或EMA教师。Scorer保持当前Scene＋detach轨迹输入。

保持当前A23的85109 train／18179独立val、25轮33250步、global batch64、2e-4及相同warmup/cosine、BF16训练、FP32验证、DiT不重算、推理K/V缓存、10步Euler和现有数值后端。训练在模型创建前seed2，首步前按2＋rank抽样；正式navtest逐场景seed2／FP32。未改为严格确定性训练，以保持当前A23的执行设置。

[训练配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_human_only_no_future.yaml)继承当前A23；[Agent配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/common/agent/drivoR_gapfill_a28_human_only_no_future.yaml)只关闭D8，并改用`DrivoRActionDiTXL1Agent`，避开DiverseGT入口无条件添加的D8读取器及其loss诊断。3次实际启动器配置解析、2项小模型行为／梯度检查通过；验证不产生NAVSIM成绩。检查确认不提供任何D8／未来字段仍可训练，总loss确为human L1＋评分loss，模型初始state_dict与同seed A23逐位相同。

已续接到 **`dlcqj93bfsea2kzc`**，8个节点均已激活。前序D8权重1.0训练、seed2 navtest已完成，已在8个节点启动；实际[命令文件](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_human_only_no_future_20261108_205240/a28_human_only_no_future.command.sh)、[续接计划](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_human_only_no_future_20261108_205240/plan.json)与[8节点回执](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_human_only_no_future_20261108/activation_receipts.json)已落盘，代码使用固定源码快照。待结果完成后填入本页主表和未来监督子表，不填写估计PDMS。

同配方训练后自动测试命令（8节点×8卡DLC）：

```bash
DRIVOR_RUN_ID=gapfill_a28_human_only_no_future_seed2_run1 \
bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_gapfill_train_eval.sh a28_human_only_no_future
```

直接比较本组→A23得到D8轨迹监督的贡献；A23→A29／A30比较仅human未来分支，A23→A27／A28比较H＋D8未来分支。现有随机DiT＋无RoPE／学习PE的仅H、无未来92.9005保持独立，不能替代本组的预训练原RoPEbaseline。

### 最新三项结果与A27重跑审计（2026-11-08 19:48）

| 新完成实验 | 固定seed2/FP32 navtest | 对照 | 差值 | 136-log配对95%区间 |
| --- | ---: | --- | ---: | --- |
| A27第二次重跑：未来仅辅助，Scorer不读R | [**93.6870**][r-GF-a27_repeat] | 上次A27 94.1242 | -0.4372 | [-0.7777,-0.1170] |
| A28：D8轨迹loss权重0.5→1.0 | [**93.9214**][r-GF-a28_d8_weight1] | A28 94.0420 | -0.1206 | [-0.4651,+0.2138] |
| 双端DINOv2 EMA：未来原生patch池化4个 | [**93.6368**][r-GF-a28_dinov2_ema_patch4] | 双端DINOv2 EMA原生R 94.0391 | -0.4023 | [-0.7494,-0.0725] |

三组均已核对25轮、33,250次optimizer与EMA更新（各组实际教师模式适用）、8节点成功退出及12,146个有效、唯一navtest场景；最终权重、逐场景seed2、FP32协议一致。新结果并列保留，未覆盖上一轮A27。

**A27不能再被单次94.1242概括为“不读Register更好”。** 同配方第二次93.6870，比最新A28低0.3550；第一次则高0.0822。两次A27相差0.4372，固定权重测试log配对区间不跨0，但区间不包含训练重复的方差。两次同seed的A28只差0.0111，不能据此假定A27也有同等稳定性。

**D8轨迹权重1.0没有显示收益。** 93.9214相对A28为−0.1206，区间跨0；仅将轨迹项从H＋0.5D8改为H＋1.0D8，未来H/D8监督及Scorer输入保持。不能从单次结果宣布1.0必然更差。

**双端DINOv2 EMA由原生Register改为patch4，本次下降0.4023。** 两组同为当前DINOv2 LoRA、未来DINOv2有效权重EMA、预训练原DiT与原RoPE、384×384，每帧4个1024维目标；只改未来读出。该差值的固定权重测试log区间不跨0，是比混合“当前DINOv3＋冻结未来DINOv2”的比较更直接的读出消融。DINOv3 EMA原生R→patch4为−0.1007，旧随机／学习PE配方DINOv3为+0.0249，因此pooling效果依赖编码器与配方，不能概括为patch普遍更好或更差；训练重复仍未覆盖。

**A27这次93.6870，上次当前配方94.1242，下降0.4372；目前最有证据的解释是：训练从早期开始走向不同的数值轨迹，得到不同LoRA、DiT和Scorer权重，最后在navtest的可行驶区域与进度上表现更差。没有发现A27被改成另一套模型或漏固定测试seed。默认CUDA/Flash Attention反向的非确定性是已验证、与分叉现象相符的机制，但尚未完成确定性重训，不能把0.4372全部量化归因于它。**

这里的“上次”是11月4日启动、11月5日测试的当前A27。历史10月A27固定seed补测为93.7682，本次相对历史只低0.0812；不能把历史配方和上次当前配方混成同一次训练。当前两份A27都保留最终last.ckpt，不按测试结果挑选轮次。

**固定种子发生在模型创建之前。** [训练入口第149行](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/run_training.py:149)先调用`pl.seed_everything(cfg.seed, workers=True)`，本次cfg.seed=2；[第161行](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/run_training.py:161)才`instantiate(cfg.agent)`创建模型。模型与DDP准备完成、首个训练step之前，[on_train_start](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/training/agent_lightning_module.py:118)再调用`seed_model_randomness(2, global_rank)`，将Python/NumPy/Torch/CUDA的模型抽样seed设为2＋rank。模型参数不会在此重建。也就是说：各卡先以同一seed2初始化，再以seed2…65产生不同训练噪声；Sampler仍使用共享seed2。两次A27的64个rank日志均与此顺序一致。trainval入口也复用同一训练main。该顺序没有“先随机创建模型、再补固定种子”的问题，但没有开启严格CUDA确定性。

**Scorer的预测输入均已detach。** [Register评分入口](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit_register/model.py:81)对`proposals`和`predicted_registers`分别`detach().float()`之后才投影／融合；[基础评分入口](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit/model.py:131)还会detach传给Scorer头的轨迹。A27不输入Register，A28输入的是detach后的预测Register。梯度检查点只包住DiT block，不会重新接通评分输入的计算图；加载checkpoint也仍使用上述forward路径。当前Scene／ego及Register评分投影、融合模块没有因此被冻结，`loss_score`仍训练Scorer和当前Scene分支；未来loss仍训练未detach的原始预测Register。故“评分输入detach”并不等于评分loss不能间接改变共享当前ViT及后续候选。

本次[11项梯度与checkpoint恢复检查](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a27_repeat_audit_20261108/scorer_detach_tests_single_thread.log)全部通过，覆盖DiT梯度检查点开／关、Scorer不读R以及flatten／project两种Register融合、H＋D8训练和权重保存恢复。单独反向评分loss时，DiT及未来Teacher参数无梯度，当前Scene neck和Scorer有梯度；单独反向未来loss时，共享DiT与当前视觉LoRA有梯度，Scorer和Teacher无梯度。这些是调用实际forward／loss的小模型CPU梯度边界验证，不作为NAVSIM性能结果。

**实际配方和执行核验：** 两次保存的Agent、训练、runtime、DataLoader配置逐项相同；train_test_split、train_logs、val_logs内容哈希相同，实际85,109 train＋18,179 val。64个rank均记录初始seed2和模型seed=2＋rank；都从`Training checkpoint: None`开始。DiT均加载816/820预训练张量（I/O保持随机），hidden256、30层、24×128注意力、原连续RoPE、Action在前和单向mask；当前DINOv3 LoRA32、未来DINOv3原生R32、EMA decay0.999、batch32；H＋0.5D8及未来vMSE，Scorer不读R。

两组每轮D8有效数、缺失率和未来GT数相同，缺失率均为0；未来有效帧占比最大差仅1.19e-7，时间均值最大差6.10e-5，属于全卡float32归约可出现的量级。EMA均实际更新33,250次；1,034份AdamW参数状态均走完33,250步，末尾LR为0，两份state_dict键、形状、dtype完全相同。当前DINO冻结基座368个张量、EMA非QKV部分345个张量逐位相同；LoRA、DiT和Scorer已训练权重均不同。由此排除误resume、漏训练参数、提前结束或换掉视觉基座这些解释。

**LR和加速没有偷偷换配方：** 两次665个TensorBoard LR＋1,351个rank0进度LR均与同一保存日程吻合：前3,325步warmup到2e-4，之后29,925步cosine降到0。训练bf16-mixed、DDP64卡、DiT梯度检查点关闭、推理K/V缓存开启均相同；gradient_clip_val均为0。可恢复的11月6日与11月7日源码差异是SAM/V-JEPA双端支持分支，DINOv3 EMA、Action/Register DiT、LR与训练入口的相关路径没有新改动。11月4日运行未保存完整源码快照，亦未保存所有输入缓存的内容哈希；因此这里只报告“未发现影响A27的代码改动”，不声称已逐字证明两次所有依赖和缓存完全相同。

**另一个尚未封死的复现接口是数据顺序。** [SceneLoader](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/common/dataloader.py:31)以未排序的`list(data_path.iterdir())`建立log和token的插入顺序，[Dataset](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/training/dataset.py:147)直接保存该token顺序；同一Sampler seed只固定索引置换，不能保证文件系统返回顺序改变后索引仍对应同一场景。两次数据名单相同、首batch loss相同，但旧运行未保存实际token序列和每batch指纹，因此不能完全排除后续样本映射差异。这里是代码中确实存在的复现缺口，并非已证明本次发生过顺序改变；和已验证的非确定性反向应分别排查。

**分叉发生在训练早期，而不是最后测试。** rank0第1步四项loss在日志精度下相同：总158.349、轨迹71.321、未来75.5983、Scorer11.4294。下一条记录第25步总loss已是2292.26／2277.75；第50步两次都约3.26万，第100步357.676／559.355。没有第2—24步日志，不能指定最先分叉的那一步。两组都有较大初期尖峰，随后收敛；不是这次新出现的NaN或训练失败。无梯度裁剪、未来平方误差及离散best-of-K/GT匹配可能放大小扰动，这是机制推断，并未单独测出它们各自的贡献。

**为什么固定seed仍会不同：** `seed_everything`和`seed_model_randomness`固定抽样，不强制CUDA归约/反向按同一顺序运算。当前入口未设置`torch.use_deterministic_algorithms(True)`或Trainer确定性选项；ActionDiT自注意力和视觉cross-attention调用`F.scaled_dot_product_attention`，由PyTorch选择后端。在此前真实训练场景、64候选、3024视觉patch、30层24×128的探针中，同输入同seed的前向输出和loss逐位相同，重复反向梯度却不相同（相对L2约0.00124）。独立强制Flash后端的cross-attention探针同样复现Q梯度差；开启严格确定性后，原future loss的重复反向和检查点开/关梯度一致。重复GT索引的future loss输出梯度10次一致，把索引提前转FP32仍不能消除全模型梯度差，不能把问题误报成GT gather写错。该探针是数值复现证据，不是新PDMS实验，也不等于已证明实际两次训练每个kernel相同。固定seed且前向可重复，与反向完全确定，是两个条件。

### 两次A27：loss、LR与val到底差多少

| 核对项 | 上次A27 | 本次A27 | 本次−上次 |
| --- | ---: | ---: | ---: |
| 末轮总loss | 1.260213 | 1.253960 | -0.006253 |
| 末轮轨迹loss | 0.408927 | 0.408443 | -0.000484 |
| 末轮未来loss | 0.065004 | 0.063962 | -0.001042 |
| 末轮Scorer loss | 0.786281 | 0.781555 | -0.004727 |
| 最高val PDMS（均第21轮） | 93.0457 | 92.9290 | -0.1167 |
| 第25轮val PDMS | 92.8121 | 92.8601 | +0.0480 |
| 末5轮val均值 | 92.8935 | 92.8331 | -0.0605 |
| 最终navtest PDMS | 94.1242 | 93.6870 | -0.4372 |

**loss没有显示整体训练变坏，val也没有复现navtest那样的大幅下跌。** 本次末轮各项loss略低，末5轮val均值只低0.0605，末轮val反而高0.0480。best-of-K训练loss关注候选覆盖，Scorer监督loss是指标回归，都不等于最终选中轨迹的PDMS；EMA未来loss的目标还随当前LoRA更新，较小的未来loss也不能视为固定教师下更准。图中的val是训练期间18,179场景FP32验证，未按场景重置预测噪声；正式navtest则是12,146场景、相同逐场景seed2，两者不能混为一条曲线。

末5轮val的64候选最佳oracle PDMS反而99.2624→99.3394；候选平均78.3464→78.2244，选择regret 6.3594→6.5013，top5命中率24.1623%→21.1524%。这更像候选分布和排序的联合变化，而非生成器完全不会给好轨迹。val诊断包含DDP补齐样本，并采用该轮噪声；没有两份最终navtest的全部候选oracle缓存，不能将val的0.1419 regret变化当成0.4372 navtest差值的精确因果分解。

正式navtest分项：NC −0.0947、DAC −0.3376、EP −0.4537、TTC −0.0988、Comfort 0.0000。按真实PDMS公式作对称代数分解，NC×DAC门控贡献−0.3009、EP贡献−0.1105、TTC贡献−0.0257，合计−0.4372；这是评分记账，不是训练因果。DAC上有92个场景由通过变失败、51个相反，净多41个失败；本次下降集中在可行驶区域与进度，不能说成单纯未来loss变大或TTC崩溃。

### 当前结论与最小验证

A27两次结果分别高于A28 0.0822、低于A28 0.3550，未来辅助监督相对无未来A23也从+0.2903变为−0.1469。**当前数据不能支持“Register不适合进入Scorer”的稳定结论，也不能仅凭本次低分反过来宣布必须输入Scorer。** A28同seed两次很接近，A27却明显分叉；两次训练样本不足以估计整个配方的方差。“L版与原DiT一定结论相反”也须暂缓，原DiT同配方重复本身就会改变消融增量方向。

最有针对性的下一步是在相同源码、官方权重、输入缓存和rank0前若干batch上比较**训练进程的初始权重、输入/noise/time、loss、梯度及optimizer后参数的指纹**，分别跑默认/严格确定性，定位首次分叉。本次已补齐可重建版本的完整CPU初始化检查，详见下节；历史训练未保存初始权重，不能用本次重建代替历史指纹。随后A27和A28各做配对重复训练，增加独立训练seed。最终推理继续统一scene-seed2。若要直接判定评分器的贡献，还须固定同一份候选集合测Scorer，或缓存最终navtest候选oracle；不能把独立重训后的分差全部归为Scorer输入作用。本次没有修改正在运行的代码或实验设置。

[交互loss／LR／val曲线](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a27_repeat_audit_20261108/curves/interactive.html) · [四页PDF](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a27_repeat_audit_20261108/curves/a27_comparison.pdf) · [第10—25轮及A28/A23对照](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a27_repeat_audit_20261108/curves/late_training.png) · [早期batch尖峰](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a27_repeat_audit_20261108/curves/early_training.png) · [原始125个epoch数据点](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a27_repeat_audit_20261108/curves/epoch_metrics.csv)。

![两次A27训练loss、LR、轮末val](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a27_repeat_audit_20261108/curves/overview.png)

![A27候选质量与评分选择曲线](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a27_repeat_audit_20261108/curves/proposal_quality.png)

[两次实际配置、种子、源码差异](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a27_repeat_audit_20261108/comparison.json) · [checkpoint与optimizer核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a27_repeat_audit_20261108/weight_comparison.json) · [分项记账及val候选诊断](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a27_repeat_audit_20261108/diagnostics.json) · [既有真实形状反向／Flash探针](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_family_reproduction_audit_20261105/gpu_probe.json)。

### A27完整模型初始化与种子顺序专项检查（2026-11-09）

**结论：两次A27保存的配置均为seed=2；入口先固定全局种子，再创建完整Agent及全部模型分支，训练开始时才按2＋rank重设训练随机流。没有发现一部分模型在第一次固定种子前创建、另一部分在之后创建的情况。** 本次不仅检查入口，还调用真实训练main直到完整模型及Lightning封装构造完毕，跟踪每个`nn.Parameter`的创建时机；使用真实本地DINOv3和Action-DiT预训练权重，运行在CPU，随后在数据集/Trainer构造前停止。这是初始化审计，不是训练或NAVSIM性能实验。

实际调用链是`run_training.main → instantiate(cfg.agent) → DrivoRActionDiverseRegisterAgent → DrivoRActionDiverseRegisterModel`。父Agent显式调用`AbstractAgent.__init__`，不会先创建一套原始DrivoR模型再替换。Diverse模型继承Register模型的构造函数，不在forward中补建分支。

| 实际先后顺序 | 创建或加载的内容 | 最终参数张量数 | 相对种子的时机与初始化方式 |
| --- | --- | ---: | --- |
| 1 | 全局Python、NumPy、Torch及CUDA随机流 | — | [run_training.py:149](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/run_training.py:149)调用`pl.seed_everything(2, workers=True)` |
| 2 | 当前DINOv3 ViT-L原生骨干 | 343 | 第161行才实例化Agent；[视觉构造函数](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit/dinov3_image_encoder.py:121)先建完整ViT，再严格加载官方权重；保留的骨干参数均在seed后创建，随后冻结 |
| 3 | 当前ViT的24层Q/V LoRA | 96 | [LoRA注入](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit/dinov3_image_encoder.py:129)发生在骨干加载后、构造函数内；rank32的A矩阵Kaiming初始化，B矩阵全零，均在seed后 |
| 4 | 视觉neck及ego编码 | 2＋2 | neck为1024→256，ego为11→256；均在完整模型构造函数内随机初始化 |
| 5 | Action-DiT及action/time/head模块 | 820 | [基础模型构造](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit/model.py:72)创建后加载816/820预训练张量；action_encoder/head的4个I/O张量保留seed后的随机初始化 |
| 6 | 轨迹投影、四层Scorer attention及六个评分头 | 108 | [基础Scorer构造](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit/model.py:94)在DiT之后完成，均为seed后的随机初始化，不加载原DrivoR完整checkpoint |
| 7 | 未来EMA ViT-L | 343 | [Teacher构造](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit_register/teacher.py:26)在Register模型构造函数内deepcopy当前ViT，合并Q/V的W＋B@A后冻结；不会重新随机初始化一个未来ViT。此时B=0，初始有效权重对应已加载的原生骨干 |
| 8 | Register输入/输出层及两组embedding | 6 | [Register DiT构造](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit_register/dit.py:53)复用已加载的Action-DiT模块；新增1024→256、256→1024和未来时间/slot embedding，全部在seed后随机初始化 |
| 9 | Lightning封装、数据集、DataLoader、Trainer/DDP | — | 完整Agent返回后才构造；A27无`register_score_projection`和`score_fusion`，无Lazy/未初始化参数；optimizer和EMA update只操作已有参数 |
| 10 | 首个训练step前重设模型随机流 | — | [on_train_start](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/training/agent_lightning_module.py:118)使用`seed_model_randomness(2, global_rank)`，不重建/重初始化模型 |

两次真实日志各有64条`Global Seed set to 2`、64条`Building Agent`、64条`Building Lightning Module`及64条`Model RNG`。11月4日最早全局seed日志为01:56:00，rank随机流日志开始于01:57:59；11月7日分别为16:28:01和16:29:57。两个运行的所有rank均为base_seed=2、process_seed=2＋rank，即2…65。`on_train_start`只重设Python/NumPy/Torch/CUDA的抽样随机流，保留`PL_GLOBAL_SEED=2`；train/val DataLoader另有各自seed2/3的Generator，DistributedSampler仍使用共享seed2。并非先按rank初始化不同模型再同步。

**完整参数追踪结果：** 共1,720个参数张量、822,374,409个标量，其中1,034个可训练张量、216,066,057个可训练标量。1,720/1,720的创建阶段均为“全局seed之后、rank重设之前”，记录的`torch.initial_seed()`全部为2；入口依赖导入阶段创建的Module为0，模型附属的种子前参数为0，未初始化参数为0。静态扫描Action-DiT/Register/Lightning相关32个源文件，没有发现forward或训练hook中补建这些Linear/Parameter/LoRA/Teacher的调用；Scorer oracle的延迟初始化只加载指标缓存与计算函数，不是训练网络的延迟创建。

| 使用同一A27配置和真实官方权重重建 | 1,720个参数的SHA256比较 | seed前/未初始化参数 |
| --- | --- | --- |
| 当前代码，第1次 | 比较基准 | 0 / 0 |
| 当前代码，第2次独立进程 | 全部逐位相同 | 0 / 0 |
| 11月7日20:35保存的完整源码快照 | 与当前代码全部逐位相同 | 0 / 0 |

三次完整参数指纹相同：`849e4943b0f8f55ebf7597d13b63abce2e22f9e37dd796283a17837abae6370c`。因此可重建版本中不存在“漏设初始化种子”或“新代码额外消耗随机数，导致A27后续层初始化变了”的证据。种子是模型构造前统一设置一次，各子模块顺序消耗随机数；它不是每个子模块单独重新设2。更换架构/插入随机模块可能改变后续初始化，但本次上述三个完整构造的所有参数一致。

**历史证据边界：** 11月4日和11月7日的A27启动命令均引用当时的工作目录源码，运行目录只保存Hydra配置，并未保存完整不可变源码或训练前checkpoint。这里使用的11月7日快照晚于16:28的A27启动时间；它只能支持相邻版本的复核，不能冒充那次实际执行的源码快照。可取回的10月31日、11月6/7/8/9日训练入口内容哈希相同，真实两次日志的设种子顺序也一致，但仍不能直接宣布历史初始权重逐位相同。第1步loss仅在日志精度下相同，同样不能替代初始权重指纹。

**对94.1242→93.6870（−0.4372）的解释：** 当前证据不支持“有模型分支在固定种子前初始化”作为原因。固定seed只能固定随机抽样，不能保证默认CUDA/Flash反向严格确定；此前非确定性反向探针仍是已验证机制，数据集未排序的token顺序仍是另一个未封闭接口。历史未保存逐batch输入/noise/time/梯度指纹，尚未定位实际训练首次分叉，不能将全部掉分唯一归因于任何一个机制。本次不修改生产训练代码或正在运行的DLC。

[完整初始化核验与历史日志摘要](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a27_initialization_order_audit_20261109/initialization_comparison.json) · [逐参数创建时机与指纹](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a27_initialization_order_audit_20261109/live_first.json) · [CPU审计脚本](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a27_initialization_order_audit_20261109/probe_full_initialization.py)。

### 全量A28目前能支持哪些结论：Scorer与EMA分别判断

**更新后：A27同配方两次重跑已出现评分输入增量方向反转，不能确认未来仅辅助监督优于进入Scorer；独立冻结未来DINOv3与EMA仍接近，尚不能宣布EMA没有价值。** 以下都对当前A28再次复现94.0420比较，不混用历史A28 94.2847。

1. **保留未来训练与给Scorer输入Register是两个问题。以下为上次A27 94.1242的配对观察；最新A27重跑93.6870已使方向反转，不能继续作为稳定结论。** 当前A23无未来93.8339→A27未来仅辅助94.1242→A28再输入Scorer94.0420。辅助监督提高+0.2903，加入评分输入反而变化−0.0822；A28整体仍比无未来高+0.2081。三项差值的136-log配对95%区间分别为[−0.0086,+0.5876]、[−0.4173,+0.2691]、[−0.1113,+0.5252]，均未涵盖独立训练方差。因此A27是值得优先复验的候选，不能直接说未来分支或Register评分必然有害。
2. **评分输入的历史响应确实变了，不能把反差抹掉。** 历史A27→A28为+0.5164，当前为−0.0822；响应变化−0.5987，固定权重的配对区间[−1.0334,−0.1520]不跨0。可是新旧监督与执行不完全一致：旧A23/A27/A28有161个场景缺D8，当前补齐1,271条；LR计划85,000→85,109；加速及默认CUDA反向仍有数值复现差异。这些已确认变化否定严格同条件复现，但尚未量化哪一项造成约0.60分的响应差。不能简单归因于测试种子、漏AdaLN或某个单一加速开关。
3. **未来教师的三种模式不能统称“关闭EMA”。** EMA A28为94.0420；独立冻结未来DINOv3两次为94.1366／93.9632，对A28分别+0.0946／−0.0788，区间均跨0；重跑下降0.1734，不能仅取首轮正增量；实时共享当前ViT为93.8786，−0.1634，区间[−0.4584,+0.1283]。实时共享目标随当前LoRA每步改变，永久冻结目标不改变，两者都在no-grad下编码。历史半量共享模式也比其EMA基线低0.2897，方向与本次共享模式一致。旧全量随机DiT＋学习PE＋patch4的独立冻结下降0.3225，与本次预训练＋原RoPE＋原生Register不是同一配方。双端冻结则为92.5646，比当前A28低1.4775，不能由未来可冻结推出当前视觉也不需要训练。
4. **代码层面的含义与机制假设分开。** Scorer消费的是候选的预测Register，经detach投影后与轨迹融合，图像重建目标不直接保证候选间安全排序的信息更好。Scorer直接通过Register回传的梯度被切断，但当前Scene分支仍接收评分梯度，因此A27/A28独立重训后连生成器及当前视觉都可能不同，不能把最终分差全部解释成固定候选上的评分质量。固定教师减少目标漂移、EMA改善当前与未来特征的对齐，是两种可能的取舍，尚未实测哪项支配最终PDMS。
5. **最有针对性的下一步是补齐Scorer×教师模式的交叉对照。** 现有EMA＋Scorer读R、EMA＋不读R、冻结未来DINOv3＋读R；缺“冻结未来DINOv3＋不读R，但保留未来预测和loss”。不能把A27的+0.0822与冻结组的+0.0946直接相加。A28已有两次同训练seed复现，只差0.0111；A27的同条件重复现已完成，93.6870与上次94.1242差0.4372；冻结未来DINOv3同seed重复也已完成，94.1366→93.9632相差−0.1734；需先确认数值复现性并增加独立训练seed，再决定默认评分输入与教师更新方式。

[当前/历史Scorer收益、三种教师模式与最新A28的逐场景配对核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261107/a28_scorer_ema_analysis.json)。区间按136个真实navtest log重采样10,000次、seed2，只描述指定checkpoint的测试集不确定性，不是跨训练seed的稳定性证明。

以下八组曲线保留11月7日的历史比较，其中A27为首轮94.1242；两次A27的最新专项曲线与种子／detach审计见前文，不用旧曲线单独推断最新排名。

### 全量A28：八组训练loss、LR与轮末val曲线

本次选取 **A27、最新A28再次复现、A30、A31、A23、独立永久冻结未来ViT、实时共享当前ViT且未来stop-grad、当前及未来ViT均冻结** 八组全量navtrain运行。均有25轮、33,250次更新的完整记录；loss取TensorBoard中全卡按场景加权的轮均值，无平滑。学习率依据各运行保存配置还原，已逐点核对每组665个TensorBoard LR和1,351个控制台LR记录，八组完全一致：前3,325步warmup至2e-4，之后cosine降至0。

**这里画的是18,179个独立val场景的训练中FP32验证，不能与最终navtest补测混为一条曲线。** 训练RNG已按seed2＋rank初始化，但轮末val入口没有逐场景重置预测噪声。所有轮次成绩均与原始`val_pdms.csv`交叉核对。A28采用94.0420对应的最新再次复现；A31采用已有随机DiT＋无RoPE＋学习PE运行，并非一次新复现。

[交互曲线：筛选实验、放大后期、切换epoch/更新次数和loss分项](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_training_curves_20261107/interactive.html) · [四页PDF](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_training_curves_20261107/a28_training_curves.pdf) · [第10—25轮放大图](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_training_curves_20261107/late_training.png) · [Human/D8轨迹loss和候选质量细图](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_training_curves_20261107/validation_and_trajectory.png)

![八组全量navtrain：训练loss、学习率、val性能总览](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_training_curves_20261107/overview.png)

![EMA、永久冻结、实时共享、双端冻结：后期训练和val对照](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_training_curves_20261107/teacher_modes.png)

| 实验 | 最高val PDMS | 对应轮次 | 第25轮val | 末5轮val均值 | 最终navtest（参考） |
| --- | ---: | ---: | ---: | ---: | ---: |
| A27：未来仅辅助，Scorer不读R | 93.0457 | 21 | 92.8121 | 92.8935 | 94.1242 |
| A28：最新EMA基线复现 | 93.2427 | 24 | 93.0495 | 93.0986 | 94.0420 |
| A30：仅H未来，Scorer读R | 93.2058 | 24 | 93.0856 | 93.0939 | 93.8645 |
| A31：随机DiT＋无RoPE＋学习PE | 92.9443 | 18 | 92.6607 | 92.6445 | 93.4454 |
| A23：删除未来分支 | 93.0287 | 21 | 92.8517 | 92.9100 | 93.8339 |
| 独立、永久冻结未来ViT | 93.1148 | 21 | 92.9707 | 93.0109 | 94.1366 |
| 当前ViT实时权重，未来stop-grad | 92.9786 | 21 | 92.8938 | 92.8647 | 93.8786 |
| 当前与未来ViT都冻结 | 91.9480 | 22 | 91.7552 | 91.8608 | 92.5646 |

曲线能直接支持的观察：双端冻结的训练loss和val均明显落后；EMA、仅冻结未来、实时共享三组后期轨迹及Scorer loss十分接近。A31各项训练loss较低，但后期val低于A28，不能按loss数值给性能排序。A30第11轮有一次loss尖峰，LR没有相应异常且后续回落；本次仅记录这一现象，不据此推断原因。

A23没有未来loss，不画人为补零曲线；A30仅H未来目标、其余未来组的教师状态和目标分布又有差别，未来loss绝对值并非同一固定目标上的误差。当前A28的轮末val略高于冻结未来组，最终navtest则冻结未来组略高；val曲线用于检查训练收敛，最终结论仍以独立navtest为准。“最高val轮次”不表示该轮权重已经进行navtest补测。

[逐轮原始数据](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_training_curves_20261107/epoch_metrics.csv) · [曲线读数表](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_training_curves_20261107/curve_summary.csv) · [实际记录LR](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_training_curves_20261107/learning_rate_recorded.csv) · [来源路径、配置和SHA256核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_training_curves_20261107/evidence.json)。总计200个轮次；所有loss分解、更新次数及val CSV核对通过。

## 1. 比较口径与编号定义

全部主结果直接核对真实navtest CSV：**12,146个相同、有效且唯一场景**，逐场景seed2、FP32；average与逐场景均值一致。PDMS为`score×100`，差值单位为分数点，先用未舍入值相减。固定测试种子不等于独立训练重复；下文95%区间按136个测试log配对重采样10,000次／seed2，只描述指定权重的测试集不确定性。

| 数据范围 | 训练场景 | 25轮更新数 | 原val是否用于训练 |
| --- | ---: | ---: | --- |
| 半量navtrain | 42,555 | 16,625 | 否，18,179场景独立验证 |
| 全量navtrain | 85,109 | 33,250 | 否，18,179场景独立验证 |
| 全量trainval | 103,288 | 40,350 | 是，轮末val仅监测训练子集 |

H是human轨迹，D8是最多8条有效生成轨迹。六个编号均保留`L1(H)＋0.5×L1(D8)`轨迹监督；“仅H未来”只删D8的未来监督，保留D8轨迹。R表示每条候选预测的8帧×4个未来token。Scorer读的是对应候选的**预测R**，经detach融合，不读取GT未来。

| 编号 | 原Action-DiT初始化／位置 | 未来预测和监督 | 预测R进入Scorer |
| --- | --- | --- | --- |
| A23 | 预训练，原continuous RoPE | 无 | 否 |
| A27 | 预训练，原continuous RoPE | H＋D8未来 | 否 |
| A28 | 预训练，原continuous RoPE | H＋D8未来 | 是 |
| A29 | 预训练，原continuous RoPE | 仅H未来 | 否 |
| A30 | 预训练，原continuous RoPE | 仅H未来 | 是 |
| A31 | 随机，无RoPE＋学习PE | H＋D8未来 | 是 |

A23无整个未来分支；A27/A29仍有未来预测与loss，只是不把预测R交给Scorer。默认原Action-DiT为hidden256、FFN1024、30层、24×128 attention；“256宽”不表示attention只有256个内通道。当前视觉为预训练DINOv3 ViT-L，基座冻结、训练Q/V LoRA32；未来默认是EMA ViT的原生4个Register／帧。未来图像384×384，每场景64候选，正式测试10步Euler。

## 2. 全量navtrain：历史训练与当前复现并排

“历史固定seed补测”恢复旧训练的指定checkpoint；“当前复现”从同类预训练初始化独立重训，不从旧A28的训练终点续训。两列测试协议相同，训练监督快照和执行仍有已确认差别。

| 编号 | 历史固定seed2／FP32 | 当前复现seed2／FP32 | 当前−历史 | 配对log 95%区间 |
| --- | ---: | ---: | ---: | --- |
| A23 | [**93.9745**][r-old-A23] | [**93.8339**][r-new-A23] | -0.1405 | [-0.4366, +0.1550] |
| A27 | [**93.7682**][r-old-A27] | [**94.1242**][r-new-A27] | +0.3560 | [+0.0420, +0.6686] |
| A28 | [**94.2847**][r-old-A28] | [**94.0309**][r-new-A28] | -0.2537 | [-0.5629, +0.0543] |
| A29 | [**93.9234**][r-old-A29] | [**93.9020**][r-new-A29] | -0.0213 | [-0.2949, +0.2552] |
| A30 | [**94.0133**][r-old-A30] | [**93.8645**][r-new-A30] | -0.1488 | [-0.4385, +0.1436] |
| A31 | [**93.4454**][r-A31]，11月1日配方的一次训练 | 未见相同无RoPE／学习PE配方的独立复现 | — | — |

A27当前复现比历史高0.3560，区间不跨0；A23、A28、A29、A30的新旧分差均跨0。首轮当前五项最高点估计为A27，历史为A28；新增A27第二次93.6870已改变其排名；当前A27与A28只差0.0933，不能凭这一次联合训练给出稳定排名。A31没有“旧94.2、新93.4”的复现落差：94.2对应预训练A28，A31同时取消预训练并改变位置编码。

### 2.1 相同问题在两次训练中产生了什么变化

| 对照，后者减前者 | 历史增量 | 当前增量 | 当前增量95%区间 | 增量变化95%区间 |
| --- | ---: | ---: | --- | --- |
| 增加H＋D8未来辅助：A27−A23 | -0.2062 | +0.2903 | [-0.0086, +0.5876] | [+0.0274, +0.9671] |
| H＋D8未来进入Scorer：A28−A27 | +0.5164 | -0.0933 | [-0.4197, +0.2295] | [-1.0134, -0.2050] |
| 完整未来分支：A28−A23 | +0.3102 | +0.1970 | [-0.1379, +0.5264] | [-0.5320, +0.3107] |
| 仅H未来进入Scorer：A30−A29 | +0.0900 | -0.0375 | [-0.3644, +0.2881] | [-0.5460, +0.3018] |
| 辅助组减少D8未来：A29−A27 | +0.1552 | -0.2222 | [-0.4765, +0.0204] | [-0.8074, +0.0433] |
| 评分组减少D8未来：A30−A28 | -0.2713 | -0.1664 | [-0.4457, +0.1168] | [-0.2705, +0.4974] |

辅助未来监督的增量从−0.2062变为+0.2903，Register评分输入从+0.5164变为−0.0933；这两项“增量变化”的固定权重区间不跨0，说明批次差别值得解释。当前两项增量本身的区间都跨0，因此也不能直接断言辅助监督必然有效、Scorer读R必然有害。

仅H未来的A29当前为93.9020，比当前无未来A23高0.0681，却低于H＋D8未来辅助的A27 0.2222。减少D8未来的方向与历史相反；仅H未来进入Scorer的A30当前比A29低0.0375。上述轨迹监督都保持H＋D8，不能把它们解释为D8轨迹的消融。

## 3. 半量navtrain：保留自己的纵向比较

| 编号／配方 | 历史固定seed2／FP32 | 当前同执行复现 | 说明 |
| --- | ---: | ---: | --- |
| A23半量 | [**92.8978**][r-H-a23] | 未重跑 | 与全量分列 |
| A27半量 | [**92.7001**][r-H-a27] | 未重跑 | 与全量分列 |
| A28半量 | [**93.2904**][r-H-a28] | [**93.2537**][r-H-a28-reproduction] | 与全量分列 |
| 随机原DiT＋原RoPE半量 | [**93.5916**][r-H-a28_random_dit] | 未重跑 | 原A28只取消DiT预训练；不是A31的无RoPE／学习PE配方 |
| A29／A30／A31原样半量 | 未发现可核验的同配方正式结果 | — | 不拿其它配置代填 |

半量历史A28为93.2904，当前复现93.2537，差-0.0367，区间[-0.3120, +0.2342]。当前半量→全量A28为 **93.2537 → 94.0309，+0.7773**，区间 **[+0.3988, +1.1631]**；历史对应增量+0.9943。预训练A28全量明显高于半量的现象在当前执行下仍存在，不过场景数量与训练步数同时增加，不能分离为纯数据收益。

随机原DiT原RoPE的历史半量93.5916与当前全量93.2825之间尚缺同执行半量复现；不能用这个跨批比较宣布更多数据必然使随机初始化变差。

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

### 3.1 历史半量A28与新全量A28的相关消融

以下每项半量差值对历史半量A28 93.2904，全量差值对当前全量A28 94.0309；两边不是相同训练规模的重复。

| 主题 | 历史半量结果与改动 | 新全量结果与改动 | 可以怎样比较 |
| --- | --- | --- | --- |
| 未来教师模式：在线共享／独立冻结 | [**93.0007**][r-H-a28_shared_vit]（-0.2897） | [**94.1366**][r-GF-a28_frozen_future]（+0.1057） | 半量共享在线ViT；全量独立冻结ViT，语义不同 |
| 双端冻结且不构造LoRA | [**91.4212**][r-H-a28_frozen_vit_no_lora]（-1.8692） | [**92.5646**][r-GF-a28_frozen_both]（-1.4664） | 两边都下降；数据规模和模块构造快照仍不同 |
| DINO patch | [**93.2004**][r-H-a28_patch16]（-0.0900） | [**93.9413**][r-GF-a28_dino_patch4]（-0.0897） | 半量每帧16个、R128；全量每帧4个、R32 |
| Wan2.2 VAE patch | [**93.3905**][r-H-a28_vae16]（+0.1001） | [**93.7713**][r-GF-a28_vae_patch4]（-0.2596） | 半量VAE16、R128；全量VAE4、R32 |
| 无RoPE＋学习PE | [**93.3307**][r-H-a28_learned_pe_no_rope]（+0.0403） | [**93.7786**][r-A28-pretrained_no_rope]（-0.2523） | 预训练配方；全量相对当前基线，半量尚未同执行复现 |
| 原生Wan2.1 1.3B | [**87.7336**][r-H-a28_wan21_1p3b]（-5.5567） | [**84.3662**][r-GF-wan21_1p3b]（-9.6647） | 两份均落后各自A28；不是同计算预算的参数量消融 |

半量另有共享冻结ViT但仍构造LoRA的[**91.7516**][r-H-a28_frozen_vit]，与不构造LoRA的[**91.4212**][r-H-a28_frozen_vit_no_lora]须分列；后者会改变模块构造和随机数消耗。半量Register前置[**93.2239**][r-H-a28_register_first]、双向[**93.1271**][r-H-a28_bidirectional]已补齐当前全量预训练A28对应结果：前置93.8193、双向94.0517，均对同批再次复现94.0420比较；原半量仍为历史执行，详见5.3。历史半量Wan2.2 5B为[**90.8472**][r-H-a28_wan5b]，未见对应全量同配方结果。

## 4. 初始化和位置编码：A31放在四格对照里理解

以下四组均全量navtrain、原256宽Action-DiT、H＋D8轨迹／未来、原生DINOv3 R32、Scorer读预测R。改动DiT位置编码不会关闭图像DINOv3自己的RoPE。

| DiT初始化 | 原continuous RoPE | 无DiT RoPE＋学习Action PE | 后者−前者 |
| --- | ---: | ---: | ---: |
| 预训练 | [**94.0309**][r-new-A28] | [**93.7786**][r-A28-pretrained_no_rope] | -0.2523 |
| 随机 | [**93.2825**][r-GF-original_random_rope] | [**93.4454**][r-A31] | +0.1629 |

预训练时去RoPE／学习PE的增量区间为[-0.5633, +0.0612]，随机时为[-0.1930, +0.5094]；两者都跨0，不能仅凭正负号认定位置编码的确定性反转。相同原RoPE下，预训练比随机高 **+0.7485**，区间 **[+0.3746, +1.1206]**，该全量配方下预训练的收益更明确。

随机原DiT的原RoPE未来链条另外为：无未来[**93.5346**][r-GF-original_random_no_register] → 未来仅辅助[**93.6144**][r-GF-original_random_register_aux] → 未来进Scorer[**93.2825**][r-GF-original_random_rope]。它回答随机初始化下的未来分支问题，不能直接沿用A31的位置设置。

## 5. 预训练A28教师实验：配置与机制说明

前文子表分别比较未来预测、未来教师更新、未来编码器与读出、当前与未来视觉，均采用预训练A28＋原RoPE。随机配方保留在主表，其局部增量仍对同随机初始化、位置与读出的基线计算。

这些实验均从原Action-DiT预训练初始化独立训练25轮，保持原continuous RoPE、H＋0.5D8轨迹L1、H＋D8未来监督、预测R进入Scorer。双端冻结不创建当前LoRA，双端DINOv2同时更换当前视觉与未来教师；独立未来教师比较则保持当前DINOv3 LoRA。正式测试不会调用未来教师，教师改变的是训练中的加噪输入和监督目标。

SAM1仅加载官方ViT-L图像编码器，SAM3使用官方图像主干（1024宽、32层、patch14），两者均不使用分割头。V-JEPA2逐未来时刻将同一图像复制为两帧输入原生tubelet编码器，再做空间patch池化，不混合不同未来时刻。相同1024维目标不等于编码器结构、预训练任务和原生patch粒度完全一致。

patch4/VAE4均对池化后的同一4-token表示加噪并监督，每帧4个、8帧共R32。VAE逐帧编码，取posterior mean，不额外采样latent，不将8帧合并做时间压缩；48维改变目标尺度及Register/Scorer读写层，不能当成只改Teacher语义。当前同为R32的DINOv3 patch4、VAE patch4相对A28仍为负点估计，历史patch16的R32→R128差别不能解释这些同token数量组的分差。

旧“冻结未来DINOv3”93.1478是随机原DiT＋无RoPE／学习PE＋DINO patch4，其EMA基线是A32 93.4703；本次冻结组则是预训练A28＋原RoPE＋原生Register，最新EMA基线94.0420，首轮94.0309作为重复参考。旧实验和新实验的冻结增量不是同配方复现，也不能对历史A28 94.2847相减后再声称冻结带来收益。

### 5.1 原生Wan2.1 1.3B主干
正式navtest为[**84.3662**][r-GF-wan21_1p3b]，相对最新A28 94.0420为 **-9.6758**；此前对首轮94.0309计算的差值为-9.6647、区间[-10.7196, -8.6249]。采用官方Wan2.1 T2V-1.3B原生1536宽、FFN8960、30层、12×128，加载实际核验过的816个主干／时间张量；动作、视觉连接和Register读写适配层仍按任务构造。任务监督沿用A28，采用ZeRO-2、FP32参数／BF16训练forward，正式测试FP32。它没有从训练完的A28权重接着训；该结果说明当前适配和25轮预算未发挥原生大主干收益，不是同计算预算的尺寸消融。

### 5.2 “关闭EMA”不是同一种实验：代码与性能分开核对

旧总结的“关闭EMA”标签过于笼统，应按以下三种教师模式区分。三者未来编码都不直接反传梯度，但权重的变化方式不同；`no_grad`不等于未来编码器权重永久冻结。

| 教师模式 | 未来编码器实际权重 | 当前帧LoRA是否训练 | 对未来目标的影响 |
| --- | --- | --- | --- |
| `ema`，默认A28 | 当前ViT有效Q/V权重的EMA副本，decay=0.999 | 是 | 目标随当前视觉适配平滑变化 |
| `shared`，历史半量93.0007／新全量93.8786 | 直接使用当前ViT的实时权重，含最新LoRA | 是 | 没有EMA平滑，目标仍会每步改变 |
| `frozen`，新全量94.1366 | 初始化时复制并合并LoRA的独立ViT，之后不更新 | 是 | 固定编码器；不是共享在线ViT |

实现证据：[EMA构造与更新](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit_register/teacher.py:12)、[独立冻结教师](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit_register/teacher.py:107)、[共享实时教师](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit_register/teacher.py:114)。LoRA的B矩阵初始化为零，因此新冻结教师最初的有效Q/V就是预训练权重。

| 实验配方 | 正确EMA基线 | 对应非EMA结果 | 增量 | 136个log配对95%区间 |
| --- | ---: | ---: | ---: | --- |
| 历史半量预训练＋原RoPE＋原生R，改用共享在线教师 | 93.2904 | 93.0007 | −0.2897 | [−0.5473, −0.0224] |
| 旧全量随机DiT＋学习PE＋DINO patch4，独立冻结未来教师 | 93.4703 | 93.1478 | −0.3225 | [−0.7133, +0.0635] |
| 新全量预训练DiT＋原RoPE＋原生R，独立冻结未来教师（对首轮复现） | 94.0309 | 94.1366 | +0.1057 | [−0.1786, +0.3831] |
| 当前全量原生R，同批EMA与共享实时教师 | 94.0420 | 93.8786 | -0.1634 | [-0.4584, +0.1283] |

第二、三行都属于独立冻结，但还改变了DiT初始化、位置编码和未来目标。两行冻结增量之差为+0.4282，其95%区间[−0.0587,+0.9171]仍跨0，不能据这些固定权重证明冻结效果存在稳定反转。新冻结结果若相对历史A28 94.2847比较，反而是−0.1480；这个跨批差值也不能用来测冻结的效果。

实际保存配置核对：新冻结组与当前A28的Agent配置只差`teacher_mode`，训练/val场景清单相同；新冻结训练日志的`ema_updates`始终为0，默认A28持续增加，当前帧LoRA仍训练，没有把“只冻结未来”误配成“双冻结”的证据。双冻结另有92.5646，相对最新A28 94.0420为−1.4775，不能把它的下降解释成只关闭EMA。

教师模式在训练中同时改变[未来加噪锚点和未来loss目标](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit_register/diverse_gt.py:34)，进而影响预测R与联合评分的训练；正式推理从噪声预测R，[不会调用未来教师](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/agents/drivoR_action_dit_register/model.py:174)。所以它不是测试时切换EMA开关带来的直接提分。EMA平滑在线目标、永久冻结稳定目标，可能在不同配方中有不同取舍，但这些是待验证的机制解释，尚未量化哪项导致最终分差。

共享实时未来ViT相对本次EMA为-0.1634，与历史半量共享模式−0.2897的点估计方向一致；独立冻结未来ViT则为正点估计。 这里的冻结值指第一次94.1366；11月10日同配方重跑已为93.9632，相对EMA主实验−0.0788，当前不能保留稳定正收益结论。这是两种不同的“关闭EMA”，不再拿半量shared与全量frozen当作同一消融的反转。全量shared及frozen相对EMA的区间均跨0，frozen−shared为+0.2581、区间[-0.0143, +0.5125]，仍不足以建立跨训练seed的稳定排名。未来编码stop-grad只阻断未来目标的直接反传，当前帧ViT的LoRA仍由联合训练更新。 配置与启动记录仍见[部署文档第10节](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/DRIVOR_ACTION_DIT_METHOD17_GAPFILL.md)；本批已完成项见5.3。独立训练seed仍未补齐。

[三组配置、EMA更新日志、逐场景统计和增量变化证据](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dinov3_freeze_comparison_20261106/evidence.json)。

### 5.3 同批再次复现、实时教师、前置与双向（11月7日）

| 实验 | 固定seed2/FP32 navtest | 相对同批EMA A28 | 136个log配对95%区间 |
| --- | ---: | ---: | --- |
| A28再次复现：EMA原生Register | [**94.0420**][r-GF-a28_repeat] | +0.0000 | 同批基线 |
| 共享当前ViT实时权重，未来stop-grad，不用EMA | [**93.8786**][r-GF-a28_shared_vit] | -0.1634 | [-0.4584, +0.1283] |
| Register前置，保持单向可见性 | [**93.8193**][r-GF-a28_register_first] | -0.2228 | [-0.4982, +0.0539] |
| Action与Register双向可见 | [**94.0517**][r-GF-a28_bidirectional] | +0.0097 | [-0.2906, +0.3084] |
| 上批只冻结未来DINOv3，当前LoRA训练 | [**94.1366**][r-GF-a28_frozen_future] | +0.0946 | [-0.2014, +0.3730] |

再次训练的A28为[**94.0420**][r-GF-a28_repeat]，上一轮当前代码复现为94.0309，差+0.0111，区间[-0.2486, +0.2856]；两份实际保存的`agent/trainer/runtime/dataloader/seed`逐项一致。这是相同训练seed2的再次训练，不是新增独立训练seed；接近的分数不证明GPU反向逐位确定。相对历史全量A28 94.2847仍为-0.2426，区间[-0.5390, +0.0551]，不能把历史GT覆盖、LR和数值执行的混杂自动归为单一原因。

共享实时未来ViT相对本次EMA为-0.1634，与历史半量共享模式−0.2897的点估计方向一致；独立冻结未来ViT则为正点估计。 这里的冻结值指第一次94.1366；11月10日同配方重跑已为93.9632，相对EMA主实验−0.0788，当前不能保留稳定正收益结论。这是两种不同的“关闭EMA”，不再拿半量shared与全量frozen当作同一消融的反转。全量shared及frozen相对EMA的区间均跨0，frozen−shared为+0.2581、区间[-0.0143, +0.5125]，仍不足以建立跨训练seed的稳定排名。未来编码stop-grad只阻断未来目标的直接反传，当前帧ViT的LoRA仍由联合训练更新。

Register前置为负点估计，双向注意力几乎持平，两项相对同批A28的区间均跨0。原DiT采用continuous RoPE，前置后Action相位从0…7移到32…39；Method17的分段RoPE前置保留各段相位，因此两者并不是相同的位置改动。原DiT全量前置增量与Method17半量前置+0.2130之差为-0.4358，区间[-0.8115, -0.0568]；这些固定权重的条件性反差值得保留，但数据量、初始化与RoPE机制同时不同，不能据此确定架构因果。新的原DiT全量双向+0.0097与Method17半量+0.1453同为正点估计，已不能继续用历史原DiT半量−0.1633代表所有原DiT。

SAM1恢复组、SAM3与V-JEPA2的完整正式测试现已完成，直接比较见前文教师表，运行核验见5.4。V-JEPA2.1现已完成，正式成绩94.0265，详见5.5；中间val不列入正式结果。

### 5.4 新完成SAM1／SAM3／V-JEPA2：运行核验与历史对照

三组均完成25轮、33,250次更新、8节点成功退出，以及12,146个有效、唯一场景的逐场景seed=2/FP32最终测试。当前帧仍由DINOv3 ViT-L的Q/V LoRA编码；只把未来教师换为独立冻结的官方图像编码器。未来384×384，原生patch空间2×2池化为每帧4个1024维token，8帧共R32；同一表示用于加噪和监督，预测R仍进入Scorer。保留预训练原Action-DiT、原continuous RoPE及H＋0.5D8。SAM1采用成功恢复run的最终权重，最初地图读取失败的run不计作性能结果。

三组相对A28的差值为−0.2906／−0.1502／−0.3160，区间依次为[−0.6369,+0.0555]、[−0.4816,+0.1526]、[−0.7293,+0.0615]，均跨0；相对冻结DINOv2则均为正点估计，已在前文直接比较，不能概括成“换未来教师统一变差”。SAM3−SAM1为+0.1404、区间[−0.2247,+0.4887]，SAM3−V-JEPA2为+0.1658、区间[−0.2471,+0.5897]，三组内部尚不能建立稳定排名。

相对A28的TTC分别下降0.7986、0.6175、0.8233个百分点，而SAM3/V-JEPA2的EP分别提高0.1741/0.1526；分项显示取舍，不证明具体网络机制。与DINOv3 EMA patch4比较还改变更新方式，与冻结DINOv3/DINOv2原生Register比较又改变读出方式；缺口及直接分差已在前文分列。

旧随机DiT＋无RoPE/学习PE的SAM3比其DINOv3 EMA patch4基线高0.1344，本次预训练＋原RoPE下相对DINOv3 EMA patch4为−0.0495。当前区间跨0，且初始化和位置配方不同，不能把这两个小增量的正负当成已确认的架构反转。V-JEPA2在这两套patch4配方中均为负点估计。新结果也不改变“实时共享、独立永久冻结、EMA是三种不同教师模式”的判断。

SAM1/SAM3/V-JEPA2最后一轮val分别93.1531/92.8498/92.8537，顺序与navtest不同；最终结论以上述navtest为准。V-JEPA2.1独立冻结未来教师现已完成（2026-11-08 16:08），成绩94.0265，详细比较见下方最新结果；双端编码器＋EMA属于另组实验，SAM1和V-JEPA2.1现已完成，比较见5.6。

[本次129份CSV、配置与配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a27_repeat_audit_20261108/evidence.json)。

### 5.5 V-JEPA2.1独立冻结patch教师（2026-11-08 16:08更新）

**V-JEPA2.1独立冻结未来patch4已完成，PDMS为[94.0265][r-GF-a28_vjepa21_patch4]。** 这组保持当前DINOv3 LoRA、预训练原Action-DiT与原RoPE；未来使用官方V-JEPA2.1 ViT-L图像编码器，永久冻结，384×384原生patch按2×2空间池化为每帧4个1024维token，8帧共32个。同一池化表示用于加噪和未来监督，预测未来token继续进入Scorer。已核对25轮、33,250次更新、8节点成功退出，以及12,146个有效、唯一场景的逐场景seed2/FP32最终测试。

相对A28为-0.0155，95%区间[-0.3195,+0.2768]，相对冻结DINOv3原生Register为-0.1102，95%区间[-0.3899,+0.1886]，两项区间均跨0。相对DINOv3 EMA patch4为+0.0852，95%区间[-0.2476,+0.4282]；这项也改变教师更新方式。相对同为独立冻结patch4的SAM1/SAM3/V-JEPA2分别为+0.2750／+0.1347／+0.3005，三项区间均跨0。**V-JEPA2.1是当前四种外部冻结patch教师的最高点估计，性能接近A28；尚不能建立稳定排名。**

相对冻结DINOv2原生Register为+0.3494，95%区间[+0.0281,+0.6929]，但同时更换了编码器和读出方式，不能当成纯编码器效应。旧随机DiT＋学习PE的V-JEPA2.1冻结patch为93.5363，本次提高0.4902；初始化和位置配方同时不同。所有区间均为固定训练权重上的136个navtest log配对bootstrap，不包含独立训练seed方差。此结果属于未来独立冻结组，双端V-JEPA2.1＋EMA仍是另一个实验。

[本次129份CSV、配置与配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a27_repeat_audit_20261108/evidence.json)。

### 5.6 双端SAM1与V-JEPA2.1 EMA：新完成结果（2026-11-09 10:36）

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

### 5.7 单human基线与双端V-JEPA2：新完成结果（2026-11-09 15:02）

两组均已核对85,109训练场景、18,179独立val、25轮／33,250次更新、八节点成功退出及相同12,146个有效、唯一navtest场景。实际训测Agent类与模型配置一致，测试恢复对应last.ckpt，逐场景seed2／FP32。

| 新完成实验：全量navtrain、预训练原Action-DiT | 正式navtest PDMS | Δ对A28 94.0420 | 136-log配对95%区间 |
| --- | ---: | ---: | --- |
| 仅human L1、无整个未来分支 | [**92.7323**][r-GF-a28_human_only_no_future] | -1.3097 | [-1.7657,-0.8598] |
| 双端V-JEPA2 LoRA＋未来EMA，patch池化4个/帧 | [**91.3867**][r-GF-a28_vjepa2_both_ema_patch4] | -2.6553 | [-3.2154,-2.1091] |

| 未来预测／轨迹监督对照 | 轨迹监督 | 未来预测／Scorer读R | 正式navtest PDMS |
| --- | --- | --- | ---: |
| 单human baseline | 仅H | 无／否 | [**92.7323**][r-GF-a28_human_only_no_future] |
| A23 | H＋0.5D8 | 无／否 | [**93.8339**][r-GF-original_pretrained_a23] |
| A28主实验 | H＋0.5D8 | H＋D8未来／是 | [**94.0420**][r-GF-a28_repeat] |

**单human、无未来baseline已补齐，不能再拿随机DiT／学习PE的92.9005代替它。** 本组当前DINOv3 Q/V LoRA、预训练原DiT和原RoPE，64候选、8个动作pose；只关闭D8及整个未来分支，总loss为human L1＋评分loss。本组→A23的D8轨迹监督增量为+1.1016，配对95%区间[+0.6680,+1.5592]；A23→A28的未来预测及Scorer输入总增量为+0.2081，区间[-0.1113,+0.5252]跨0。这把当前链条的主要提升定位到加入D8轨迹监督；不能把A28相对单human的全部提升归给未来分支，也不能据此证明未来无效。A27两次94.1242／93.6870继续并列，未来仅辅助和评分输入的稳定效应仍待独立训练重复。

| 双端V-JEPA2直接对照 | 对照PDMS | 双端V-JEPA2 PDMS | 后者减前者 | 136-log配对95%区间 |
| --- | ---: | ---: | ---: | --- |
| A28：双端DINOv3，EMA原生Register | [94.0420][r-GF-a28_repeat] | [**91.3867**][r-GF-a28_vjepa2_both_ema_patch4] | -2.6553 | [-3.2154,-2.1091] |
| 当前DINOv3＋未来冻结V-JEPA2，patch4 | [93.7260][r-GF-a28_vjepa2_patch4] | [**91.3867**][r-GF-a28_vjepa2_both_ema_patch4] | -2.3393 | [-2.8777,-1.8141] |
| 双端V-JEPA2.1＋EMA，patch4 | [94.0718][r-GF-a28_vjepa21_both_ema_patch4] | [**91.3867**][r-GF-a28_vjepa2_both_ema_patch4] | -2.6851 | [-3.1967,-2.1719] |
| 双端DINOv3＋EMA，patch4 | [93.9413][r-GF-a28_dino_patch4] | [**91.3867**][r-GF-a28_vjepa2_both_ema_patch4] | -2.5546 | [-3.1106,-2.0087] |

**双端V-JEPA2这次明显下降，不能与仅替换冻结未来教师混为同一实验。** 相对A28为-2.6553，相对当前DINOv3＋冻结未来V-JEPA2为-2.3393，相对双端V-JEPA2.1为-2.6851；这些固定权重的测试log区间均不跨0。相对A28，EP为-6.4181，NC和TTC分别为+0.1029／+0.0494，总分下降伴随进度项大幅降低。双端DINOv3／DINOv2／SAM1／V-JEPA2／V-JEPA2.1的EMA patch4分数分别为93.9413／93.6368／92.5093／91.3867／94.0718；SAM3后续已完成93.1880，完整同类对照见本页11月10日更新。从“当前DINOv3＋冻结未来V-JEPA2”到“双端V-JEPA2＋EMA”同时更换当前视觉和教师更新方式，不能将下降单独归因于EMA、patch pooling或Scorer；现有指标也不足以分开候选覆盖与排序贡献。

最后一轮val单列：仅human baseline 91.7778，双端V-JEPA2 89.9684；主成绩采用最终navtest。所有配对区间只覆盖指定checkpoint、固定推理种子和136个navtest log，不包含独立训练seed方差。

[最新133份正式CSV、配置与配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261109_afternoon/evidence.json)。

### 5.8 冻结DINOv2 patch4与双端SAM3：新完成结果（2026-11-10 02:26）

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

### 5.9 冻结未来DINOv3重跑与Proposal16（2026-11-10 10:00）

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

### 5.10 Proposal32／128、未来时间网格与D4（2026-11-11 10:33）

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

### 5.11 D2完成：Diverse监督上限2／4／8（2026-11-11 16:44）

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

### 5.12 当前ViT全参数训练与每帧1个平均Register（2026-11-12 11:21）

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

#### 全参数ViT为什么低于LoRA：实际代码、checkpoint与曲线核对（2026-11-12 11:53）

**当前结果更支持优化稳定性、评分泛化和未来目标区分度问题，不能直接推出全参数训练本身不如LoRA。** [实际checkpoint与优化器核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_full_vit_audit_20261112/weight_evidence.json)确认三个训练都执行33,250次更新；64个rank均为seed2＋rank，当前全参数ViT的K、FFN、patch投影等权重确实更新。EMA组更新33,250次，冻结组教师与预训练权重逐位相同；没有发现ViT未解冻或教师模式反接。原生ViT保持`eval()`是沿用A28的前向行为，它不关闭autograd，实际权重变化也排除了“eval导致没训练”的解释。

**全参数组直接沿用了LoRA优化配方。** 实际仅一个AdamW参数组，ViT／DiT／Scorer峰值学习率全部2e-4、weight decay全部0.01，梯度裁剪为0。ViT可训练参数从Q/V LoRA的3,145,728增到原生303,154,176，约96.37倍；没有为预训练ViT设置更小学习率或逐层衰减。全参数EMA组的K、FFN、patch投影相对预训练权重的L2变化分别20.73%／12.71%／14.04%，LoRA组这三部分保持不变。这里确认的是更新范围和配方差异；尚未通过低学习率对照证明2e-4是唯一根因。去掉LoRA还改变随机数消耗，因此不同训练方式的其它随机头初值也未做到逐位对齐。

**全参数＋EMA的候选覆盖没有在末轮val中变差，主要损失出现在Scorer选择。**

| 末轮记录：独立val／训练 | LoRA＋EMA | 全参数＋EMA |
| --- | ---: | ---: |
| val候选平均oracle PDMS | 78.7643 | 81.0752 |
| val候选最佳oracle PDMS | 99.2469 | 99.3046 |
| val最终选中PDMS（去重） | 93.0495 | 90.8444 |
| val选择损失：最佳−选中 | 6.1935 | 8.4406 |
| 训练轨迹loss | 0.4085 | 0.3679 |
| 训练Scorer loss | 0.7721 | 0.4952 |

全参数组的训练轨迹与评分loss更低，候选平均分更高，但选中分更低、选择损失更大，支持评分训练拟合与验证排序泛化出现落差。其val在第14轮达到92.4628，末轮降为90.8444，下降1.6184；LoRA最好93.2427、末轮93.0495，仅降0.1932。现有navtest统一测last.ckpt，尚未正式测试第14轮best权重。候选均值／最佳／选择损失是含DDP padding的已有聚合日志，最终val PDMS去重；val噪声也未逐场景重置，因此这些差值用于诊断，不能等同于正式navtest配对统计。

**全参数＋冻结未来还出现一次明显训练失稳。** 第6→7轮val从89.1185降至67.1244；全局epoch总loss从2.2743升至15.0070、轨迹loss从0.8864升至9.2968。rank0记录在step8605轨迹loss为168.694，当时学习率约1.85e-4；step8580尚为0.7430，之后多个记录仍明显偏高。这是loss和性能失稳的直接证据；没有保存梯度范数，不能据此精确断言某一层梯度爆炸或锁定某个坏样本。日志未见NaN／Inf报错，全部训练正常完成。单纯延长训练或解释成轻微过拟合，都不足以概括这组。

**全参数EMA未来教师的目标差异明显缩小，小loss不代表预测同一目标更准确。** [实际D8缓存图片探针](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_full_vit_audit_20261112/teacher_feature_evidence.json)使用4个navtrain场景、24张相同384×384的D8 Cosmos渲染缓存图片（实际训练使用的未来输入，并非human相机未来帧），在CPU FP32严格加载原生教师权重，不创建LoRA、不修改模型、不运行NAVSIM评分：

| 同一批图片的未来原生Register统计 | 原始预训练教师 | LoRA＋EMA教师 | 全参数＋EMA教师 |
| --- | ---: | ---: | ---: |
| 跨图片中心化特征RMS | 0.1573 | 0.1487 | 0.0594 |
| 同场景同时间、不同D8轨迹的平均特征L1差异 | 0.0430 | 0.0412 | 0.0238 |
| 不同图片之间平均特征cosine | 0.8921 | 0.9045 | 0.9694 |

全参数教师跨图片差异约为LoRA教师的40.0%，同场景跨轨迹差异约57.8%，输出变得更相似；末轮未来loss也由LoRA的0.0649降到0.0149。这支持“教师目标变化使未来回归变容易、可区分信息减少”的解释，但样本只覆盖4个场景，不能称为全数据完全塌缩，也不能将全部PDMS下降单独归因于教师。stop-grad阻断直接目标梯度，EMA仍会追随当前ViT的间接变化；LoRA只更新有效Q/V，全参数EMA还跟踪FFN、K、norm和token参数。

优先验证顺序：先按同一seed2／FP32正式测试全参数EMA的第14轮best checkpoint，分离末轮选择影响；再给预训练ViT单独学习率，例如2e-5，DiT／Scorer保留2e-4，并设置梯度裁剪。若要判定独立效应，应分别对照学习率和裁剪，不能把组合改动解释成单因素结论。这些是建议，当前没有提交新训练／测试任务。

![全参数与LoRA训练诊断](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_full_vit_audit_20261112/full_vit_diagnosis.png)

[完整loss／LR／val曲线](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_full_vit_audit_20261112/full_vit_vs_lora_curves.png) · [逐轮指标CSV](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_full_vit_audit_20261112/epoch_metrics.csv) · [诊断与限制](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_full_vit_audit_20261112/diagnosis.json)。

### 5.13 最新12项正式结果与按消融问题的比较（2026-11-14 21:41）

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

**Proposal256是当前全量navtrain的最高点估计94.4870。** 对64个A28为+0.4450，区间[+0.0878, +0.7780]；128首次94.4177、重跑94.2674，对64分别+0.3757／+0.2254，重跑区间[-0.1696, +0.6032]。128重跑相对首次为-0.1503，区间[-0.4817, +0.1715]；256相对128首次／重跑为+0.0692／+0.2195，区间分别[-0.2611, +0.3817]／[-0.0530, +0.4922]。128两次均高于64的点估计，但重跑对64的区间跨0，256对128的两项区间也跨0，目前不能建立稳定胜负；训练、val与测试的Proposal数分别一致，对应本地FP32延迟／显存实测已补齐，见Proposal推理耗时补测；收益需要结合推理成本评估。

**trainval增加候选数没有出现同等幅度的收益。** 128个为94.7908，对同范围64个94.7841仅+0.0067，区间[-0.2973, +0.2982]；对128个navtrain重跑94.2674为+0.5234，区间[+0.1829, +0.8670]。navtrain→trainval还同时增加数据和更新次数；两个trainval末轮val均属于训练子集，不能拿它们与navtrain独立val直接排名。

**当前视觉读出预算的1／4／16／64个patch对照已补齐。** 正式PDMS依次为92.5637／92.8907／93.2535／93.7573；当前完整3024个patch的A28为94.0420，当前原生4个Register为92.9164。64−16为+0.5038，配对95%区间[+0.1702, +0.8641]；64−4为+0.8666，区间[+0.4447, +1.3147]。在这些已训练权重上，保留更多当前patch改善了成绩；64−完整patch为-0.2847，区间[-0.5948, +0.0212]跨0，不能宣布64个等价于完整patch或有稳定下降。同为4个当前token，patch4−原生Register4仍为−0.0257、区间[-0.4737, +0.3882]，不能把3024→4的下降归因于Register类型本身。这组只压缩当前scene K/V，未来均保持EMA原生4R/帧×8帧，动作始终4秒2Hz共8pose。ViT内部仍编码完整patch，池化发生在neck／DiT与Scorer读取前；没有延迟／显存实测，暂不能量化速度收益。

**每帧未来Register数量的点估计不单调。** 4个94.0420、平均成2个93.8798、平均成1个94.0220；2−4为-0.1622、区间[-0.4835, +0.1557]，2−1为-0.1422、区间[-0.3917, +0.1364]。加噪、未来预测、监督与Scorer分别一致使用32／16／8个未来token，动作仍8pose。少量差值不证明等价，也不证明两个token比一个差的机制；DiT未来序列和Scorer投影同步改变，仍需训练重复及成本测试。

**每帧1个Register已完成两次训练，均接近A28。** 首次94.0220、重跑93.9654，重跑−首次为-0.0566、区间[-0.3382, +0.2048]；重跑−4R A28为-0.0766、区间[-0.4400, +0.2513]；重跑−每帧2R为+0.0856、区间[-0.2239, +0.3726]，三项均跨0。这是原生4个Register逐帧平均成1个、8帧共8个预测token，未来教师仍为EMA；不是永久冻结未来ViT。首次与重跑分别保留，未取最高分替代重复结果。

**双向隔离mask为93.9642，与默认94.0420接近。** 隔离−默认为-0.0778、区间[-0.3681, +0.1926]；双向可见为94.0517，隔离−双向为-0.0875、区间[-0.3865, +0.2036]。默认是Action不读Register、Register读Action；隔离把两个交叉块都关掉，双向则都打开。这三组仍预测未来并把预测Register送入Scorer，因此隔离组不能当成A27（Scorer不读未来）或无未来baseline，也不能单凭总分相近证明未来已学到相同程度的轨迹条件信息。

**V-JEPA2.1重跑接近首轮，DINOv2重跑有明显点估计下降。** V-JEPA2.1首次94.0718→重跑94.0657，变化-0.0061、区间[-0.3115, +0.2947]；DINOv2原生Register首次94.0391→重跑93.7801，变化-0.2590、区间[-0.6216, +0.0739]。两项重复差的测试log区间均跨0；DINOv2的点估计下降须保留，但尚未建立稳定退化。实际模型配置与各自首轮一致，首次和重跑分别保留，不取最大值代替重复结果。两组仍是同训练seed2重新训练；固定测试seed不能保证CUDA训练逐位重复，也不能在本次仅更新结果的核验中指定某个后端为分差根因。双端DINOv2 EMA的patch4 93.6368对两次原生Register分别低0.4023／0.1433，后一次的配对区间[-0.4563, +0.1798]跨0；原来的点估计方向仍保留，但幅度明显依赖选哪次训练作参照。

**双端V-JEPA2.1已有三次完整训练结果，尚未显示稳定超过A28。** 首次94.0718→第一次重跑94.0657→第二次重跑93.9822，全幅0.0896点。第三次−首次为-0.0896、区间[-0.3801, +0.2030]；第三次−A28为-0.0598、区间[-0.4988, +0.3482]，均跨0。首两次略高于A28、第三次略低，不能将微小点估计写成V-JEPA2.1必然更好。三次实际模型配置相同，均是训练seed2的重复，不是三个独立训练seed；固定测试seed也不等于严格确定性训练。

**双端冻结VAE明显低于现有A28视觉方案，不能与“仅未来VAE”混为一谈。** 新组合81.4411，相对A28为-12.6009、区间[-14.3465, -10.8841]；当前DINOv3 LoRA＋未来冻结VAE为93.7713，双端VAE相对它为-12.3302、区间[-13.9906, -10.6648]；双端DINOv3均冻结为92.5646，双端VAE相对它为-11.1235、区间[-12.7462, -9.5467]，三项区间均不跨0。新组训练末轮独立val已为77.9322，低分不只在训练后navtest出现。当前端同时从DINOv3语义patch＋LoRA换成冻结VAE的48维latent和可训练投影，未来也换为冻结VAE patch4；结果反映该双端配置在25轮A28配方下的整体效应，不能单独归因于未来VAE、取消EMA或参数量。已核对25轮／33,250更新、8节点成功退出、最终checkpoint及完整固定seed正式CSV；本次结果归档没有进一步隔离表征、优化或实现方面的原因。

**双端DINOv3规模对照已补齐：S／B／L／H+分别为93.5439／93.4319／94.0420／93.4925。** H+−L为-0.5495，136-log配对95%区间[-0.9404, -0.1715]不跨0；S−L为−0.4981、区间[-0.8531, -0.1476]，B−L为−0.6101、区间[-1.0918, -0.1461]。H+−S为-0.0514、区间[-0.4585, +0.3434]；H+−B为+0.0606、区间[-0.3860, +0.4965]；B−S为−0.1120、区间[-0.4769, +0.2393]，这三项区间均跨0。在当前A28固定配方和25轮预算下，L的这次成绩高于S／B／H+，S／B／H+之间尚未建立稳定排名，结果不随规模单调提高。这些实验同时更换当前骨干和EMA未来教师，目标宽度384／768／1024／1280、未来预测头及Scorer投影也随之适配；H+另使用官方SwiGLU。当前完整3024个patch、Q/V LoRA32、Proposal64、LR计划及训练轮数保持一致，但不是相同计算预算。因此不能只归因于当前编码器、参数量或EMA，也不能推广为更大的视觉模型普遍更差；配对区间不包含独立训练seed方差。

统计区间按相同12,146个场景、136个navtest log做10,000次配对bootstrap（seed2）；只反映指定训练权重的测试集差异，不包含独立训练seed方差。重跑仍为训练seed2，不能当作不同训练seed的重复。
[158份正式CSV、实际训测配置及136-log配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/results_update_20261114/evidence.json)。

### 5.14 当前patch64与双端DINOv3 ViT-B：新正式结果（2026-11-15 11:21）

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

### 5.15 双端DINOv3 ViT-H+完成：S／B／L／H+规模对照（2026-11-16 04:55）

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

### 5.16 六份最终权重新结果：Query对齐、双端VAE与重复训练（2026-11-17 01:27）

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

### 5.17 九项最终权重BF16复测，按消融问题汇总（2026-11-23）

已有第25轮完整权重，本地单机8卡复测；统一12,146个有效场景、seed2、64候选，BF16＋Flash、Flow 2步。以下Δ对同口径A28 94.1422；双Query例外是一次直接前向。各小差值仅为点估计，未新增统计检验。

#### DiT初始化、容量与原生骨干

| 消融配置 | DiT初始化 | hidden／FFN | 层数／heads×head_dim | NC | DAC | EP | TTC | PDMS | Δ对BF16 A28 | 来源 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A28主基线 | 转换后Wan2.2预训练 | 256／1024 | 30／24×128 | 98.8474 | 98.7980 | 91.9610 | 96.0728 | 94.1422 | +0.0000 | [S01][r-a28_repeat_last] |
| 256宽随机DiT | 随机 | 256／1024 | 30／24×128 | 98.5345 | 98.4851 | 91.7743 | 95.5294 | 93.6006 | -0.5416 | [S61][r-a28_no_dit_pretrain_last] |
| 1024宽预训练DiT | 对应的转换后Wan2.2预训练 | 1024／4096 | 30／24×128 | 98.7239 | 98.7156 | 91.5353 | 95.6364 | 93.7115 | -0.4307 | [S62][r-a28_dit1024_pretrained_last] |
| 原生Wan2.1 1.3B＋DINOv3 | 原生Wan2.1-T2V-1.3B预训练 | 1536／8960 | 30／12×128 | 98.9256 | 98.8968 | 90.1061 | 96.2951 | 93.5182 | -0.6239 | [S63][r-wan21_1p3b_repeat_last] |

256宽随机组只取消DiT预训练，DINOv3视觉预训练仍保留。在这份训练与测试下，预训练256宽A28高出随机组0.5416分。1024宽预训练组仍低于256宽主基线0.4307分，当前结果没有显示扩大hidden／FFN带来总分收益；1024宽组比随机256宽组高+0.1109分，但同时改变初始化与容量，不能作为纯宽度增益。

原生Wan2.1＋DINOv3为93.5182，较转换后Wan2.2的A28低0.6239分。其NC／DAC／TTC分别为98.9256／98.8968／96.2951，EP为90.1061，比A28低1.8548；总分下降伴随进度下降，安全子指标没有一致下降。这一行同时更换预训练来源、骨干维度与适配层，不是单独改变参数量的对照。它是11月20日独立重训的repeat，历史首次原生Wan实验仍单独保留。

#### 同一Wan2.1骨干的DINO／双端VAE

| 相同原生Wan2.1 DiT下的配置 | 当前编码／更新 | 未来目标／更新 | NC | DAC | EP | TTC | PDMS | Δ对同骨干DINO | 来源 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| DINOv3方案 | ViT-L Q/V LoRA32 | EMA原生Register，1024维 | 98.9256 | 98.8968 | 90.1061 | 96.2951 | 93.5182 | +0.0000 | [S63][r-wan21_1p3b_repeat_last] |
| 双端Wan2.1 VAE | 冻结VAE＋可训练neck | 冻结VAE、2×2 patch读出，16维 | 97.9788 | 92.8454 | 67.4524 | 93.4958 | 79.5999 | -13.9183 | [S64][r-a28_wan21_1p3b_vae_both_frozen_patch4_last] |

同一原生Wan2.1 DiT下，双端冻结VAE从DINO方案的93.5182降到79.5999，差值-13.9183分；EP从90.1061降到67.4524（-22.6537），DAC从98.8968降到92.8454（-6.0514），TTC也下降2.7993。这反映出推进和可行驶区域合规同时受损。

改动覆盖当前视觉与未来目标两端：DINO LoRA／EMA换为冻结VAE，当前网格3024→12096，未来原生Register换为2×2 latent池化，目标宽度1024→16。它检验整套双端VAE替换，不能把差值单独归因于未来Teacher。每个未来时间位置仍独立编码，没有时间池化。

Wan2.1 VAE保留官方**384维单头BF16 Math SDPA**；DiT和Scorer为BF16＋Flash，Flow去噪2步。BF16总表中的Wan2.2双端VAE的官方例外是**640维**，两者不能混写。Wan2.2双端VAE的81.8099与本组79.5999同时跨DiT／VAE结构及目标几何，不能用作只切换VAE代际的对照。

#### Flow／Query生成与监督

| Action分支 | Register分支 | 未来监督 | 实际DiT前向次数 | NC | DAC | EP | TTC | PDMS | Δ对BF16 A28 | 来源 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Flow | Flow | vMSE | 2 | 98.8474 | 98.7980 | 91.9610 | 96.0728 | 94.1422 | +0.0000 | [S01][r-a28_repeat_last] |
| Flow | Query L1 | 干净特征L1 | 2 | 98.6004 | 98.6580 | 91.6034 | 95.5788 | 93.6782 | -0.4639 | [S65][r-a28_register_query_l1_last] |
| Query L1 | Flow | vMSE | 2 | 98.6827 | 98.6827 | 92.2813 | 95.2659 | 93.8543 | -0.2878 | [S66][r-a28_action_query_l1_last] |
| Query L1 | Query L1 | 干净特征L1 | 1 | 98.5510 | 98.7897 | 92.4949 | 94.9860 | 93.8525 | -0.2897 | [S67][r-a28_both_query_l1_last] |

三组Query的PDMS点估计均低于Flow／Flow基线：Register Query、Action Query、双Query分别为93.6782、93.8543、93.8525。Action Query与双Query只差+0.0018分；本批是单份最终权重、seed2的复测，没有新增多训练种子或配对置信区间，不能据此建立稳定排名，也不沿用历史FP32的区间。

Query支路使用可学习query、timestep＝0与直接读出；Register Query还将未来监督由vMSE改为干净特征L1。因此这组检验的是生成方式与适用监督的组合。混合模式仍由Flow支路执行2次DiT前向；**双Query仅1次直接前向、0步去噪**，配置中的`num_inference_steps: 2`对它不产生两次调用。尚无本批Query配置的实际时延测量，调用次数不能直接换算为倍数加速。

#### 训练数据量

| A28训练数据 | 训练场景 | 独立val场景 | 训练轮数 | Optimizer updates | NC | DAC | EP | TTC | PDMS | Δ对BF16全量 | 来源 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1/4 navtrain | 21,278 | 18,179 | 25 | 8,325 | 98.8844 | 98.4522 | 85.6872 | 95.8258 | 91.2172 | -2.9250 | [S68][r-quarter_a28_last] |
| 1/2 navtrain | 42,555 | 18,179 | 25 | 16,625 | 98.9379 | 98.6992 | 89.5119 | 96.2292 | 93.1452 | -0.9969 | [S69][r-half_a28_last] |
| 全量navtrain | 85,109 | 18,179 | 25 | 33,250 | 98.8474 | 98.7980 | 91.9610 | 96.0728 | 94.1422 | +0.0000 | [S01][r-a28_repeat_last] |

同一A28配方与BF16测试口径下，1/4→1/2→全量的PDMS为91.2172→93.1452→94.1422，增量分别为+1.9280、+0.9969分。EP同步从85.6872→89.5119→91.9610，而NC／DAC／TTC均保持较高水平，数据规模差异主要体现为推进能力提升。

1/4是既有半量的嵌套子集，保持978个训练log；三组使用相同18,179个独立val场景及完整navtest。固定25轮时，训练数据量、优化器与EMA更新次数、warmup和LR日程长度一起增加，因此这是同epoch预算的规模对照，不能分离纯数据效应与更多优化步骤。没有1/8 navtrain训练／复测记录；trainval的原val已参加训练，仍在Table 1单列。

同权重原FP32→BF16的9行对照、35行评分恢复与VAE完整重测证据见[BF16主文档](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/PAPER_TABLE_ORDER_BF16_FLASH_2STEP_RESULTS_20261117.md)和[本地核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/final_audit.json)。

### 5.18 六项历史loss权重的BF16复测（2026-11-23）

A22→A21的D8 vMSE→X-L1为+0.5028分，A21→历史A23的human vMSE→X-L1为+0.8342分；M17半量未来vMSE→X-L1为-0.1029分；全量A28 D8权重0.5→1.0为-0.2669分。均为同范围、同BF16＋Flash／2步、seed2的点估计；原FP32历史表保持独立。6份既有第25轮权重都已在本地完成12,146场景正式测试，不增加历史训练计数。分项、完整权重与原FP32对照见[BF16 loss消融文档](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/PAPER_TABLE_ORDER_BF16_FLASH_2STEP_RESULTS_20261117.md)和[本地结果](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/loss_bf16_flash2_local_20261123/REPORT.md)。

## 6. trainval单独列出：历史结果与当前复现

| 配方 | 历史全量navtrain | 历史trainval | 历史trainval增量 | 当前trainval复现 |
| --- | ---: | ---: | ---: | --- |
| A23 | [**93.9745**][r-old-A23] | [**94.5281**][r-F-A23] | +0.5536 | 未安排对应复现 |
| A27 | [**93.7682**][r-old-A27] | [**94.5229**][r-F-A27] | +0.7547 | 未安排对应复现 |
| A28 | [**94.2847**][r-old-A28] | [**94.7536**][r-F-A28] | +0.4689 | [**94.7841**][r-GF-a28_trainval]，相对历史trainval+0.0305 |
| A28 Proposal128 | 首轮[**94.4177**][r-GF-a28_proposals128]；重跑[**94.2674**][r-GF-a28_proposals128_repeat] | 不与历史64候选混比 | — | [**94.7908**][r-GF-a28_proposals128_trainval]；对当前同trainval64候选+0.0067 |
| A29／A30／A31 | 各自navtrain见第2节 | 未见同配方结果 | — | 不代填 |

当前trainval A28已完成25轮、40,350次更新及12,146场景正式测试，PDMS为[**94.7841**][r-GF-a28_trainval]。相对上一轮当前navtrain A28 94.0309提高+0.7532，区间[+0.3764, +1.1436]；相对本次再次复现94.0420提高+0.7421，区间[+0.3325, +1.1751]。历史同trainval配方F-A28为94.7536，本次仅+0.0305，区间[-0.2629, +0.3240]。103,288个训练场景、预训练原Action-DiT、H＋D8、EMA原生Register进入Scorer的基础配方一致；本次关闭DiT梯度检查点、未来教师batch从4增至32并启用推理K/V缓存。当前navtrain→trainval只改变训练范围及对应LR日程长度，网络与任务loss一致；场景数和优化步数仍同时增加，不能拆成纯数据收益。最后一轮val为96.8356，原val已参加训练，只作训练子集监测。

| trainval单列 | 正式navtest PDMS | Δ对同范围Proposal64 | 末轮val：训练子集监测 |
| --- | ---: | ---: | ---: |
| A28，Proposal64 | [**94.7841**][r-GF-a28_trainval] | +0.0000 | 96.8356 |
| A28，Proposal128 | [**94.7908**][r-GF-a28_proposals128_trainval] | +0.0067 | 97.3683 |

**trainval增加候选数没有出现同等幅度的收益。** 128个为94.7908，对同范围64个94.7841仅+0.0067，区间[-0.2973, +0.2982]；对128个navtrain重跑94.2674为+0.5234，区间[+0.1829, +0.8670]。navtrain→trainval还同时增加数据和更新次数；两个trainval末轮val均属于训练子集，不能拿它们与navtrain独立val直接排名。


[本次129份CSV、配置与配对统计核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a27_repeat_audit_20261108/evidence.json)。

## 7. 对复现差异及后续选择的判断

1. **当前A28不能继续与历史A28混用。** 原A28的全量收益仍能复现，但未来辅助和Register评分输入的增量方向随训练批次改变。A27两次为94.1242／93.6870，不能只取上次较高值判断评分输入；冻结未来DINOv3两次94.1366／93.9632，与A28的增量方向也发生反转，尚未建立稳定EMA胜负。
2. **训练条件确有漂移，已核验机制与最终分差的因果贡献须分开。** 旧全量训练结束后加入hist3软链接，使当前训练增加161个场景、1,271条有效D8轨迹／未来监督；主训练场景数仍为85,109。旧LR按85,000估计33,225步，当前按85,109估计33,250步，实际两次均训练33,250步。旧半量在补入之后训练，未出现同一GT覆盖变化。
3. **固定seed2并未固定所有CUDA反向数值。** 既有真实形状／真实loss探针已确认默认自动SDPA／Flash反向非逐位复现；严格确定性控制可消除重复探针差别，但现有正式训练未启用该控制。不能将旧／新0.2分都归因于Flash，也不能仅凭相似loss、val曲线证明训练条件完全一致；尚需控制GT覆盖、LR和确定性设置重训才能量化各项贡献。
4. **保留当前视觉适配，比直接双冻结更有实验依据。** 新双冻结相对最新A28下降1.4775，与历史半量双冻结的下降方向一致；双端DINOv2＋EMA与双端DINOv3＋EMA接近，只冻结未来DINOv3两次94.1366／93.9632均接近EMA，不支持“EMA必然更好”或“永久冻结必然更好”。

当前全参数训练两组分别91.2471／89.4255，均明显低于LoRA；在沿用A28优化配方下，“放开更多ViT参数”没有带来收益。全参数内EMA比冻结高1.8215，与LoRA下两教师接近应分开解释；初值与超参边界见5.12。
5. **DINOv2/DINOv3的pooling须按当前视觉和教师模式比较。** 本次预训练A28＋原RoPE、当前DINOv3 LoRA＋未来冻结DINOv2，原生Register→patch4为93.6771→94.0556，+0.3785；双端DINOv2 EMA同样改读出却为94.0391→93.6368，−0.4023。反差需保留，但当前编码器和教师更新模式也不同，不能单独归因于EMA。旧随机DiT冻结DINOv2/DINOv3 patch4 93.6196/93.1478继续保留。冻结DINOv3现有原生R 94.1366、EMA patch4 93.9413，预训练A28＋冻结DINOv3 patch4仍缺；不能把两个因素一起改变的结果当成纯编码器比较。
6. **先复验当前A23／A27／A28及冻结未来组，再决定默认配方。** 追加独立训练seed，保留同一GT快照、LR、位置及数值执行设置；位置四格中，原RoPE下全量预训练收益比去RoPE的微小排名更明确。本次trainval94.7841、navtrain再次复现94.0420、当前half93.2537构成预训练配方的增长曲线；数据与更新数仍未分开，随机原DiT及Method17的half缺口仍保留。

7. **增加候选数目前有比细微教师排名更明确的单轮证据。** 16／32／64为92.7522／93.5364／94.0420，128两次94.4177／94.2674，256为94.4870；256是当前全量navtrain最高点估计。128重跑的增量区间跨0，256相对128的两项区间也跨0，不能宣布候选越多必然越好；trainval128仅比64高0.0067。成本与跨训练seed稳定性仍待验证，详见5.13。

[全量监督／LR漂移审计](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_full_reproduction_audit_20261104/evidence.json) · [A系列复现与反向数值审计](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_family_reproduction_audit_20261105/evidence.json) · [冻结教师对照审计](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dinov3_freeze_comparison_20261106/evidence.json)。

## 8. 未固定种子之前的结果：仅作参考

这张表只保留旧训练第一次评测的原始记录，不能用来判断新旧训练落差；旧测试未统一逐场景种子，且精度以各自记录为准。正式比较始终采用第2节的固定seed补测列。

| 编号 | 旧第一次测试，未统一逐场景seed | 同一旧权重固定seed2／FP32 | 当前独立重训seed2／FP32 |
| --- | ---: | ---: | ---: |
| A23 | [93.8045][legacy-A23]（32-true） | [**93.9745**][r-old-A23] | [**93.8339**][r-new-A23] |
| A27 | [93.6800][legacy-A27]（32-true） | [**93.7682**][r-old-A27] | [**94.1242**][r-new-A27] |
| A28 | [94.2064][legacy-A28]（32-true） | [**94.2847**][r-old-A28] | [**94.0309**][r-new-A28] |
| A29 | [93.9965][legacy-A29]（32-true） | [**93.9234**][r-old-A29] | [**93.9020**][r-new-A29] |
| A30 | [94.0942][legacy-A30]（32-true） | [**94.0133**][r-old-A30] | [**93.8645**][r-new-A30] |
| A31 | 本配方直接完成seed2／FP32测试，无单独旧未固定seed值 | [**93.4454**][r-A31] | 未见原样独立复现 |

## 9. 分项指标与证据入口

下表均为全量navtrain正式测试。NC、DAC、EP、TTC、C、DDC为对应原始CSV分项乘100，不能直接用分项均值精确还原平均PDMS。

| 记录 | PDMS | NC | DAC | EP | TTC | C | DDC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| old-A23 | 93.9745 | 99.0161 | 99.1602 | 90.2221 | 96.9126 | 100.0000 | 96.7356 |
| new-A23 | 93.8339 | 98.7568 | 98.9379 | 91.1352 | 96.0151 | 100.0000 | 96.9331 |
| old-A27 | 93.7682 | 98.8474 | 98.7815 | 90.5079 | 96.6903 | 100.0000 | 96.7932 |
| new-A27 | 94.1242 | 98.8803 | 99.0203 | 91.0145 | 96.6985 | 100.0000 | 96.8138 |
| old-A28 | 94.2847 | 98.9338 | 98.8885 | 92.0088 | 96.1880 | 100.0000 | 96.6862 |
| new-A28 | 94.0309 | 98.8185 | 98.8227 | 92.0827 | 95.6447 | 100.0000 | 96.7026 |
| old-A29 | 93.9234 | 98.8474 | 98.9132 | 90.7689 | 96.6079 | 100.0000 | 96.8467 |
| new-A29 | 93.9020 | 98.7774 | 98.8721 | 90.7770 | 96.6244 | 100.0000 | 97.0443 |
| old-A30 | 94.0133 | 98.8350 | 98.7733 | 91.9634 | 95.7846 | 100.0000 | 96.3321 |
| new-A30 | 93.8645 | 98.7239 | 98.7650 | 91.6549 | 95.7682 | 99.9918 | 96.3609 |
| A31 | 93.4454 | 98.5839 | 98.4522 | 91.8545 | 95.0683 | 100.0000 | 96.5462 |
| A28-pretrained_no_rope | 93.7786 | 98.6868 | 98.6498 | 91.7278 | 95.7023 | 100.0000 | 96.5338 |
| GF-original_random_rope | 93.2825 | 98.4974 | 98.2710 | 91.5093 | 95.2989 | 100.0000 | 96.8673 |
| GF-a28_frozen_future | 94.1366 | 98.9462 | 98.7733 | 91.9948 | 95.9904 | 100.0000 | 96.4803 |
| GF-a28_frozen_both | 92.5646 | 98.8021 | 98.3369 | 89.3790 | 95.5459 | 100.0000 | 96.8714 |
| GF-a28_dino_patch4 | 93.9413 | 98.7527 | 98.8391 | 91.8537 | 95.7517 | 100.0000 | 96.6738 |
| GF-a28_vae_patch4 | 93.7713 | 98.6745 | 98.7815 | 91.7162 | 95.5706 | 100.0000 | 96.7520 |
| GF-a28_dinov2_ema | 94.0391 | 98.7650 | 98.8391 | 92.0082 | 95.7929 | 100.0000 | 96.6326 |
| GF-a28_dinov2_frozen | 93.6771 | 98.6745 | 98.6004 | 91.8162 | 95.5047 | 99.9918 | 96.4844 |
| GF-wan21_1p3b | 84.3662 | 97.9623 | 97.3325 | 74.0317 | 92.7960 | 99.9671 | 96.9084 |
| GF-a28_trainval | 94.7841 | 99.0491 | 99.2590 | 92.5735 | 96.3033 | 99.9918 | 96.9043 |
| GF-a28_repeat | 94.0420 | 98.8597 | 98.7074 | 91.8633 | 96.0316 | 100.0000 | 96.5297 |
| GF-a28_shared_vit | 93.8786 | 98.7774 | 98.6745 | 91.8837 | 95.7270 | 100.0000 | 96.6450 |
| GF-a28_register_first | 93.8193 | 98.7691 | 98.7239 | 91.9206 | 95.4965 | 99.9918 | 96.5091 |
| GF-a28_bidirectional | 94.0517 | 98.7280 | 98.8968 | 92.0112 | 95.7435 | 100.0000 | 96.6038 |
| GF-a28_sam1_patch4 | 93.7514 | 98.6374 | 98.9050 | 91.7497 | 95.2330 | 100.0000 | 96.6203 |
| GF-a28_sam3_patch4 | 93.8918 | 98.8597 | 98.7980 | 92.0374 | 95.4141 | 100.0000 | 96.5544 |
| GF-a28_vjepa2_patch4 | 93.7260 | 98.8062 | 98.6992 | 92.0160 | 95.2083 | 100.0000 | 96.5791 |
| GF-a28_vjepa21_patch4 | 94.0265 | 98.8350 | 98.8474 | 91.9720 | 95.7188 | 100.0000 | 96.6615 |
| GF-a28_d8_weight1 | 93.9214 | 98.6621 | 98.7650 | 91.7939 | 95.8423 | 100.0000 | 96.6820 |
| GF-a28_dinov2_ema_patch4 | 93.6368 | 98.7733 | 98.6004 | 91.7659 | 95.3647 | 99.9918 | 96.6656 |
| GF-a28_sam1_both_ema_patch4 | 92.5093 | 98.9091 | 98.6004 | 88.1961 | 96.0975 | 99.9835 | 96.5050 |
| GF-a28_vjepa21_both_ema_patch4 | 94.0718 | 99.0120 | 98.7321 | 91.2596 | 96.5832 | 99.9918 | 96.8837 |
| GF-a28_human_only_no_future | 92.7323 | 98.7980 | 98.7239 | 88.7128 | 96.0728 | 99.9918 | 97.5836 |
| GF-a28_vjepa2_both_ema_patch4 | 91.3867 | 98.9626 | 98.6580 | 85.4453 | 96.0810 | 99.9918 | 96.8220 |
| GF-a28_dinov2_frozen_patch4 | 94.0556 | 98.7938 | 98.8556 | 92.1093 | 95.6529 | 100.0000 | 96.5338 |
| GF-a28_sam3_both_ema_patch4 | 93.1880 | 99.0532 | 98.6662 | 89.5367 | 96.3280 | 99.9918 | 96.8096 |
| GF-a28_frozen_future_repeat | 93.9632 | 98.7197 | 98.8144 | 91.9304 | 95.7270 | 100.0000 | 96.4433 |
| GF-a28_proposals16 | 92.7522 | 98.8350 | 98.2134 | 89.8676 | 95.6282 | 100.0000 | 97.5465 |
| GF-a28_proposals32 | 93.5364 | 98.8474 | 98.5674 | 91.2481 | 95.6035 | 99.9918 | 97.2131 |
| GF-a28_proposals128 | 94.4177 | 98.8597 | 98.9956 | 92.6891 | 95.7105 | 100.0000 | 96.1181 |
| GF-a28_future_4s1hz | 93.9100 | 98.8432 | 98.7074 | 92.0724 | 95.5129 | 100.0000 | 96.4721 |
| GF-a28_future_2s2hz | 93.7108 | 98.7856 | 98.6333 | 91.6994 | 95.5788 | 100.0000 | 96.4021 |
| GF-a28_diverse4 | 93.8798 | 98.7527 | 98.7815 | 91.8952 | 95.5706 | 100.0000 | 96.6697 |
| GF-a28_diverse2 | 93.1503 | 98.7815 | 98.9297 | 89.7654 | 95.7270 | 99.9753 | 97.5918 |
| GF-a28_full_vit_ema | 91.2471 | 96.7067 | 97.8017 | 91.8229 | 91.4046 | 100.0000 | 95.7270 |
| GF-a28_full_vit_frozen_future | 89.4255 | 97.3613 | 96.6656 | 87.4382 | 92.5408 | 99.9918 | 95.6941 |
| GF-a28_register_avg1 | 94.0220 | 98.6827 | 98.8391 | 92.0122 | 95.7105 | 100.0000 | 96.6985 |
| GF-a28_proposals256 | 94.4870 | 98.9009 | 98.9544 | 92.6792 | 95.9822 | 100.0000 | 95.7682 |
| GF-a28_proposals128_repeat | 94.2674 | 98.8309 | 98.9050 | 92.5893 | 95.6035 | 99.9918 | 96.4803 |
| GF-a28_current_registers | 92.9164 | 98.6539 | 98.5263 | 90.7318 | 94.8460 | 99.9918 | 96.5256 |
| GF-a28_current_patch1 | 92.5637 | 98.5180 | 98.4686 | 90.2486 | 94.5743 | 100.0000 | 96.2951 |
| GF-a28_current_patch4 | 92.8907 | 98.5674 | 98.3287 | 90.8332 | 94.8872 | 99.9918 | 96.4556 |
| GF-a28_current_patch16 | 93.2535 | 98.5633 | 98.5839 | 91.2293 | 95.0766 | 100.0000 | 96.7685 |
| GF-a28_current_patch64 | 93.7573 | 98.8474 | 98.5921 | 91.7342 | 95.6611 | 100.0000 | 96.6203 |
| GF-a28_dinov3_vitb_ema | 93.4319 | 98.7733 | 98.6004 | 90.8053 | 95.8176 | 100.0000 | 96.5915 |
| GF-a28_dinov3_vithplus_ema | 93.4925 | 98.5386 | 98.5016 | 92.0456 | 94.9284 | 100.0000 | 96.7397 |
| GF-a28_register_query_l1 | 93.8044 | 98.7486 | 98.6251 | 91.6459 | 95.8011 | 100.0000 | 96.5997 |
| GF-a28_action_query_l1 | 93.8881 | 98.6662 | 98.7074 | 92.2602 | 95.3483 | 100.0000 | 96.4145 |
| GF-a28_both_query_l1 | 93.8164 | 98.5098 | 98.7897 | 92.4579 | 94.9531 | 100.0000 | 96.4968 |
| GF-a28_vae_both_frozen_patch4 | 81.4411 | 97.6206 | 93.6193 | 71.7098 | 92.9195 | 99.9918 | 96.1716 |
| GF-a28_register_avg1_repeat | 93.9654 | 98.7527 | 98.8721 | 91.9480 | 95.5870 | 100.0000 | 96.4844 |
| GF-a28_vjepa21_both_ema_patch4_repeat2 | 93.9822 | 98.9544 | 98.7239 | 91.5314 | 96.1551 | 100.0000 | 96.8096 |
| GF-a28_register_avg2 | 93.8798 | 98.7733 | 98.6827 | 91.8912 | 95.7023 | 99.9918 | 96.6203 |
| GF-a28_block_diagonal | 93.9642 | 98.8309 | 98.6827 | 92.0173 | 95.7188 | 99.9918 | 96.7685 |
| GF-a28_dinov3_vits_ema | 93.5439 | 98.9420 | 98.8474 | 90.3795 | 96.0975 | 100.0000 | 96.8920 |
| GF-a28_dinov2_ema_repeat | 93.7801 | 98.8721 | 98.6415 | 92.0070 | 95.4471 | 100.0000 | 96.8837 |
| GF-a28_vjepa21_both_ema_patch4_repeat | 94.0657 | 99.0861 | 98.7403 | 91.3203 | 96.4927 | 100.0000 | 96.8014 |
| GF-a27_repeat | 93.6870 | 98.7856 | 98.6827 | 90.5608 | 96.5997 | 100.0000 | 96.8302 |

[本专项逐场景核验、CSV指纹、配对区间和运行截点](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_family_summary_20261106/evidence.json)。每个正式记录的CSV、实际配置、最终权重、种子协议如下；链接均已检查存在。

| 记录 | 数据范围 | 正式CSV与种子协议 | 配置与权重 |
| --- | --- | --- | --- |
| old-A23：A23历史训练／固定seed补测 | 全量navtrain | [CSV][r-old-A23] · [种子协议][s-old-A23] | [配置快照][c-old-A23] · [权重][k-old-A23] |
| new-A23：A23当前代码复现 | 全量navtrain | [CSV][r-new-A23] · [种子协议][s-new-A23] | [配置快照][c-new-A23] · [权重][k-new-A23] |
| old-A27：A27历史训练／固定seed补测 | 全量navtrain | [CSV][r-old-A27] · [种子协议][s-old-A27] | [配置快照][c-old-A27] · [权重][k-old-A27] |
| new-A27：A27当前代码复现 | 全量navtrain | [CSV][r-new-A27] · [种子协议][s-new-A27] | [配置快照][c-new-A27] · [权重][k-new-A27] |
| old-A28：A28历史训练／固定seed补测 | 全量navtrain | [CSV][r-old-A28] · [种子协议][s-old-A28] | [配置快照][c-old-A28] · [权重][k-old-A28] |
| new-A28：A28当前代码复现 | 全量navtrain | [CSV][r-new-A28] · [种子协议][s-new-A28] | [配置快照][c-new-A28] · [权重][k-new-A28] |
| old-A29：A29历史训练／固定seed补测 | 全量navtrain | [CSV][r-old-A29] · [种子协议][s-old-A29] | [配置快照][c-old-A29] · [权重][k-old-A29] |
| new-A29：A29当前代码复现 | 全量navtrain | [CSV][r-new-A29] · [种子协议][s-new-A29] | [配置快照][c-new-A29] · [权重][k-new-A29] |
| old-A30：A30历史训练／固定seed补测 | 全量navtrain | [CSV][r-old-A30] · [种子协议][s-old-A30] | [配置快照][c-old-A30] · [权重][k-old-A30] |
| new-A30：A30当前代码复现 | 全量navtrain | [CSV][r-new-A30] · [种子协议][s-new-A30] | [配置快照][c-new-A30] · [权重][k-new-A30] |
| A31：A31随机＋无RoPE／学习PE | 全量navtrain | [CSV][r-A31] · [种子协议][s-A31] | [配置快照][c-A31] · [权重][k-A31] |
| A28-pretrained_no_rope：预训练A28：无RoPE＋学习PE | 全量navtrain | [CSV][r-A28-pretrained_no_rope] · [种子协议][s-A28-pretrained_no_rope] | [配置快照][c-A28-pretrained_no_rope] · [权重][k-A28-pretrained_no_rope] |
| GF-original_random_rope：随机原DiT：原continuous RoPE | 全量navtrain | [CSV][r-GF-original_random_rope] · [种子协议][s-GF-original_random_rope] | [配置快照][c-GF-original_random_rope] · [权重][k-GF-original_random_rope] |
| GF-original_random_no_register：随机原DiT：无未来，H＋D8 | 全量navtrain | [CSV][r-GF-original_random_no_register] · [种子协议][s-GF-original_random_no_register] | [配置快照][c-GF-original_random_no_register] · [权重][k-GF-original_random_no_register] |
| GF-original_random_register_aux：随机原DiT：未来仅辅助，H＋D8 | 全量navtrain | [CSV][r-GF-original_random_register_aux] · [种子协议][s-GF-original_random_register_aux] | [配置快照][c-GF-original_random_register_aux] · [权重][k-GF-original_random_register_aux] |
| GF-a28_frozen_future：只冻结未来DINOv3，当前LoRA训练 | 全量navtrain | [CSV][r-GF-a28_frozen_future] · [种子协议][s-GF-a28_frozen_future] | [配置快照][c-GF-a28_frozen_future] · [权重][k-GF-a28_frozen_future] |
| GF-a28_frozen_both：当前/未来DINOv3都冻结，当前不创建LoRA | 全量navtrain | [CSV][r-GF-a28_frozen_both] · [种子协议][s-GF-a28_frozen_both] | [配置快照][c-GF-a28_frozen_both] · [权重][k-GF-a28_frozen_both] |
| GF-a28_dino_patch4：双端DINOv3，当前LoRA＋未来EMA patch池化4个 | 全量navtrain | [CSV][r-GF-a28_dino_patch4] · [种子协议][s-GF-a28_dino_patch4] | [配置快照][c-GF-a28_dino_patch4] · [权重][k-GF-a28_dino_patch4] |
| GF-a28_vae_patch4：未来冻结Wan2.2 VAE patch池化4个 | 全量navtrain | [CSV][r-GF-a28_vae_patch4] · [种子协议][s-GF-a28_vae_patch4] | [配置快照][c-GF-a28_vae_patch4] · [权重][k-GF-a28_vae_patch4] |
| GF-a28_dinov2_ema：当前/未来DINOv2-L，未来EMA原生4R | 全量navtrain | [CSV][r-GF-a28_dinov2_ema] · [种子协议][s-GF-a28_dinov2_ema] | [配置快照][c-GF-a28_dinov2_ema] · [权重][k-GF-a28_dinov2_ema] |
| GF-a28_dinov2_frozen：当前DINOv3，未来冻结DINOv2-L原生4R | 全量navtrain | [CSV][r-GF-a28_dinov2_frozen] · [种子协议][s-GF-a28_dinov2_frozen] | [配置快照][c-GF-a28_dinov2_frozen] · [权重][k-GF-a28_dinov2_frozen] |
| GF-wan21_1p3b：原生Wan2.1 1.3B预训练主干，全量 | 全量navtrain | [CSV][r-GF-wan21_1p3b] · [种子协议][s-GF-wan21_1p3b] | [配置快照][c-GF-wan21_1p3b] · [权重][k-GF-wan21_1p3b] |
| NPE-dino_patch4：随机原DiT＋学习PE：DINOv3 EMA patch4（A32） | 全量navtrain | [CSV][r-NPE-dino_patch4] · [种子协议][s-NPE-dino_patch4] | [配置快照][c-NPE-dino_patch4] · [权重][k-NPE-dino_patch4] |
| PT-dinov2_ema：随机原DiT＋学习PE：双端DINOv2 EMA patch4 | 全量navtrain | [CSV][r-PT-dinov2_ema] · [种子协议][s-PT-dinov2_ema] | [配置快照][c-PT-dinov2_ema] · [权重][k-PT-dinov2_ema] |
| PT-dinov2_frozen：随机原DiT＋学习PE：未来冻结DINOv2 patch4 | 全量navtrain | [CSV][r-PT-dinov2_frozen] · [种子协议][s-PT-dinov2_frozen] | [配置快照][c-PT-dinov2_frozen] · [权重][k-PT-dinov2_frozen] |
| PT-dinov3_frozen：随机原DiT＋学习PE：未来冻结DINOv3 patch4 | 全量navtrain | [CSV][r-PT-dinov3_frozen] · [种子协议][s-PT-dinov3_frozen] | [配置快照][c-PT-dinov3_frozen] · [权重][k-PT-dinov3_frozen] |
| PT-sam1_frozen：随机原DiT＋学习PE：未来冻结SAM1 patch4 | 全量navtrain | [CSV][r-PT-sam1_frozen] · [种子协议][s-PT-sam1_frozen] | [配置快照][c-PT-sam1_frozen] · [权重][k-PT-sam1_frozen] |
| PT-sam3_frozen：随机原DiT＋学习PE：未来冻结SAM3 patch4 | 全量navtrain | [CSV][r-PT-sam3_frozen] · [种子协议][s-PT-sam3_frozen] | [配置快照][c-PT-sam3_frozen] · [权重][k-PT-sam3_frozen] |
| PT-vjepa2_frozen：随机原DiT＋学习PE：未来冻结V-JEPA2 patch4 | 全量navtrain | [CSV][r-PT-vjepa2_frozen] · [种子协议][s-PT-vjepa2_frozen] | [配置快照][c-PT-vjepa2_frozen] · [权重][k-PT-vjepa2_frozen] |
| PT-vjepa21_frozen：随机原DiT＋学习PE：未来冻结V-JEPA2.1 patch4 | 全量navtrain | [CSV][r-PT-vjepa21_frozen] · [种子协议][s-PT-vjepa21_frozen] | [配置快照][c-PT-vjepa21_frozen] · [权重][k-PT-vjepa21_frozen] |
| H-a23：H-a23 | 半量navtrain | [CSV][r-H-a23] · [种子协议][s-H-a23] | [配置快照][c-H-a23] · [权重][k-H-a23] |
| H-a27：H-a27 | 半量navtrain | [CSV][r-H-a27] · [种子协议][s-H-a27] | [配置快照][c-H-a27] · [权重][k-H-a27] |
| H-a28：H-a28 | 半量navtrain | [CSV][r-H-a28] · [种子协议][s-H-a28] | [配置快照][c-H-a28] · [权重][k-H-a28] |
| H-a28_random_dit：H-a28_random_dit | 半量navtrain | [CSV][r-H-a28_random_dit] · [种子协议][s-H-a28_random_dit] | [配置快照][c-H-a28_random_dit] · [权重][k-H-a28_random_dit] |
| H-a28_shared_vit：H-a28_shared_vit | 半量navtrain | [CSV][r-H-a28_shared_vit] · [种子协议][s-H-a28_shared_vit] | [配置快照][c-H-a28_shared_vit] · [权重][k-H-a28_shared_vit] |
| H-a28_frozen_vit：H-a28_frozen_vit | 半量navtrain | [CSV][r-H-a28_frozen_vit] · [种子协议][s-H-a28_frozen_vit] | [配置快照][c-H-a28_frozen_vit] · [权重][k-H-a28_frozen_vit] |
| H-a28_frozen_vit_no_lora：H-a28_frozen_vit_no_lora | 半量navtrain | [CSV][r-H-a28_frozen_vit_no_lora] · [种子协议][s-H-a28_frozen_vit_no_lora] | [配置快照][c-H-a28_frozen_vit_no_lora] · [权重][k-H-a28_frozen_vit_no_lora] |
| H-a28_patch16：H-a28_patch16 | 半量navtrain | [CSV][r-H-a28_patch16] · [种子协议][s-H-a28_patch16] | [配置快照][c-H-a28_patch16] · [权重][k-H-a28_patch16] |
| H-a28_vae16：H-a28_vae16 | 半量navtrain | [CSV][r-H-a28_vae16] · [种子协议][s-H-a28_vae16] | [配置快照][c-H-a28_vae16] · [权重][k-H-a28_vae16] |
| H-a28_learned_pe_no_rope：H-a28_learned_pe_no_rope | 半量navtrain | [CSV][r-H-a28_learned_pe_no_rope] · [种子协议][s-H-a28_learned_pe_no_rope] | [配置快照][c-H-a28_learned_pe_no_rope] · [权重][k-H-a28_learned_pe_no_rope] |
| H-a28_register_first：H-a28_register_first | 半量navtrain | [CSV][r-H-a28_register_first] · [种子协议][s-H-a28_register_first] | [配置快照][c-H-a28_register_first] · [权重][k-H-a28_register_first] |
| H-a28_bidirectional：H-a28_bidirectional | 半量navtrain | [CSV][r-H-a28_bidirectional] · [种子协议][s-H-a28_bidirectional] | [配置快照][c-H-a28_bidirectional] · [权重][k-H-a28_bidirectional] |
| H-a28_wan21_1p3b：H-a28_wan21_1p3b | 半量navtrain | [CSV][r-H-a28_wan21_1p3b] · [种子协议][s-H-a28_wan21_1p3b] | [配置快照][c-H-a28_wan21_1p3b] · [权重][k-H-a28_wan21_1p3b] |
| H-a28_wan5b：H-a28_wan5b | 半量navtrain | [CSV][r-H-a28_wan5b] · [种子协议][s-H-a28_wan5b] | [配置快照][c-H-a28_wan5b] · [权重][k-H-a28_wan5b] |
| H-a28-reproduction：半量A28当前加速复现 | 半量navtrain | [CSV][r-H-a28-reproduction] · [种子协议][s-H-a28-reproduction] | [配置快照][c-H-a28-reproduction] · [权重][k-H-a28-reproduction] |
| F-A23：F-A23历史trainval | trainval | [CSV][r-F-A23] · [种子协议][s-F-A23] | [配置快照][c-F-A23] · [权重][k-F-A23] |
| F-A27：F-A27历史trainval | trainval | [CSV][r-F-A27] · [种子协议][s-F-A27] | [配置快照][c-F-A27] · [权重][k-F-A27] |
| F-A28：F-A28历史trainval | trainval | [CSV][r-F-A28] · [种子协议][s-F-A28] | [配置快照][c-F-A28] · [权重][k-F-A28] |
| GF-a28_trainval：A28当前加速复现：全量trainval | trainval | [CSV][r-GF-a28_trainval] · [种子协议][s-GF-a28_trainval] | [配置快照][c-GF-a28_trainval] · [权重][k-GF-a28_trainval] |
| GF-a28_repeat：A28再次复现：EMA原生Register | 全量navtrain | [CSV][r-GF-a28_repeat] · [种子协议][s-GF-a28_repeat] | [配置快照][c-GF-a28_repeat] · [权重][k-GF-a28_repeat] |
| GF-a28_shared_vit：共享当前ViT实时权重，未来stop-grad，不用EMA | 全量navtrain | [CSV][r-GF-a28_shared_vit] · [种子协议][s-GF-a28_shared_vit] | [配置快照][c-GF-a28_shared_vit] · [权重][k-GF-a28_shared_vit] |
| GF-a28_register_first：Register前置，保持单向可见性 | 全量navtrain | [CSV][r-GF-a28_register_first] · [种子协议][s-GF-a28_register_first] | [配置快照][c-GF-a28_register_first] · [权重][k-GF-a28_register_first] |
| GF-a28_bidirectional：Action与Register双向可见 | 全量navtrain | [CSV][r-GF-a28_bidirectional] · [种子协议][s-GF-a28_bidirectional] | [配置快照][c-GF-a28_bidirectional] · [权重][k-GF-a28_bidirectional] |
| GF-a28_sam1_patch4：未来冻结SAM1 ViT-L patch4 | 全量navtrain | [CSV][r-GF-a28_sam1_patch4] · [种子协议][s-GF-a28_sam1_patch4] | [配置快照][c-GF-a28_sam1_patch4] · [最终权重][k-GF-a28_sam1_patch4] |
| GF-a28_sam3_patch4：未来冻结SAM3官方图像主干 patch4 | 全量navtrain | [CSV][r-GF-a28_sam3_patch4] · [种子协议][s-GF-a28_sam3_patch4] | [配置快照][c-GF-a28_sam3_patch4] · [最终权重][k-GF-a28_sam3_patch4] |
| GF-a28_vjepa2_patch4：未来冻结V-JEPA2 ViT-L patch4 | 全量navtrain | [CSV][r-GF-a28_vjepa2_patch4] · [种子协议][s-GF-a28_vjepa2_patch4] | [配置快照][c-GF-a28_vjepa2_patch4] · [最终权重][k-GF-a28_vjepa2_patch4] |
| GF-a28_vjepa21_patch4：未来独立冻结V-JEPA2.1 ViT-L patch4 | 全量navtrain | [CSV][r-GF-a28_vjepa21_patch4] · [种子协议][s-GF-a28_vjepa21_patch4] | [配置快照][c-GF-a28_vjepa21_patch4] · [最终权重][k-GF-a28_vjepa21_patch4] |
| GF-a28_d8_weight1：A28：D8轨迹loss权重0.5→1.0 | 全量navtrain | [CSV][r-GF-a28_d8_weight1] · [种子协议][s-GF-a28_d8_weight1] | [配置快照][c-GF-a28_d8_weight1] · [最终权重][k-GF-a28_d8_weight1] |
| GF-a28_dinov2_ema_patch4：双端DINOv2 EMA：未来原生patch池化4个 | 全量navtrain | [CSV][r-GF-a28_dinov2_ema_patch4] · [种子协议][s-GF-a28_dinov2_ema_patch4] | [配置快照][c-GF-a28_dinov2_ema_patch4] · [最终权重][k-GF-a28_dinov2_ema_patch4] |
| GF-a28_sam1_both_ema_patch4：双端SAM1 LoRA＋未来EMA patch4 | 全量navtrain | [CSV][r-GF-a28_sam1_both_ema_patch4] · [种子协议][s-GF-a28_sam1_both_ema_patch4] | [配置快照][c-GF-a28_sam1_both_ema_patch4] · [最终权重][k-GF-a28_sam1_both_ema_patch4] |
| GF-a28_vjepa21_both_ema_patch4：双端V-JEPA2.1 LoRA＋未来EMA patch4 | 全量navtrain | [CSV][r-GF-a28_vjepa21_both_ema_patch4] · [种子协议][s-GF-a28_vjepa21_both_ema_patch4] | [配置快照][c-GF-a28_vjepa21_both_ema_patch4] · [最终权重][k-GF-a28_vjepa21_both_ema_patch4] |
| GF-a28_human_only_no_future：仅human、无未来baseline | 全量navtrain | [CSV][r-GF-a28_human_only_no_future] · [种子协议][s-GF-a28_human_only_no_future] | [配置快照][c-GF-a28_human_only_no_future] · [最终权重][k-GF-a28_human_only_no_future] |
| GF-a28_vjepa2_both_ema_patch4：双端V-JEPA2 LoRA＋未来EMA patch4 | 全量navtrain | [CSV][r-GF-a28_vjepa2_both_ema_patch4] · [种子协议][s-GF-a28_vjepa2_both_ema_patch4] | [配置快照][c-GF-a28_vjepa2_both_ema_patch4] · [最终权重][k-GF-a28_vjepa2_both_ema_patch4] |
| GF-a28_dinov2_frozen_patch4：当前DINOv3＋未来冻结DINOv2 patch4 | 全量navtrain | [CSV][r-GF-a28_dinov2_frozen_patch4] · [种子协议][s-GF-a28_dinov2_frozen_patch4] | [配置快照][c-GF-a28_dinov2_frozen_patch4] · [最终权重][k-GF-a28_dinov2_frozen_patch4] |
| GF-a28_sam3_both_ema_patch4：双端SAM3 LoRA＋未来EMA patch4 | 全量navtrain | [CSV][r-GF-a28_sam3_both_ema_patch4] · [种子协议][s-GF-a28_sam3_both_ema_patch4] | [配置快照][c-GF-a28_sam3_both_ema_patch4] · [最终权重][k-GF-a28_sam3_both_ema_patch4] |
| GF-a28_frozen_future_repeat：独立冻结未来DINOv3同配方重复 | 全量navtrain | [CSV][r-GF-a28_frozen_future_repeat] · [种子协议][s-GF-a28_frozen_future_repeat] | [配置快照][c-GF-a28_frozen_future_repeat] · [最终权重][k-GF-a28_frozen_future_repeat] |
| GF-a28_proposals16：A28 Proposal16，训测候选数一致 | 全量navtrain | [CSV][r-GF-a28_proposals16] · [种子协议][s-GF-a28_proposals16] | [配置快照][c-GF-a28_proposals16] · [最终权重][k-GF-a28_proposals16] |
| GF-a28_proposals32：Proposal 32 | 全量navtrain | [CSV][r-GF-a28_proposals32] · [种子协议][s-GF-a28_proposals32] | [配置快照][c-GF-a28_proposals32] · [最终权重][k-GF-a28_proposals32] |
| GF-a28_proposals128：Proposal 128 | 全量navtrain | [CSV][r-GF-a28_proposals128] · [种子协议][s-GF-a28_proposals128] | [配置快照][c-GF-a28_proposals128] · [最终权重][k-GF-a28_proposals128] |
| GF-a28_future_4s1hz：未来4秒1Hz：4帧、16R | 全量navtrain | [CSV][r-GF-a28_future_4s1hz] · [种子协议][s-GF-a28_future_4s1hz] | [配置快照][c-GF-a28_future_4s1hz] · [最终权重][k-GF-a28_future_4s1hz] |
| GF-a28_future_2s2hz：未来2秒2Hz：4帧、16R | 全量navtrain | [CSV][r-GF-a28_future_2s2hz] · [种子协议][s-GF-a28_future_2s2hz] | [配置快照][c-GF-a28_future_2s2hz] · [最终权重][k-GF-a28_future_2s2hz] |
| GF-a28_diverse4：H＋0.5D4：各轨迹配自身未来 | 全量navtrain | [CSV][r-GF-a28_diverse4] · [种子协议][s-GF-a28_diverse4] | [配置快照][c-GF-a28_diverse4] · [最终权重][k-GF-a28_diverse4] |
| GF-a28_diverse2：H＋0.5D2，各轨迹配自身未来 | 全量navtrain | [CSV][r-GF-a28_diverse2] · [种子协议][s-GF-a28_diverse2] | [配置快照][c-GF-a28_diverse2] · [最终权重][k-GF-a28_diverse2] |
| GF-a28_full_vit_ema：当前DINOv3全参数训练＋未来EMA | 全量navtrain | [CSV][r-GF-a28_full_vit_ema] · [种子协议][s-GF-a28_full_vit_ema] | [配置快照][c-GF-a28_full_vit_ema] · [最终权重][k-GF-a28_full_vit_ema] |
| GF-a28_full_vit_frozen_future：当前DINOv3全参数训练＋未来永久冻结 | 全量navtrain | [CSV][r-GF-a28_full_vit_frozen_future] · [种子协议][s-GF-a28_full_vit_frozen_future] | [配置快照][c-GF-a28_full_vit_frozen_future] · [最终权重][k-GF-a28_full_vit_frozen_future] |
| GF-a28_register_avg1：每帧4个原生Register平均成1个，LoRA＋EMA | 全量navtrain | [CSV][r-GF-a28_register_avg1] · [种子协议][s-GF-a28_register_avg1] | [配置快照][c-GF-a28_register_avg1] · [最终权重][k-GF-a28_register_avg1] |
| GF-a28_proposals256：Proposal256 | 全量navtrain | [CSV][r-GF-a28_proposals256] · [种子协议][s-GF-a28_proposals256] | [实际配置][c-GF-a28_proposals256] · [最终权重][k-GF-a28_proposals256] |
| GF-a28_proposals128_repeat：Proposal128，同seed独立重跑 | 全量navtrain | [CSV][r-GF-a28_proposals128_repeat] · [种子协议][s-GF-a28_proposals128_repeat] | [实际配置][c-GF-a28_proposals128_repeat] · [最终权重][k-GF-a28_proposals128_repeat] |
| GF-a28_current_registers：当前改读4个原生Register，未来原生4R | 全量navtrain | [CSV][r-GF-a28_current_registers] · [种子协议][s-GF-a28_current_registers] | [实际配置][c-GF-a28_current_registers] · [最终权重][k-GF-a28_current_registers] |
| GF-a28_current_patch1：当前patch池化1个，未来EMA原生4R | 全量navtrain | [CSV][r-GF-a28_current_patch1] · [种子协议][s-GF-a28_current_patch1] | [实际配置][c-GF-a28_current_patch1] · [最终权重][k-GF-a28_current_patch1] |
| GF-a28_current_patch4：当前patch池化4个，未来EMA原生4R | 全量navtrain | [CSV][r-GF-a28_current_patch4] · [种子协议][s-GF-a28_current_patch4] | [实际配置][c-GF-a28_current_patch4] · [最终权重][k-GF-a28_current_patch4] |
| GF-a28_current_patch16：当前patch池化16个，未来EMA原生4R | 全量navtrain | [CSV][r-GF-a28_current_patch16] · [种子协议][s-GF-a28_current_patch16] | [实际配置][c-GF-a28_current_patch16] · [最终权重][k-GF-a28_current_patch16] |
| GF-a28_current_patch64：当前DINOv3 ViT-L原生patch池化64个，未来EMA原生4R | 全量navtrain | [CSV][r-GF-a28_current_patch64] · [种子协议][s-GF-a28_current_patch64] | [实际配置][c-GF-a28_current_patch64] · [最终权重][k-GF-a28_current_patch64] |
| GF-a28_dinov3_vitb_ema：双端DINOv3 ViT-B/16，当前LoRA＋未来EMA原生4R | 全量navtrain | [CSV][r-GF-a28_dinov3_vitb_ema] · [种子协议][s-GF-a28_dinov3_vitb_ema] | [实际配置][c-GF-a28_dinov3_vitb_ema] · [最终权重][k-GF-a28_dinov3_vitb_ema] |
| GF-a28_dinov3_vithplus_ema：双端DINOv3 ViT-H+＋EMA原生Register | 全量navtrain | [CSV][r-GF-a28_dinov3_vithplus_ema] · [种子协议][s-GF-a28_dinov3_vithplus_ema] | [实际配置][c-GF-a28_dinov3_vithplus_ema] · [最终权重][k-GF-a28_dinov3_vithplus_ema] |
| GF-a28_register_query_l1：Action生成＋Register Query L1对齐 | 全量navtrain | [CSV][r-GF-a28_register_query_l1] · [种子协议][s-GF-a28_register_query_l1] | [实际配置][c-GF-a28_register_query_l1] · [最终权重][k-GF-a28_register_query_l1] |
| GF-a28_action_query_l1：Action Query L1对齐＋Register生成 | 全量navtrain | [CSV][r-GF-a28_action_query_l1] · [种子协议][s-GF-a28_action_query_l1] | [实际配置][c-GF-a28_action_query_l1] · [最终权重][k-GF-a28_action_query_l1] |
| GF-a28_both_query_l1：Action／Register均Query L1对齐 | 全量navtrain | [CSV][r-GF-a28_both_query_l1] · [种子协议][s-GF-a28_both_query_l1] | [实际配置][c-GF-a28_both_query_l1] · [最终权重][k-GF-a28_both_query_l1] |
| GF-a28_vae_both_frozen_patch4：双端Wan2.2 VAE均冻结 | 全量navtrain | [CSV][r-GF-a28_vae_both_frozen_patch4] · [种子协议][s-GF-a28_vae_both_frozen_patch4] | [实际配置][c-GF-a28_vae_both_frozen_patch4] · [最终权重][k-GF-a28_vae_both_frozen_patch4] |
| GF-a28_register_avg1_repeat：每帧1个Register、共8个未来token：独立重跑 | 全量navtrain | [CSV][r-GF-a28_register_avg1_repeat] · [种子协议][s-GF-a28_register_avg1_repeat] | [实际配置][c-GF-a28_register_avg1_repeat] · [最终权重][k-GF-a28_register_avg1_repeat] |
| GF-a28_vjepa21_both_ema_patch4_repeat2：双端V-JEPA2.1＋EMA patch4：第三次训练 | 全量navtrain | [CSV][r-GF-a28_vjepa21_both_ema_patch4_repeat2] · [种子协议][s-GF-a28_vjepa21_both_ema_patch4_repeat2] | [实际配置][c-GF-a28_vjepa21_both_ema_patch4_repeat2] · [最终权重][k-GF-a28_vjepa21_both_ema_patch4_repeat2] |
| GF-a28_register_avg2：未来原生Register逐帧平均成2个 | 全量navtrain | [CSV][r-GF-a28_register_avg2] · [种子协议][s-GF-a28_register_avg2] | [实际配置][c-GF-a28_register_avg2] · [最终权重][k-GF-a28_register_avg2] |
| GF-a28_block_diagonal：Action／Register双向隔离mask | 全量navtrain | [CSV][r-GF-a28_block_diagonal] · [种子协议][s-GF-a28_block_diagonal] | [实际配置][c-GF-a28_block_diagonal] · [最终权重][k-GF-a28_block_diagonal] |
| GF-a28_dinov3_vits_ema：双端DINOv3 ViT-S/16，当前LoRA＋未来EMA | 全量navtrain | [CSV][r-GF-a28_dinov3_vits_ema] · [种子协议][s-GF-a28_dinov3_vits_ema] | [实际配置][c-GF-a28_dinov3_vits_ema] · [最终权重][k-GF-a28_dinov3_vits_ema] |
| GF-a28_dinov2_ema_repeat：双端DINOv2 LoRA＋EMA原生4R，同seed重跑 | 全量navtrain | [CSV][r-GF-a28_dinov2_ema_repeat] · [种子协议][s-GF-a28_dinov2_ema_repeat] | [实际配置][c-GF-a28_dinov2_ema_repeat] · [最终权重][k-GF-a28_dinov2_ema_repeat] |
| GF-a28_vjepa21_both_ema_patch4_repeat：双端V-JEPA2.1 LoRA＋EMA patch4，同seed重跑 | 全量navtrain | [CSV][r-GF-a28_vjepa21_both_ema_patch4_repeat] · [种子协议][s-GF-a28_vjepa21_both_ema_patch4_repeat] | [实际配置][c-GF-a28_vjepa21_both_ema_patch4_repeat] · [最终权重][k-GF-a28_vjepa21_both_ema_patch4_repeat] |
| GF-a28_proposals128_trainval：Proposal128，全量trainval | trainval | [CSV][r-GF-a28_proposals128_trainval] · [种子协议][s-GF-a28_proposals128_trainval] | [实际配置][c-GF-a28_proposals128_trainval] · [最终权重][k-GF-a28_proposals128_trainval] |
| GF-a27_repeat：A27第二次重跑：未来仅辅助，Scorer不读R | 全量navtrain | [CSV][r-GF-a27_repeat] · [种子协议][s-GF-a27_repeat] | [配置快照][c-GF-a27_repeat] · [最终权重][k-GF-a27_repeat] |


其它完整结果仍在[主实验总结](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/EXPERIMENT_RESULTS_SUMMARY.md)、[原半量总结](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/EXPERIMENT_RESULTS_SUMMARY.md)和[按数据量重新梳理](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/EXPERIMENT_REVIEW_BY_DATA_SCALE_20261102.md)中；本专项以指定A系列及A28的相关控制变量为核心。

[r-NPE-dino_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_dino_patch4/navtrain_random_pe_dino_patch4_seed2_20261101_014110/2026.11.02.01.21.42.csv
[c-NPE-dino_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/training_drivoR_navtrain_random_pe_dino_patch4/navtrain_random_pe_dino_patch4_seed2_20261101_014110/code/hydra/config.yaml
[s-NPE-dino_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_dino_patch4/navtrain_random_pe_dino_patch4_seed2_20261101_014110/seed_protocol.json
[k-NPE-dino_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/training_drivoR_navtrain_random_pe_dino_patch4/navtrain_random_pe_dino_patch4_seed2_20261101_014110/lightning_logs/version_0/checkpoints/last.ckpt
[r-PT-dinov2_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/eval_navtest_drivoR_navtrain_patch_teacher_dinov2_ema/navtrain_patch_teacher_dinov2_ema_seed2_20261101_204422/2026.11.03.01.07.45.csv
[c-PT-dinov2_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/training_drivoR_navtrain_patch_teacher_dinov2_ema/navtrain_patch_teacher_dinov2_ema_seed2_20261101_204422/code/hydra/config.yaml
[s-PT-dinov2_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/eval_navtest_drivoR_navtrain_patch_teacher_dinov2_ema/navtrain_patch_teacher_dinov2_ema_seed2_20261101_204422/seed_protocol.json
[k-PT-dinov2_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/training_drivoR_navtrain_patch_teacher_dinov2_ema/navtrain_patch_teacher_dinov2_ema_seed2_20261101_204422/lightning_logs/version_0/checkpoints/last.ckpt
[r-PT-dinov2_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/eval_navtest_drivoR_navtrain_patch_teacher_dinov2_frozen/navtrain_patch_teacher_dinov2_frozen_seed2_20261101_204422/2026.11.03.00.13.16.csv
[c-PT-dinov2_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/training_drivoR_navtrain_patch_teacher_dinov2_frozen/navtrain_patch_teacher_dinov2_frozen_seed2_20261101_204422/code/hydra/config.yaml
[s-PT-dinov2_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/eval_navtest_drivoR_navtrain_patch_teacher_dinov2_frozen/navtrain_patch_teacher_dinov2_frozen_seed2_20261101_204422/seed_protocol.json
[k-PT-dinov2_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/training_drivoR_navtrain_patch_teacher_dinov2_frozen/navtrain_patch_teacher_dinov2_frozen_seed2_20261101_204422/lightning_logs/version_0/checkpoints/last.ckpt
[r-PT-sam3_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/eval_navtest_drivoR_navtrain_patch_teacher_sam3_frozen/navtrain_patch_teacher_sam3_frozen_seed2_20261101_204422/2026.11.03.05.59.49.csv
[c-PT-sam3_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/training_drivoR_navtrain_patch_teacher_sam3_frozen/navtrain_patch_teacher_sam3_frozen_seed2_20261101_204422/code/hydra/config.yaml
[s-PT-sam3_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/eval_navtest_drivoR_navtrain_patch_teacher_sam3_frozen/navtrain_patch_teacher_sam3_frozen_seed2_20261101_204422/seed_protocol.json
[k-PT-sam3_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/training_drivoR_navtrain_patch_teacher_sam3_frozen/navtrain_patch_teacher_sam3_frozen_seed2_20261101_204422/lightning_logs/version_0/checkpoints/last.ckpt
[r-PT-sam1_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/eval_navtest_drivoR_navtrain_patch_teacher_sam1_frozen/navtrain_patch_teacher_sam1_frozen_seed2_20261101_204422/2026.11.02.21.32.35.csv
[c-PT-sam1_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/training_drivoR_navtrain_patch_teacher_sam1_frozen/navtrain_patch_teacher_sam1_frozen_seed2_20261101_204422/code/hydra/config.yaml
[s-PT-sam1_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/eval_navtest_drivoR_navtrain_patch_teacher_sam1_frozen/navtrain_patch_teacher_sam1_frozen_seed2_20261101_204422/seed_protocol.json
[k-PT-sam1_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/training_drivoR_navtrain_patch_teacher_sam1_frozen/navtrain_patch_teacher_sam1_frozen_seed2_20261101_204422/lightning_logs/version_0/checkpoints/last.ckpt
[r-PT-vjepa2_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/eval_navtest_drivoR_navtrain_patch_teacher_vjepa2_frozen/navtrain_patch_teacher_vjepa2_frozen_seed2_20261101_204422/2026.11.02.20.28.08.csv
[c-PT-vjepa2_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/training_drivoR_navtrain_patch_teacher_vjepa2_frozen/navtrain_patch_teacher_vjepa2_frozen_seed2_20261101_204422/code/hydra/config.yaml
[s-PT-vjepa2_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/eval_navtest_drivoR_navtrain_patch_teacher_vjepa2_frozen/navtrain_patch_teacher_vjepa2_frozen_seed2_20261101_204422/seed_protocol.json
[k-PT-vjepa2_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/training_drivoR_navtrain_patch_teacher_vjepa2_frozen/navtrain_patch_teacher_vjepa2_frozen_seed2_20261101_204422/lightning_logs/version_0/checkpoints/last.ckpt
[r-PT-vjepa21_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/eval_navtest_drivoR_navtrain_patch_teacher_vjepa21_frozen/navtrain_patch_teacher_vjepa21_frozen_seed2_20261101_204422/2026.11.02.20.43.46.csv
[c-PT-vjepa21_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/training_drivoR_navtrain_patch_teacher_vjepa21_frozen/navtrain_patch_teacher_vjepa21_frozen_seed2_20261101_204422/code/hydra/config.yaml
[s-PT-vjepa21_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/eval_navtest_drivoR_navtrain_patch_teacher_vjepa21_frozen/navtrain_patch_teacher_vjepa21_frozen_seed2_20261101_204422/seed_protocol.json
[k-PT-vjepa21_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/training_drivoR_navtrain_patch_teacher_vjepa21_frozen/navtrain_patch_teacher_vjepa21_frozen_seed2_20261101_204422/lightning_logs/version_0/checkpoints/last.ckpt
[r-PT-dinov3_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/eval_navtest_drivoR_navtrain_patch_teacher_dinov3_frozen/navtrain_patch_teacher_dinov3_frozen_seed2_20261101_204422/2026.11.02.20.14.56.csv
[c-PT-dinov3_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/training_drivoR_navtrain_patch_teacher_dinov3_frozen/navtrain_patch_teacher_dinov3_frozen_seed2_20261101_204422/code/hydra/config.yaml
[s-PT-dinov3_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/eval_navtest_drivoR_navtrain_patch_teacher_dinov3_frozen/navtrain_patch_teacher_dinov3_frozen_seed2_20261101_204422/seed_protocol.json
[k-PT-dinov3_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/ke/training_drivoR_navtrain_patch_teacher_dinov3_frozen/navtrain_patch_teacher_dinov3_frozen_seed2_20261101_204422/lightning_logs/version_0/checkpoints/last.ckpt

[r-old-A23]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/eval_navtest_action_dit_dinov3_vitl_human_xl1_diverse8_l1/action_dit_dinov3_vitl_human_xl1_diverse8_l1_seed2_dlc112peyzbocg66_20261021_run1/seed2_20261031_121442/2026.10.31.16.09.28.csv
[s-old-A23]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/eval_navtest_action_dit_dinov3_vitl_human_xl1_diverse8_l1/action_dit_dinov3_vitl_human_xl1_diverse8_l1_seed2_dlc112peyzbocg66_20261021_run1/seed2_20261031_121442/seed_protocol.json
[c-old-A23]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/training_drivoR_action_dit_dinov3_vitl_navtrain_human_xl1_diverse8_l1/action_dit_dinov3_vitl_human_xl1_diverse8_l1_seed2_dlc112peyzbocg66_20261021_run1/code/hydra/config.yaml
[k-old-A23]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/training_drivoR_action_dit_dinov3_vitl_navtrain_human_xl1_diverse8_l1/action_dit_dinov3_vitl_human_xl1_diverse8_l1_seed2_dlc112peyzbocg66_20261021_run1/lightning_logs/version_0/checkpoints/last.ckpt
[r-new-A23]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_original_pretrained_a23/gapfill_original_pretrained_a23_seed2_20261104_013857/2026.11.04.18.38.18.csv
[s-new-A23]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_original_pretrained_a23/gapfill_original_pretrained_a23_seed2_20261104_013857/seed_protocol.json
[c-new-A23]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_original_pretrained_a23/gapfill_original_pretrained_a23_seed2_20261104_013857/code/hydra/config.yaml
[k-new-A23]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_original_pretrained_a23/gapfill_original_pretrained_a23_seed2_20261104_013857/lightning_logs/version_0/checkpoints/last.ckpt
[r-old-A27]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/eval_navtest_action_dit_dinov3_vitl_human_xl1_diverse8_l1_register/action_dit_human_xl1_diverse8_l1_register_seed2_dlc16mhamjyg8qtw_20261022_210127/seed2_20261031_121442/2026.10.31.16.44.24.csv
[s-old-A27]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/eval_navtest_action_dit_dinov3_vitl_human_xl1_diverse8_l1_register/action_dit_human_xl1_diverse8_l1_register_seed2_dlc16mhamjyg8qtw_20261022_210127/seed2_20261031_121442/seed_protocol.json
[c-old-A27]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/training_drivoR_action_dit_dinov3_vitl_navtrain_human_xl1_diverse8_l1_register/action_dit_human_xl1_diverse8_l1_register_seed2_dlc16mhamjyg8qtw_20261022_210127/code/hydra/config.yaml
[k-old-A27]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/training_drivoR_action_dit_dinov3_vitl_navtrain_human_xl1_diverse8_l1_register/action_dit_human_xl1_diverse8_l1_register_seed2_dlc16mhamjyg8qtw_20261022_210127/lightning_logs/version_0/checkpoints/last.ckpt
[r-new-A27]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_original_pretrained_a27/gapfill_original_pretrained_a27_seed2_20261104_013857/2026.11.05.01.59.44.csv
[s-new-A27]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_original_pretrained_a27/gapfill_original_pretrained_a27_seed2_20261104_013857/seed_protocol.json
[c-new-A27]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_original_pretrained_a27/gapfill_original_pretrained_a27_seed2_20261104_013857/code/hydra/config.yaml
[k-new-A27]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_original_pretrained_a27/gapfill_original_pretrained_a27_seed2_20261104_013857/lightning_logs/version_0/checkpoints/last.ckpt
[r-old-A28]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/eval_navtest_action_dit_dinov3_vitl_human_xl1_diverse8_l1_register_scorer/action_dit_human_xl1_diverse8_l1_register_scorer_seed2_20261022_210127/seed2_20261031_121442/2026.10.31.16.48.17.csv
[s-old-A28]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/eval_navtest_action_dit_dinov3_vitl_human_xl1_diverse8_l1_register_scorer/action_dit_human_xl1_diverse8_l1_register_scorer_seed2_20261022_210127/seed2_20261031_121442/seed_protocol.json
[c-old-A28]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/training_drivoR_action_dit_dinov3_vitl_navtrain_human_xl1_diverse8_l1_register_scorer/action_dit_human_xl1_diverse8_l1_register_scorer_seed2_20261022_210127/code/hydra/config.yaml
[k-old-A28]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/training_drivoR_action_dit_dinov3_vitl_navtrain_human_xl1_diverse8_l1_register_scorer/action_dit_human_xl1_diverse8_l1_register_scorer_seed2_20261022_210127/lightning_logs/version_0/checkpoints/last.ckpt
[r-new-A28]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_original_pretrained_rope/gapfill_original_pretrained_rope_seed2_20261102_214942/2026.11.03.22.10.11.csv
[s-new-A28]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_original_pretrained_rope/gapfill_original_pretrained_rope_seed2_20261102_214942/seed_protocol.json
[c-new-A28]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_original_pretrained_rope/gapfill_original_pretrained_rope_seed2_20261102_214942/code/hydra/config.yaml
[k-new-A28]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_original_pretrained_rope/gapfill_original_pretrained_rope_seed2_20261102_214942/lightning_logs/version_0/checkpoints/last.ckpt
[r-old-A29]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/eval_navtest_action_dit_dinov3_vitl_human_xl1_diverse8_l1_register_human_only/a27_register_human_only_seed2_20261024_135904/seed2_20261031_121442/2026.10.31.15.21.51.csv
[s-old-A29]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/eval_navtest_action_dit_dinov3_vitl_human_xl1_diverse8_l1_register_human_only/a27_register_human_only_seed2_20261024_135904/seed2_20261031_121442/seed_protocol.json
[c-old-A29]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/training_drivoR_action_dit_dinov3_vitl_navtrain_human_xl1_diverse8_l1_register_human_only/a27_register_human_only_seed2_20261024_135904/code/hydra/config.yaml
[k-old-A29]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/training_drivoR_action_dit_dinov3_vitl_navtrain_human_xl1_diverse8_l1_register_human_only/a27_register_human_only_seed2_20261024_135904/lightning_logs/version_0/checkpoints/last.ckpt
[r-new-A29]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_original_pretrained_a29/gapfill_original_pretrained_a29_seed2_20261104_013857/2026.11.04.23.42.06.csv
[s-new-A29]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_original_pretrained_a29/gapfill_original_pretrained_a29_seed2_20261104_013857/seed_protocol.json
[c-new-A29]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_original_pretrained_a29/gapfill_original_pretrained_a29_seed2_20261104_013857/code/hydra/config.yaml
[k-new-A29]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_original_pretrained_a29/gapfill_original_pretrained_a29_seed2_20261104_013857/lightning_logs/version_0/checkpoints/last.ckpt
[r-old-A30]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/eval_navtest_action_dit_dinov3_vitl_human_xl1_diverse8_l1_register_scorer_human_only/a28_register_human_only_seed2_20261024_135904/seed2_20261031_121442/2026.10.31.15.21.57.csv
[s-old-A30]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/eval_navtest_action_dit_dinov3_vitl_human_xl1_diverse8_l1_register_scorer_human_only/a28_register_human_only_seed2_20261024_135904/seed2_20261031_121442/seed_protocol.json
[c-old-A30]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/training_drivoR_action_dit_dinov3_vitl_navtrain_human_xl1_diverse8_l1_register_scorer_human_only/a28_register_human_only_seed2_20261024_135904/code/hydra/config.yaml
[k-old-A30]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/training_drivoR_action_dit_dinov3_vitl_navtrain_human_xl1_diverse8_l1_register_scorer_human_only/a28_register_human_only_seed2_20261024_135904/lightning_logs/version_0/checkpoints/last.ckpt
[r-new-A30]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_original_pretrained_a30/gapfill_original_pretrained_a30_seed2_20261104_013857/2026.11.04.23.35.30.csv
[s-new-A30]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_original_pretrained_a30/gapfill_original_pretrained_a30_seed2_20261104_013857/seed_protocol.json
[c-new-A30]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_original_pretrained_a30/gapfill_original_pretrained_a30_seed2_20261104_013857/code/hydra/config.yaml
[k-new-A30]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_original_pretrained_a30/gapfill_original_pretrained_a30_seed2_20261104_013857/lightning_logs/version_0/checkpoints/last.ckpt
[r-A31]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_register/navtrain_random_pe_register_seed2_20261101_014110/2026.11.02.01.20.24.csv
[s-A31]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/eval_navtest_drivoR_navtrain_random_pe_register/navtrain_random_pe_register_seed2_20261101_014110/seed_protocol.json
[c-A31]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/training_drivoR_navtrain_random_pe_register/navtrain_random_pe_register_seed2_20261101_014110/code/hydra/config.yaml
[k-A31]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_random_pe/ke/training_drivoR_navtrain_random_pe_register/navtrain_random_pe_register_seed2_20261101_014110/lightning_logs/version_0/checkpoints/last.ckpt
[r-A28-pretrained_no_rope]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_a28_position/ke/eval_navtest_drivoR_navtrain_a28_learned_pe_no_rope/navtrain_a28_learned_pe_no_rope_seed2_20261102_151716/2026.11.03.19.52.45.csv
[s-A28-pretrained_no_rope]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_a28_position/ke/eval_navtest_drivoR_navtrain_a28_learned_pe_no_rope/navtrain_a28_learned_pe_no_rope_seed2_20261102_151716/seed_protocol.json
[c-A28-pretrained_no_rope]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_a28_position/ke/training_drivoR_navtrain_a28_learned_pe_no_rope/navtrain_a28_learned_pe_no_rope_seed2_20261102_151716/code/hydra/config.yaml
[k-A28-pretrained_no_rope]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_a28_position/ke/training_drivoR_navtrain_a28_learned_pe_no_rope/navtrain_a28_learned_pe_no_rope_seed2_20261102_151716/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-original_random_rope]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_original_random_rope/gapfill_original_random_rope_seed2_20261102_214942/2026.11.03.22.07.28.csv
[s-GF-original_random_rope]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_original_random_rope/gapfill_original_random_rope_seed2_20261102_214942/seed_protocol.json
[c-GF-original_random_rope]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_original_random_rope/gapfill_original_random_rope_seed2_20261102_214942/code/hydra/config.yaml
[k-GF-original_random_rope]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_original_random_rope/gapfill_original_random_rope_seed2_20261102_214942/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-original_random_no_register]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_original_random_no_register/gapfill_original_random_no_register_seed2_20261104_013857/2026.11.04.18.34.04.csv
[s-GF-original_random_no_register]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_original_random_no_register/gapfill_original_random_no_register_seed2_20261104_013857/seed_protocol.json
[c-GF-original_random_no_register]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_original_random_no_register/gapfill_original_random_no_register_seed2_20261104_013857/code/hydra/config.yaml
[k-GF-original_random_no_register]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_original_random_no_register/gapfill_original_random_no_register_seed2_20261104_013857/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-original_random_register_aux]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_original_random_register_aux/gapfill_original_random_register_aux_seed2_20261104_013857/2026.11.05.01.57.56.csv
[s-GF-original_random_register_aux]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_original_random_register_aux/gapfill_original_random_register_aux_seed2_20261104_013857/seed_protocol.json
[c-GF-original_random_register_aux]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_original_random_register_aux/gapfill_original_random_register_aux_seed2_20261104_013857/code/hydra/config.yaml
[k-GF-original_random_register_aux]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_original_random_register_aux/gapfill_original_random_register_aux_seed2_20261104_013857/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_frozen_future]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_frozen_future/gapfill_a28_frozen_future_seed2_20261105_083126/2026.11.06.08.55.37.csv
[s-GF-a28_frozen_future]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_frozen_future/gapfill_a28_frozen_future_seed2_20261105_083126/seed_protocol.json
[c-GF-a28_frozen_future]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_frozen_future/gapfill_a28_frozen_future_seed2_20261105_083126/code/hydra/config.yaml
[k-GF-a28_frozen_future]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_frozen_future/gapfill_a28_frozen_future_seed2_20261105_083126/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_frozen_both]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_frozen_both/gapfill_a28_frozen_both_seed2_20261105_083126/2026.11.06.03.19.48.csv
[s-GF-a28_frozen_both]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_frozen_both/gapfill_a28_frozen_both_seed2_20261105_083126/seed_protocol.json
[c-GF-a28_frozen_both]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_frozen_both/gapfill_a28_frozen_both_seed2_20261105_083126/code/hydra/config.yaml
[k-GF-a28_frozen_both]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_frozen_both/gapfill_a28_frozen_both_seed2_20261105_083126/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_dino_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dino_patch4/gapfill_a28_dino_patch4_seed2_20261105_083126/2026.11.06.09.04.01.csv
[s-GF-a28_dino_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dino_patch4/gapfill_a28_dino_patch4_seed2_20261105_083126/seed_protocol.json
[c-GF-a28_dino_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dino_patch4/gapfill_a28_dino_patch4_seed2_20261105_083126/code/hydra/config.yaml
[k-GF-a28_dino_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dino_patch4/gapfill_a28_dino_patch4_seed2_20261105_083126/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_vae_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vae_patch4/gapfill_a28_vae_patch4_seed2_20261105_083126/2026.11.06.10.36.32.csv
[s-GF-a28_vae_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vae_patch4/gapfill_a28_vae_patch4_seed2_20261105_083126/seed_protocol.json
[c-GF-a28_vae_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vae_patch4/gapfill_a28_vae_patch4_seed2_20261105_083126/code/hydra/config.yaml
[k-GF-a28_vae_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vae_patch4/gapfill_a28_vae_patch4_seed2_20261105_083126/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_dinov2_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov2_ema/gapfill_a28_dinov2_ema_seed2_20261105_083126/2026.11.06.09.51.13.csv
[s-GF-a28_dinov2_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov2_ema/gapfill_a28_dinov2_ema_seed2_20261105_083126/seed_protocol.json
[c-GF-a28_dinov2_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov2_ema/gapfill_a28_dinov2_ema_seed2_20261105_083126/code/hydra/config.yaml
[k-GF-a28_dinov2_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov2_ema/gapfill_a28_dinov2_ema_seed2_20261105_083126/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_dinov2_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov2_frozen/gapfill_a28_dinov2_frozen_seed2_20261105_083126/2026.11.06.08.29.12.csv
[s-GF-a28_dinov2_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov2_frozen/gapfill_a28_dinov2_frozen_seed2_20261105_083126/seed_protocol.json
[c-GF-a28_dinov2_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov2_frozen/gapfill_a28_dinov2_frozen_seed2_20261105_083126/code/hydra/config.yaml
[k-GF-a28_dinov2_frozen]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov2_frozen/gapfill_a28_dinov2_frozen_seed2_20261105_083126/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-wan21_1p3b]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_wan21_1p3b/gapfill_wan21_1p3b_seed2_20261104_013857/2026.11.05.10.28.29.csv
[s-GF-wan21_1p3b]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_wan21_1p3b/gapfill_wan21_1p3b_seed2_20261104_013857/seed_protocol.json
[c-GF-wan21_1p3b]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_wan21_1p3b/gapfill_wan21_1p3b_seed2_20261104_013857/code/hydra/config.yaml
[k-GF-wan21_1p3b]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_wan21_1p3b/gapfill_wan21_1p3b_seed2_20261104_013857/lightning_logs/version_0/checkpoints/last.fp32.ckpt
[r-H-a23]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a23/half_a23_seed2_after_dlc16mhamjyg8qtw_20261024_231341/seed2_20261031_121442/2026.10.31.16.39.45.csv
[s-H-a23]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a23/half_a23_seed2_after_dlc16mhamjyg8qtw_20261024_231341/seed2_20261031_121442/seed_protocol.json
[c-H-a23]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a23/half_a23_seed2_after_dlc16mhamjyg8qtw_20261024_231341/code/hydra/config.yaml
[k-H-a23]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a23/half_a23_seed2_after_dlc16mhamjyg8qtw_20261024_231341/lightning_logs/version_0/checkpoints/last.ckpt
[r-H-a27]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a27/half_a27_seed2_after_dlc1aatxjf950vw7_20261024_231341/seed2_20261031_121442/2026.10.31.16.43.48.csv
[s-H-a27]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a27/half_a27_seed2_after_dlc1aatxjf950vw7_20261024_231341/seed2_20261031_121442/seed_protocol.json
[c-H-a27]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a27/half_a27_seed2_after_dlc1aatxjf950vw7_20261024_231341/code/hydra/config.yaml
[k-H-a27]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a27/half_a27_seed2_after_dlc1aatxjf950vw7_20261024_231341/lightning_logs/version_0/checkpoints/last.ckpt
[r-H-a28]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28/half_a28_seed2_after_dlcatlogbw4zbpn3_20261024_231341/seed2_20261031_121442/2026.10.31.20.38.39.csv
[s-H-a28]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28/half_a28_seed2_after_dlcatlogbw4zbpn3_20261024_231341/seed2_20261031_121442/seed_protocol.json
[c-H-a28]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a28/half_a28_seed2_after_dlcatlogbw4zbpn3_20261024_231341/code/hydra/config.yaml
[k-H-a28]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a28/half_a28_seed2_after_dlcatlogbw4zbpn3_20261024_231341/lightning_logs/version_0/checkpoints/last.ckpt
[r-H-a28_random_dit]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28_random_dit/half_a28_random_dit_seed2_after_dlc1aktix72nfi39_20261024_231341/seed2_20261031_121442/2026.10.31.15.27.17.csv
[s-H-a28_random_dit]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28_random_dit/half_a28_random_dit_seed2_after_dlc1aktix72nfi39_20261024_231341/seed2_20261031_121442/seed_protocol.json
[c-H-a28_random_dit]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a28_random_dit/half_a28_random_dit_seed2_after_dlc1aktix72nfi39_20261024_231341/code/hydra/config.yaml
[k-H-a28_random_dit]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a28_random_dit/half_a28_random_dit_seed2_after_dlc1aktix72nfi39_20261024_231341/lightning_logs/version_0/checkpoints/last.ckpt
[r-H-a28_shared_vit]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28_shared_vit/half_a28_shared_vit_seed2_after_dlc1aatxjf950vw7_20261025_204419/seed2_20261031_121442/2026.10.31.18.53.19.csv
[s-H-a28_shared_vit]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28_shared_vit/half_a28_shared_vit_seed2_after_dlc1aatxjf950vw7_20261025_204419/seed2_20261031_121442/seed_protocol.json
[c-H-a28_shared_vit]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a28_shared_vit/half_a28_shared_vit_seed2_after_dlc1aatxjf950vw7_20261025_204419/code/hydra/config.yaml
[k-H-a28_shared_vit]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a28_shared_vit/half_a28_shared_vit_seed2_after_dlc1aatxjf950vw7_20261025_204419/lightning_logs/version_0/checkpoints/last.ckpt
[r-H-a28_frozen_vit]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28_frozen_vit/half_a28_frozen_vit_seed2_20261024_231341/seed2_20261031_121442/2026.10.31.16.20.35.csv
[s-H-a28_frozen_vit]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28_frozen_vit/half_a28_frozen_vit_seed2_20261024_231341/seed2_20261031_121442/seed_protocol.json
[c-H-a28_frozen_vit]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a28_frozen_vit/half_a28_frozen_vit_seed2_20261024_231341/code/hydra/config.yaml
[k-H-a28_frozen_vit]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a28_frozen_vit/half_a28_frozen_vit_seed2_20261024_231341/lightning_logs/version_0/checkpoints/last.ckpt
[r-H-a28_frozen_vit_no_lora]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28_frozen_vit_no_lora/half_a28_frozen_vit_no_lora_seed2_after_dlc1gh1ibvu2j54q_20261026_111432/seed2_20261031_121442/2026.10.31.15.27.17.csv
[s-H-a28_frozen_vit_no_lora]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28_frozen_vit_no_lora/half_a28_frozen_vit_no_lora_seed2_after_dlc1gh1ibvu2j54q_20261026_111432/seed2_20261031_121442/seed_protocol.json
[c-H-a28_frozen_vit_no_lora]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a28_frozen_vit_no_lora/half_a28_frozen_vit_no_lora_seed2_after_dlc1gh1ibvu2j54q_20261026_111432/code/hydra/config.yaml
[k-H-a28_frozen_vit_no_lora]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a28_frozen_vit_no_lora/half_a28_frozen_vit_no_lora_seed2_after_dlc1gh1ibvu2j54q_20261026_111432/lightning_logs/version_0/checkpoints/last.ckpt
[r-H-a28_patch16]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28_patch16/half_a28_patch16_seed2_after_dlc1aut4azaufm8s_20261024_231341/seed2_20261031_121442/2026.10.31.17.25.55.csv
[s-H-a28_patch16]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28_patch16/half_a28_patch16_seed2_after_dlc1aut4azaufm8s_20261024_231341/seed2_20261031_121442/seed_protocol.json
[c-H-a28_patch16]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a28_patch16/half_a28_patch16_seed2_after_dlc1aut4azaufm8s_20261024_231341/code/hydra/config.yaml
[k-H-a28_patch16]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a28_patch16/half_a28_patch16_seed2_after_dlc1aut4azaufm8s_20261024_231341/lightning_logs/version_0/checkpoints/last.ckpt
[r-H-a28_vae16]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28_vae16/half_a28_vae16_seed2_20261024_231341/seed2_20261031_121442/2026.10.31.20.52.22.csv
[s-H-a28_vae16]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28_vae16/half_a28_vae16_seed2_20261024_231341/seed2_20261031_121442/seed_protocol.json
[c-H-a28_vae16]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a28_vae16/half_a28_vae16_seed2_20261024_231341/code/hydra/config.yaml
[k-H-a28_vae16]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a28_vae16/half_a28_vae16_seed2_20261024_231341/lightning_logs/version_0/checkpoints/last.ckpt
[r-H-a28_learned_pe_no_rope]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28_learned_pe_no_rope/half_a28_learned_pe_no_rope_seed2_after_dlc1aktix72nfi39_20261027_203336/seed2_20261031_121442/2026.10.31.15.23.38.csv
[s-H-a28_learned_pe_no_rope]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28_learned_pe_no_rope/half_a28_learned_pe_no_rope_seed2_after_dlc1aktix72nfi39_20261027_203336/seed2_20261031_121442/seed_protocol.json
[c-H-a28_learned_pe_no_rope]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a28_learned_pe_no_rope/half_a28_learned_pe_no_rope_seed2_after_dlc1aktix72nfi39_20261027_203336/code/hydra/config.yaml
[k-H-a28_learned_pe_no_rope]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a28_learned_pe_no_rope/half_a28_learned_pe_no_rope_seed2_after_dlc1aktix72nfi39_20261027_203336/lightning_logs/version_0/checkpoints/last.ckpt
[r-H-a28_register_first]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28_register_first/half_a28_register_first_seed2_after_dlc1gr13pnwwbug8_20261024_231341/seed2_20261031_121442/2026.10.31.16.04.24.csv
[s-H-a28_register_first]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28_register_first/half_a28_register_first_seed2_after_dlc1gr13pnwwbug8_20261024_231341/seed2_20261031_121442/seed_protocol.json
[c-H-a28_register_first]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a28_register_first/half_a28_register_first_seed2_after_dlc1gr13pnwwbug8_20261024_231341/code/hydra/config.yaml
[k-H-a28_register_first]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a28_register_first/half_a28_register_first_seed2_after_dlc1gr13pnwwbug8_20261024_231341/lightning_logs/version_0/checkpoints/last.ckpt
[r-H-a28_bidirectional]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28_bidirectional/half_a28_bidirectional_seed2_reuse_dlc16m_20261025_173400/seed2_20261031_121442/2026.10.31.20.05.08.csv
[s-H-a28_bidirectional]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28_bidirectional/half_a28_bidirectional_seed2_reuse_dlc16m_20261025_173400/seed2_20261031_121442/seed_protocol.json
[c-H-a28_bidirectional]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a28_bidirectional/half_a28_bidirectional_seed2_reuse_dlc16m_20261025_173400/code/hydra/config.yaml
[k-H-a28_bidirectional]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a28_bidirectional/half_a28_bidirectional_seed2_reuse_dlc16m_20261025_173400/lightning_logs/version_0/checkpoints/last.ckpt
[r-H-a28_wan21_1p3b]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28_wan21_1p3b/half_a28_wan21_1p3b_seed2_after_dlcrd7vgrx8497pl_20261026_003951/seed2_20261031_121442/2026.10.31.15.45.15.csv
[s-H-a28_wan21_1p3b]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28_wan21_1p3b/half_a28_wan21_1p3b_seed2_after_dlcrd7vgrx8497pl_20261026_003951/seed2_20261031_121442/seed_protocol.json
[c-H-a28_wan21_1p3b]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a28_wan21_1p3b/half_a28_wan21_1p3b_seed2_after_dlcrd7vgrx8497pl_20261026_003951/code/hydra/config.yaml
[k-H-a28_wan21_1p3b]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a28_wan21_1p3b/half_a28_wan21_1p3b_seed2_after_dlcrd7vgrx8497pl_20261026_003951/lightning_logs/version_1/checkpoints/last.fp32.ckpt
[r-H-a28_wan5b]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28_wan5b/half_a28_wan5b_seed2_after_dlcqj93bfsea2kzc_20261025_204419/seed2_20261031_121442/2026.10.31.19.39.45.csv
[s-H-a28_wan5b]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_a28_wan5b/half_a28_wan5b_seed2_after_dlcqj93bfsea2kzc_20261025_204419/seed2_20261031_121442/seed_protocol.json
[c-H-a28_wan5b]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a28_wan5b/half_a28_wan5b_seed2_after_dlcqj93bfsea2kzc_20261025_204419/code/hydra/config.yaml
[k-H-a28_wan5b]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a28_wan5b/half_a28_wan5b_seed2_after_dlcqj93bfsea2kzc_20261025_204419/lightning_logs/version_1/checkpoints/last.fp32.ckpt
[r-H-a28-reproduction]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_half_a28/gapfill_half_a28_seed2_20261102_214942/2026.11.03.15.41.13.csv
[s-H-a28-reproduction]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_half_a28/gapfill_half_a28_seed2_20261102_214942/seed_protocol.json
[c-H-a28-reproduction]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_half_a28/gapfill_half_a28_seed2_20261102_214942/code/hydra/config.yaml
[k-H-a28-reproduction]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_half_a28/gapfill_half_a28_seed2_20261102_214942/lightning_logs/version_0/checkpoints/last.ckpt
[r-F-A23]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/eval_navtest_action_dit_dinov3_vitl_human_xl1_diverse8_l1_trainval_full/a23_trainval_full_seed2_after_dlc1aktix72nfi39_20261024_012508/seed2_20261031_121442/2026.10.31.14.50.54.csv
[s-F-A23]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/eval_navtest_action_dit_dinov3_vitl_human_xl1_diverse8_l1_trainval_full/a23_trainval_full_seed2_after_dlc1aktix72nfi39_20261024_012508/seed2_20261031_121442/seed_protocol.json
[c-F-A23]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/training_drivoR_action_dit_dinov3_vitl_human_xl1_diverse8_l1_trainval_full/a23_trainval_full_seed2_after_dlc1aktix72nfi39_20261024_012508/code/hydra/config.yaml
[k-F-A23]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/training_drivoR_action_dit_dinov3_vitl_human_xl1_diverse8_l1_trainval_full/a23_trainval_full_seed2_after_dlc1aktix72nfi39_20261024_012508/lightning_logs/version_0/checkpoints/last.ckpt
[r-F-A27]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/eval_navtest_action_dit_dinov3_vitl_human_xl1_diverse8_l1_register_trainval_full/a27_trainval_full_seed2_after_dlc1aktix72nfi39_20261026_003951/seed2_20261031_121442/2026.10.31.15.27.51.csv
[s-F-A27]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/eval_navtest_action_dit_dinov3_vitl_human_xl1_diverse8_l1_register_trainval_full/a27_trainval_full_seed2_after_dlc1aktix72nfi39_20261026_003951/seed2_20261031_121442/seed_protocol.json
[c-F-A27]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/training_drivoR_action_dit_dinov3_vitl_human_xl1_diverse8_l1_register_trainval_full/a27_trainval_full_seed2_after_dlc1aktix72nfi39_20261026_003951/code/hydra/config.yaml
[k-F-A27]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/training_drivoR_action_dit_dinov3_vitl_human_xl1_diverse8_l1_register_trainval_full/a27_trainval_full_seed2_after_dlc1aktix72nfi39_20261026_003951/lightning_logs/version_0/checkpoints/last.ckpt
[r-F-A28]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/eval_navtest_action_dit_dinov3_vitl_human_xl1_diverse8_l1_register_scorer_trainval_full/a28_trainval_full_seed2_after_dlc16mhamjyg8qtw_20261026_003951/seed2_20261031_121442/2026.10.31.15.27.49.csv
[s-F-A28]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/eval_navtest_action_dit_dinov3_vitl_human_xl1_diverse8_l1_register_scorer_trainval_full/a28_trainval_full_seed2_after_dlc16mhamjyg8qtw_20261026_003951/seed2_20261031_121442/seed_protocol.json
[c-F-A28]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/training_drivoR_action_dit_dinov3_vitl_human_xl1_diverse8_l1_register_scorer_trainval_full/a28_trainval_full_seed2_after_dlc16mhamjyg8qtw_20261026_003951/code/hydra/config.yaml
[k-F-A28]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/training_drivoR_action_dit_dinov3_vitl_human_xl1_diverse8_l1_register_scorer_trainval_full/a28_trainval_full_seed2_after_dlc16mhamjyg8qtw_20261026_003951/lightning_logs/version_0/checkpoints/last.ckpt
[legacy-A23]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/eval_navtest_action_dit_dinov3_vitl_human_xl1_diverse8_l1/action_dit_dinov3_vitl_human_xl1_diverse8_l1_seed2_dlc112peyzbocg66_20261021_run1/2026.10.22.20.39.43.csv
[legacy-A27]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/eval_navtest_action_dit_dinov3_vitl_human_xl1_diverse8_l1_register/action_dit_human_xl1_diverse8_l1_register_seed2_dlc16mhamjyg8qtw_20261022_210127/2026.10.24.09.55.15.csv
[legacy-A28]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/eval_navtest_action_dit_dinov3_vitl_human_xl1_diverse8_l1_register_scorer/action_dit_human_xl1_diverse8_l1_register_scorer_seed2_20261022_210127/2026.10.24.10.23.56.csv
[legacy-A29]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/eval_navtest_action_dit_dinov3_vitl_human_xl1_diverse8_l1_register_human_only/a27_register_human_only_seed2_20261024_135904/2026.10.26.16.25.59.csv
[legacy-A30]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/ke/eval_navtest_action_dit_dinov3_vitl_human_xl1_diverse8_l1_register_scorer_human_only/a28_register_human_only_seed2_20261024_135904/2026.10.26.00.45.03.csv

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

[r-GF-a28_vjepa21_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa21_patch4/gapfill_a28_vjepa21_patch4_seed2_20261106_123415/2026.11.08.15.31.55.csv
[c-GF-a28_vjepa21_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vjepa21_patch4/gapfill_a28_vjepa21_patch4_seed2_20261106_123415/code/hydra/config.yaml
[s-GF-a28_vjepa21_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa21_patch4/gapfill_a28_vjepa21_patch4_seed2_20261106_123415/seed_protocol.json
[k-GF-a28_vjepa21_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vjepa21_patch4/gapfill_a28_vjepa21_patch4_seed2_20261106_123415/lightning_logs/version_0/checkpoints/last.ckpt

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

[r-GF-a28_sam1_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_sam1_both_ema_patch4/gapfill_a28_sam1_both_ema_patch4_seed2_20261107_203537/2026.11.09.09.16.19.csv
[c-GF-a28_sam1_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_sam1_both_ema_patch4/gapfill_a28_sam1_both_ema_patch4_seed2_20261107_203537/code/hydra/config.yaml
[s-GF-a28_sam1_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_sam1_both_ema_patch4/gapfill_a28_sam1_both_ema_patch4_seed2_20261107_203537/seed_protocol.json
[k-GF-a28_sam1_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_sam1_both_ema_patch4/gapfill_a28_sam1_both_ema_patch4_seed2_20261107_203537/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_vjepa21_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa21_both_ema_patch4/gapfill_a28_vjepa21_both_ema_patch4_seed2_20261107_222940/2026.11.09.03.37.00.csv
[c-GF-a28_vjepa21_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vjepa21_both_ema_patch4/gapfill_a28_vjepa21_both_ema_patch4_seed2_20261107_222940/code/hydra/config.yaml
[s-GF-a28_vjepa21_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa21_both_ema_patch4/gapfill_a28_vjepa21_both_ema_patch4_seed2_20261107_222940/seed_protocol.json
[k-GF-a28_vjepa21_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vjepa21_both_ema_patch4/gapfill_a28_vjepa21_both_ema_patch4_seed2_20261107_222940/lightning_logs/version_0/checkpoints/last.ckpt

GF-a28_human_only_no_future证据：[CSV][r-GF-a28_human_only_no_future] · [实际训练配置][c-GF-a28_human_only_no_future] · [种子协议][s-GF-a28_human_only_no_future] · [最终权重][k-GF-a28_human_only_no_future]。

GF-a28_vjepa2_both_ema_patch4证据：[CSV][r-GF-a28_vjepa2_both_ema_patch4] · [实际训练配置][c-GF-a28_vjepa2_both_ema_patch4] · [种子协议][s-GF-a28_vjepa2_both_ema_patch4] · [最终权重][k-GF-a28_vjepa2_both_ema_patch4]。

[r-GF-original_pretrained_a23]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_original_pretrained_a23/gapfill_original_pretrained_a23_seed2_20261104_013857/2026.11.04.18.38.18.csv
[r-GF-a28_human_only_no_future]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_human_only_no_future/gapfill_a28_human_only_no_future_seed2_20261108_205240/2026.11.09.13.29.07.csv
[c-GF-a28_human_only_no_future]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_human_only_no_future/gapfill_a28_human_only_no_future_seed2_20261108_205240/code/hydra/config.yaml
[s-GF-a28_human_only_no_future]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_human_only_no_future/gapfill_a28_human_only_no_future_seed2_20261108_205240/seed_protocol.json
[k-GF-a28_human_only_no_future]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_human_only_no_future/gapfill_a28_human_only_no_future_seed2_20261108_205240/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_vjepa2_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa2_both_ema_patch4/gapfill_a28_vjepa2_both_ema_patch4_seed2_20261107_203537/2026.11.09.14.58.55.csv
[c-GF-a28_vjepa2_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vjepa2_both_ema_patch4/gapfill_a28_vjepa2_both_ema_patch4_seed2_20261107_203537/code/hydra/config.yaml
[s-GF-a28_vjepa2_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_vjepa2_both_ema_patch4/gapfill_a28_vjepa2_both_ema_patch4_seed2_20261107_203537/seed_protocol.json
[k-GF-a28_vjepa2_both_ema_patch4]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_vjepa2_both_ema_patch4/gapfill_a28_vjepa2_both_ema_patch4_seed2_20261107_203537/lightning_logs/version_0/checkpoints/last.ckpt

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

GF-a28_diverse2证据：[CSV][r-GF-a28_diverse2] · [实际训练配置][c-GF-a28_diverse2] · [种子协议][s-GF-a28_diverse2] · [最终权重][k-GF-a28_diverse2]。

[r-GF-a28_diverse2]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_diverse2/gapfill_a28_diverse2_seed2_20261109_011831/2026.11.11.15.51.44.csv
[c-GF-a28_diverse2]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_diverse2/gapfill_a28_diverse2_seed2_20261109_011831/code/hydra/config.yaml
[s-GF-a28_diverse2]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_diverse2/gapfill_a28_diverse2_seed2_20261109_011831/seed_protocol.json
[k-GF-a28_diverse2]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_diverse2/gapfill_a28_diverse2_seed2_20261109_011831/lightning_logs/version_0/checkpoints/last.ckpt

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

新独立DLC启动核验：截至2026-11-12T16:09:42.345639+08:00，`dlc4ioah7ot9km2q`和`dlc5cn2mjw2jpj0g`均为Running，16/16节点已运行各自训测入口，torchrun配置均为world_size=64；启动日志未见报错。此状态不代表已经产生正式测试结果。[启动核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_dual_ema_repeat_20261112_160049/startup_verification.json)。

## 当前视觉 patch token 消融（2026-11-12）

最新正式结果：patch1／4／16／64为92.5637／92.8907／93.2535／93.7573，均已纳入前文主表及子表4。下表为已取消的独立任务提交历史，实际执行的是后续1／4／16／64续接队列，现四组正式测试均已完成。

提交核验时间：2026-11-12T20:15:36.669311+08:00。

| 当前 token 数 | 池化网格（高×宽） | DLC ID | 平台状态 |
| ---: | --- | --- | --- |
| 1 | [1, 1] | `dlcoa4xl75dlszrt` | Queuing |
| 2 | [2, 1] | `dlcpe3b4bu5z5hkj` | Queuing |
| 16 | [4, 4] | `dlcq8239n9imfyxf` | Queuing |
| 64 | [8, 8] | `dlcr20vezt0kh7u9` | Queuing |

仅当前帧 normalized native DINOv3 patches 在 neck 前做自适应平均池化；2 token 为上下两块。当前 Q/V LoRA32、未来 EMA 原生4 register/帧×8帧、Proposal64、H+0.5D8、全量 navtrain、25轮、seed2 保持 A28。BF16训练，FP32验证及正式 navtest。每组独立8节点×8GPU、run ID和源码快照，训练及正式测试后退出释放，日志与权重保留在 CPFS。未改动已有 DLC 或续接。

[训练与评测配置检查](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_current_patch_20261112_201134/wrapper_validation.json) · [空间池化与梯度检查](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_current_patch_20261112_201134/pooling_validation.json) · [登记](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_current_patch_20261112_201134/registered_jobs.json)

新正式结果待训练及真实 navtest 完成；配置查询和轻量检查不产生 NAVSIM 指标。

当前视觉 patch1/2/16/64 四组已按用户要求取消，DLC已停止；配置准备保留，后续提交须先征得用户确认。

## 当前视觉patch数量实验改为现有DLC续接

核验时间：2026-11-12T20:41:38.186885+08:00。32/32节点等待前置训测成功；当前训练GPU进程和原保留进程身份未改变。

| DLC ID | 前置实验 | 续接实验 | 池化（高×宽） | 状态 |
| --- | --- | --- | --- | --- |
| `dlc1aktix72nfi39` | `gapfill_a28_register_avg2_seed2_20261111_032356` | `a28_current_patch1` | [1, 1] | 8节点 waiting_predecessor |
| `dlcsbo8i3ld3ajoc` | `gapfill_a28_current_registers_seed2_20261112_153105` | `a28_current_patch2` | [2, 1] | 8节点 waiting_predecessor |
| `dlc18onp57b25zc1` | `gapfill_a28_proposals128_repeat_seed2_20261112_134105` | `a28_current_patch16` | [4, 4] | 8节点 waiting_predecessor |
| `dlc16mhamjyg8qtw` | `gapfill_a28_proposals256_seed2_20261112_134105` | `a28_current_patch64` | [8, 8] | 8节点 waiting_predecessor |

仅当前DINOv3原生patch平均池化；2个为上下两块。未来EMA原生4 register/帧×8帧、当前Q/V LoRA32、Proposal64、H+0.5D8、25轮、全量navtrain和seed2保持A28。前置checkpoint不用于续接，四组从预训练初始化重新训练。BF16训练、FP32验证及正式navtest。

触发条件：前置8节点退出码均为0、完整有效12,146场景navtest CSV、全节点GPU空闲以及准备屏障通过。失败保留供检查，完成后自动navtest；沿用现有容器保留策略。dlc18的旧保留入口额外续期到patch16正式测试结束及其24小时保留期。

此前取消的四个独立DLC保持Stopped，没有创建新DLC。

[32节点核验](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_current_patch_20261112_203549/status.json) · [队列登记](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_current_patch_20261112_203549/registered_continuation.json) · [保留续期](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_current_patch_20261112_203549/retention_extension_status.json)

当前patch数量续接已修正为 **1、4、16、64**：`dlcsbo8i3ld3ajoc`的patch2（上下两块）取消，改为patch4（2×2）。旧等待程序8/8取消、新等待程序8/8排队，另外三组24节点不变。核验：2026-11-12T20:49:38.286390+08:00。[修正记录](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/chain_a28_current_patch4_20261112_204423/README.md)。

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

本组已完成25轮及最终last.ckpt正式测试，PDMS为[**93.9822**][r-GF-a28_vjepa21_both_ema_patch4_repeat2]；首次94.0718、第一次重跑94.0657继续并列，三次完整比较见5.16。

全量navtrain 85,109场景、25轮／33,250次更新、8节点×8GPU；预训练原Action-DiT＋原continuous RoPE、Proposal64、H＋0.5D8、当前V-JEPA2.1 ViT-L Q/V LoRA32、未来同型号EMA（0.999）、未来384×384原生patch空间2×2池化4个/帧，8帧共32个未来token且输入Scorer。未来仍沿用A28联合去噪及vMSE loss；本次未切换为无噪声的直接L1特征预测。

沿用第一次重跑的同一源码快照与模型配置，3,680份文件哈希已核验；独立run ID为`gapfill_a28_vjepa21_both_ema_patch4_repeat2_seed2_20261115_005632`，从预训练初始化训练，不恢复任何前次checkpoint。训练seed2，val及正式navtest为FP32，正式测试按场景固定seed2。训练与完整12,146场景正式测试结束后直接退出释放，保留时间0；CPFS保存日志、权重及测试结果。

[实际沿用配置](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_dual_ema_repeat_20261112_160049/source_snapshot/DrivoR/navsim/planning/script/config/training/gapfill_a28_vjepa21_both_ema_patch4_repeat.yaml) · [实际启动命令](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vjepa21_both_ema_repeat2_20261115_005632/vjepa21/job.command.sh) · [训测配置核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vjepa21_both_ema_repeat2_20261115_005632/wrapper_validation.json) · [源码快照核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vjepa21_both_ema_repeat2_20261115_005632/snapshot_reuse_validation.json) · [任务登记](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vjepa21_both_ema_repeat2_20261115_005632/registered_jobs.json) · [节点进度](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vjepa21_both_ema_repeat2_20261115_005632/vjepa21/node_state)。

## A28生成／Query直接对齐：已提交与续接（2026-11-15 02:31）

| 实验 | 执行位置 | 启动条件／状态 | 实际配置 |
| --- | --- | --- | --- |
| 1：Action生成＋Register query L1对齐 | 新DLC `dlcs5s8p794zl6wr` | 已完成25轮＋最终正式测试，PDMS 93.8044 | [配置](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_generation_alignment_20261115_022607/source_snapshot/DrivoR/navsim/planning/script/config/training/gapfill_a28_register_query_l1.yaml) |
| 2：Action query L1对齐＋Register生成 | `dlc16mhamjyg8qtw` | 已完成25轮＋最终正式测试，PDMS 93.8881 | [配置](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_generation_alignment_20261115_022607/source_snapshot/DrivoR/navsim/planning/script/config/training/gapfill_a28_action_query_l1.yaml) |
| 3：Action／Register均query L1对齐 | `dlcsbo8i3ld3ajoc` | 已完成25轮＋最终正式测试，PDMS 93.8164 | [配置](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_generation_alignment_20261115_022607/source_snapshot/DrivoR/navsim/planning/script/config/training/gapfill_a28_both_query_l1.yaml) |

全量navtrain 85,109场景，25轮／33,250次更新，8节点×8GPU、Proposal64、H＋0.5D8；预训练原Action-DiT、原continuous RoPE、当前DINOv3 ViT-L Q/V LoRA32与未来EMA原生4R×8帧。三组均训练seed2，val和正式navtest为FP32，正式测试逐场景seed2；Scorer继续读取并detach轨迹及预测Register。

对齐分支不接收GT或教师特征作为输入，使用可学习query、固定噪声时间0，训练和测试均不加噪或做Euler更新；未来对齐使用干净特征L1。另一个生成分支沿用A28加噪和10步flow；两端对齐只执行一次DiT前向。初始化为原预训练Action-DiT，从头训练，不恢复已训练A28 checkpoint。

三个实验共享本次独立源码快照，共3,710份文件已核验，冻结版本与此前115项通过测试的实现一致；冻结脚本的6次真实Hydra训测配置查询均通过，恶意覆盖seed、Proposal及分支模式也不会改变锁定配方。续接要求前驱8节点全部成功结束且12,146场景正式CSV完整有效，已有训练和原保留进程不变。新独立任务训测结束直接释放；两个续接容器沿用24小时保留及出错保留以便检查的安排。三组最终正式PDMS依次为93.8044／93.8881／93.8164；相对A28及组间配对区间均跨0，完整比较见5.16。

[新任务登记](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_generation_alignment_20261115_022607/registered_jobs.json) · [续接登记](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_generation_alignment_20261115_022607/registered_continuations.json) · [16节点续接核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_generation_alignment_20261115_022607/queue_verification.json) · [冻结训测配置核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_generation_alignment_20261115_022607/wrapper_validation.json) · [源码快照核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_generation_alignment_20261115_022607/snapshot_validation.json)。

[c-GF-a28_current_patch64]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_current_patch64/gapfill_a28_current_patch64_seed2_20261112_203549/code/hydra/config.yaml
[c-GF-a28_dinov3_vitb_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov3_vitb_ema/gapfill_a28_dinov3_vitb_ema_seed2_20261113_125109/code/hydra/config.yaml
[k-GF-a28_current_patch64]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_current_patch64/gapfill_a28_current_patch64_seed2_20261112_203549/lightning_logs/version_0/checkpoints/last.ckpt
[k-GF-a28_dinov3_vitb_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/training_drivoR_gapfill_a28_dinov3_vitb_ema/gapfill_a28_dinov3_vitb_ema_seed2_20261113_125109/lightning_logs/version_0/checkpoints/last.ckpt
[r-GF-a28_current_patch64]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_current_patch64/gapfill_a28_current_patch64_seed2_20261112_203549/2026.11.15.10.40.35.csv
[r-GF-a28_dinov3_vitb_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov3_vitb_ema/gapfill_a28_dinov3_vitb_ema_seed2_20261113_125109/2026.11.14.21.50.29.csv
[s-GF-a28_current_patch64]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_current_patch64/gapfill_a28_current_patch64_seed2_20261112_203549/seed_protocol.json
[s-GF-a28_dinov3_vitb_ema]: /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/action_dit_method17_gapfill/ke/eval_navtest_drivoR_gapfill_a28_dinov3_vitb_ema/gapfill_a28_dinov3_vitb_ema_seed2_20261113_125109/seed_protocol.json

## 全量A28：当前与未来均永久冻结Wan2.2 VAE（2026-11-15 14:13）


本组已完成25轮及最终正式测试，PDMS为[**81.4411**][r-GF-a28_vae_both_frozen_patch4]；训练末轮独立val为77.9322。与只换未来VAE的对照和分项见5.16。运行ID `gapfill_a28_vae_both_frozen_patch4_seed2_20261115_140743`。


两端均加载与既有未来VAE组一致的官方Wan2.2-TI2V-5B VAE权重，永久冻结，不创建LoRA，也不做EMA。当前帧保持672×1152，取独立单帧的确定性scaled posterior mean，得到42×72网格、3024个48维latent token，经可训练Linear(48,256)送入DiT和Scorer。当前端沿用A28的GridMask；先还原共享特征加载器的ImageNet归一化，再转为Wan的[-1,1]像素。未来端保持384×384，每帧原生latent空间2×2池化得到4个48维token，8帧共32个；加噪输入、预测头、未来loss及Scorer均使用该表示。每帧独立编码，不采样posterior，不压缩时间。


其余沿用当前A28：全量navtrain85,109场景，独立val18,179场景，8节点×8GPU、25轮／33,250次更新，Proposal64，4秒2Hz共8pose，H＋0.5D8轨迹L1及H＋D8配对未来监督；原Action-DiT预训练、原continuous RoPE、默认Register读Action的单向mask，生成分支仍为原加噪和10步flow。当前投影层、DiT、Scorer正常训练；Scorer输入轨迹及预测未来token继续detach。训练seed2在模型创建前设置，val及训后正式navtest使用FP32，navtest逐场景seed2；从预训练初始化重新训练，不恢复已训A28权重。


直接对照为“当前DINOv3 ViT-L LoRA＋冻结未来Wan VAE patch4” **93.7713**；主A28为94.0420。这组还没有正式PDMS，不能判断换成双端VAE后的收益。官方VAE当前和未来接口实测通过，新增7项与既有31项检查通过，覆盖冻结、投影反传、Scorer detach、无EMA以及完整checkpoint恢复。权重接口检查使用合成像素，只验证shape与梯度，没有生成NAVSIM成绩。冻结源码共3,716份文件，包含外部Wan VAE源文件；真实Hydra训测配置一致性查询通过。


启动命令（8节点中每节点启动一次）：


```bash

bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_a28_vae_both_frozen_train_eval.sh

```


[配置](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/navsim/planning/script/config/training/gapfill_a28_vae_both_frozen_patch4.yaml) · [DLC实际冻结配置](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vae_both_frozen_20261115_140743/source_snapshot/DrivoR/navsim/planning/script/config/training/gapfill_a28_vae_both_frozen_patch4.yaml) · [任务登记](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vae_both_frozen_20261115_140743/registered_jobs.json) · [训测配置核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vae_both_frozen_20261115_140743/wrapper_validation.json) · [官方权重接口核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/a28_vae_both_frozen_20261115_140743/real_weight_validation.json)。新任务训练和正式测试结束直接释放，无额外保留；日志、checkpoint及结果留在共享目录。

## 每帧1个Register、共8个未来token：独立重跑（2026-11-15 15:34）


本组独立重跑已完成25轮及最终正式测试，PDMS为[**93.9654**][r-GF-a28_register_avg1_repeat]；首轮94.0220继续保留，相差-0.0566，配对区间[-0.3382, +0.2048]跨0。


复用首轮冻结训练源码及同一D8数据根目录，未修改训练实现；真实Hydra查询确认完整模型和Trainer参数与首轮一致，仅输出目录使用新run ID。当前仍为DINOv3 ViT-L Q/V LoRA32，未来为同型号EMA原生Register，每帧将4个归一化Register求平均成1个，8帧共8个、每个1024维；未来加噪、预测、监督和Scorer都使用这8个。预测轨迹及预测Register送Scorer时继续detach。


全量navtrain85,109场景、独立val18,179场景，8节点×8GPU、25轮／33,250次更新、Proposal64；原Action-DiT预训练、原continuous RoPE、默认单向mask、H＋0.5D8轨迹L1及H＋D8未来监督。训练seed2，val和正式navtest使用FP32，正式测试逐场景seed2；从预训练初始化重新训练，不恢复首轮或A28已训练checkpoint。训练后自动测试，结束后直接释放，无额外保留。


这是相同训练seed2的再次训练，不能视为跨训练seed重复，也不保证CUDA训练逐位一致。本组最终正式CSV已完整覆盖12,146场景，成绩与首轮分别保留。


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

<!-- A28_FREEZE_REPEAT_EPOCH16_NAVTEST_20261116_BEGIN -->
### 冻结未来DINOv3：最新重跑的不同epoch权重补测（2026-11-16）

同一训练 `gapfill_a28_frozen_future_repeat_seed2_20261109_002556` 的第16、19、20轮checkpoint已单独完成navtest。每次完整12,146个场景全部有效，逐场景seed2、FP32、Proposal64，沿用该训练的原始代码快照和模型配置；这三次补测均使用已有训练权重。

| 同一重跑训练的权重 | navtest PDMS，seed2 | Δ对第25轮 |
| --- | ---: | ---: |
| 第16轮，`epoch=15-step=21280.ckpt` | **93.1811** | **-0.7821** |
| 第19轮，`epoch=18-step=25270.ckpt` | **93.8585** | **-0.1048** |
| 第20轮，`epoch=19-step=26600.ckpt` | **93.8665** | **-0.0967** |
| 第25轮，`last.ckpt` | **93.9632** | +0.0000 |

第19轮对第16轮的PDMS差值为 **+0.6774**，对第20轮为 **-0.0081**，对第25轮为 **-0.1048**。当前LoRA、未来独立冻结DINOv3、原生4个Register/帧×8帧均保持一致；8卡分片的场景集合严格互斥，合并后与完整navtest一致。

[第16轮正式CSV](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_frozen_future_repeat_epoch16_navtest_20261116_172659/2026.11.16.18.31.22.csv) · [第19轮正式CSV](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_frozen_future_repeat_epoch19_navtest_20261116_202200/2026.11.16.21.23.50.csv) · [第20轮正式CSV](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_frozen_future_repeat_epoch20_navtest_20261116_183826/2026.11.16.19.44.30.csv) · [第19轮checkpoint与分片核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_frozen_future_repeat_epoch19_navtest_20261116_202200/manifest.json) · [第19轮汇总核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_frozen_future_repeat_epoch19_navtest_20261116_202200/result.json)。
<!-- A28_FREEZE_REPEAT_EPOCH16_NAVTEST_20261116_END -->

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

[r-a28_no_dit_pretrain_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_new_completed_bf16_flash2_20261123/a28_no_dit_pretrain_last/result.json

[r-a28_dit1024_pretrained_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_new_completed_bf16_flash2_20261123/a28_dit1024_pretrained_last/result.json

[r-wan21_1p3b_repeat_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_new_completed_bf16_flash2_20261123/wan21_1p3b_repeat_last/result.json

[r-a28_wan21_1p3b_vae_both_frozen_patch4_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/retry_file_limits_20261123/a28_wan21_1p3b_vae_both_frozen_patch4_last/result.json

[r-a28_register_query_l1_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_query_datasize_bf16_flash2_20261123/a28_register_query_l1_last/result.json

[r-a28_action_query_l1_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_query_datasize_bf16_flash2_20261123/a28_action_query_l1_last/result.json

[r-a28_both_query_l1_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_query_datasize_bf16_flash2_20261123/a28_both_query_l1_last/result.json

[r-quarter_a28_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_query_datasize_bf16_flash2_20261123/quarter_a28_last/result.json

[r-half_a28_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/a28_local_nine_bf16_flash2_20261123/a28_query_datasize_bf16_flash2_20261123/half_a28_last/result.json

[r-a28_repeat_last]: /cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_submissions/paper_bf16_flash2_20261117_114326/a28_repeat_last/result.json
