# 改动17半量：轨迹、未来监督与分组加噪消融

四组独立基于加速版改动17，均使用42,555个场景、L规格随机DiT、当前前视DINOv3-L及LoRA。除第1组移除未来预测外，未来图仍384×384，使用EMA DINOv3的原生4个register/帧，8帧共32个未来token。

| 组别 / 入口标识 | 轨迹监督 | 未来监督 | Scorer输入 | 加噪锚点 | 续接DLC |
|---|---|---|---|---|---|
| 1 / `method17_single_gt` | 单human物理L1 | 无未来预测、无未来loss | 原DrivoR方式：轨迹＋当前视觉/ego | 64份human轨迹 | `dlc16mhamjyg8qtw` |
| 2 / `method17_single_gt_register_scorer` | 单human物理L1 | 只对齐human对应的真实未来，register vMSE | 轨迹＋预测register融合 | 64份human轨迹和human未来 | `dlc1aktix72nfi39` |
| 3 / `method17_human_only_future` | human L1＋0.5×D8 L1 coverage | 只对齐human对应的真实未来，register vMSE | 轨迹＋预测register融合 | 仍全部human锚点 | `dlcslntvvurid4mv` |
| 4 / `method17_grouped_noise` | 同改动17：human L1＋0.5×D8 L1 coverage | 同改动17：human＋有效D8未来，register vMSE | 轨迹＋预测register融合 | 按human＋有效D8分组；轨迹和未来来自同一GT | `dlcrd7vgrx8497pl` |

第1、2组没有长GT、D8或旧M4轨迹监督。第1组使用已有 `DrivoRActionDiTXL1Agent`，不会构造未来teacher、未来预测头或register融合模块；图像骨干内部原有storage tokens仍按DINOv3自身方式工作，下游K/V依然只取原生patch。

第2组复用原Action/Register联合生成器和融合Scorer，并为单human补齐显式 `future_register.human_loss_type: l1` 路径。轨迹loss和未来匹配均使用同一个物理坐标L1赢家。未配置该选项的旧单human register实验仍保持原vMSE行为。

第3组复用 `supervision_scope: human_only`：仍加载D8轨迹用于轨迹coverage，但不加载D8未来RGB/视频，不计算其未来loss。human从全部64条预测轨迹中选最近proposal；只取该proposal同位置的register，对齐human未来。

第4组复用 `input_gt_assignment: balanced_human_diverse`。若有8条有效D8，则64份输入分为human 8份、每条D8各7份；不足8条时按实际有效GT数均分，余数给human，无效GT不分配输入。轨迹和register使用相同的GT槽位作为加噪锚点，二者噪声分别独立生成；每场景所有候选仍共享原规则采样的t。

**分组只影响输入，不限制输出匹配范围。** 每个GT仍从全部64个proposal中独立选最近者，允许多个GT选中同一个proposal，再取同一proposal的未来token计算对应GT的未来loss。轨迹和未来loss及其权重不改动。

共同设置：DiT hidden1024、24层、16×64 heads、FFN4096，随机初始化；每场景仍生成64条轨迹。第2～4组顺序为 `[A8,R32]`，A的RoPE为0～7、R独立为0～31，R能看A而A不能看R。第1组只有A8，其RoPE从0开始。轨迹和预测register进入Scorer前detach，当前视觉梯度保持；训练一次DiT前向，推理10步Euler。

## 配置与命令

| 组别 | Agent配置 | 训练配置 |
|---|---|---|
| 1 | [single_gt](../navsim/planning/script/config/common/agent/drivoR_half_method17_single_gt.yaml) | [half_method17_single_gt.yaml](../navsim/planning/script/config/training/half_method17_single_gt.yaml) |
| 2 | [single_gt_register_scorer](../navsim/planning/script/config/common/agent/drivoR_half_method17_single_gt_register_scorer.yaml) | [half_method17_single_gt_register_scorer.yaml](../navsim/planning/script/config/training/half_method17_single_gt_register_scorer.yaml) |
| 3 | [human_only_future](../navsim/planning/script/config/common/agent/drivoR_half_method17_human_only_future.yaml) | [half_method17_human_only_future.yaml](../navsim/planning/script/config/training/half_method17_human_only_future.yaml) |
| 4 | [grouped_noise](../navsim/planning/script/config/common/agent/drivoR_half_method17_grouped_noise.yaml) | [half_method17_grouped_noise.yaml](../navsim/planning/script/config/training/half_method17_grouped_noise.yaml) |

```bash
cd /cpfs29jb/data/zhaozc/project/drive_future

# 1. 单human，原Scorer，无未来register预测
bash DrivoR/scripts/training/run_drivor_half_method17_single_gt_train_eval.sh

# 2. 单human，human未来register预测＋融合Scorer
bash DrivoR/scripts/training/run_drivor_half_method17_single_gt_register_scorer_train_eval.sh

# 3. human＋D8轨迹，但只监督human未来register
bash DrivoR/scripts/training/run_drivor_half_method17_human_only_future_train_eval.sh

# 4. 原改动17监督，轨迹/未来输入按有效GT分组加噪
bash DrivoR/scripts/training/run_drivor_half_method17_grouped_noise_train_eval.sh
```

默认8机×8卡、每卡batch1、累积1、总batch64、seed2、25轮。每轮保存权重并做FP32 val，保留全部64候选评分诊断；结束后自动FP32 navtest。输出统一放在 `DrivoR/exp/method17_half_ablations/ke/training_drivoR_half_<入口标识>/<RunID>/` 和对应 `eval_navtest_drivoR_half_*` 目录。

## 验证与历史loss结论

四份配置和12个训练/联跑/测试入口检查通过。四组均以完整L规格、64候选完成一次前向、反向、优化器更新及FP32无GT推理；验证轨迹L1、未来GT数0/1/1/9、Scorer梯度截断和分组配对。额外两个小模型测试刻意构造物理L1与归一化vMSE选择不同proposal，确认单human未来loss跟随所选轨迹，旧vMSE默认行为不变。smoke使用合成当前图和评分标签，没有产生NAVSIM成绩。

已有结果尚不能判断register的直接L1和vMSE哪个更好：普通Transformer系列使用L1，Action-DiT系列使用vMSE，缺少同一架构只切换register loss的对照。之前A21/A22等对比的是轨迹loss；本次第2～4组继续保持改动17的register vMSE及sigma下界0.1。

[本次续接记录](../exp/method17_half_ablations/chain_supervision_20261030_164656/README.md) · [配置核对](../exp/method17_half_ablations/chain_supervision_20261030_164656/validation/config_validation.json) · [模型smoke](../exp/method17_half_ablations/chain_supervision_20261030_164656/validation/smoke_supervision.json)
