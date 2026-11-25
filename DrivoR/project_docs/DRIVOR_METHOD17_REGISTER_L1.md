# 改动17半量：Register直接X-L1消融

本实验独立继承加速版改动17，只覆盖一个模型配置：

```yaml
future_register:
  loss_type: x_l1
```

未来loss先按每个GT的轨迹匹配索引选中同一proposal的register，再计算预测干净特征与EMA目标的绝对误差。依次平均每帧的4个token/1024个通道、有效未来帧、有效GT和batch。

相对原来的vMSE，直接X-L1不除以sigma，也不乘 `schedule.training_weight(t)`；未来loss权重仍为1。原 `velocity` 和 `x_mse` 分支保留原计算。加噪输入、t采样、X-prediction输出及推理时X转v的10步Euler更新都保持不变。

其他设置全部沿用改动17：

- 半量42,555场景；L规格DiT随机初始化，1024宽、24层、16×64 heads、FFN4096。
- 单前视1152×672、DINOv3-L＋LoRA；未来图384×384，EMA教师输出每帧4个原生register。
- 每场景64条候选，每条同步预测8×4＝32个未来token；A/R各自RoPE从0开始，R能读A而A不能读R。
- human＋有效D8的轨迹和未来监督均保留。轨迹loss仍为human物理L1＋0.5×D8物理L1 coverage。
- 所有加噪锚点仍来自human轨迹与human未来。每个GT从全部64条输出中独立匹配最近proposal，允许共享proposal。
- 预测register继续与轨迹一起送入融合Scorer，二者detach；当前视觉梯度路径保留。

## 配置和命令

[Agent配置](../navsim/planning/script/config/common/agent/drivoR_half_method17_register_l1.yaml) · [训练配置](../navsim/planning/script/config/training/half_method17_register_l1.yaml)

```bash
cd /cpfs29jb/data/zhaozc/project/drive_future
bash DrivoR/scripts/training/run_drivor_half_method17_register_l1_train_eval.sh
```

默认8机×8卡、总batch64、25轮；每轮保存checkpoint并做FP32 val，保留64条候选评分诊断，训练后自动FP32 navtest。只训练可使用同名 `_training.sh`。

输出位于 `DrivoR/exp/method17_half_ablations/ke/training_drivoR_half_method17_register_l1/<RunID>/` 和对应的 `eval_navtest_drivoR_half_method17_register_l1/<RunID>/`。

## DLC顺序

2026-10-31已迁移到`dlcqj93bfsea2kzc`：**当前DINO patch4 → 本次Register X-L1**。前序8节点的命令全部成功、FP32 navtest完成且GPU空闲后才启动。旧`dlcslntvvurid4mv`的L1入口已停用，原来的human-only未来实验保留。

本次L1实验仍独立基于改动17，使用human＋D8未来的原生register监督，不继承前序DINO patch4的目标类型，也不加载前序训练权重。目标8节点的独立等待程序已挂好，原训练进程和容器保留进程未变。

新RunID：`half_method17_register_l1_seed2_after_dlcqj93bfsea2kzc_20261031_011730`。[迁移、命令与输出记录](../exp/method17_half_ablations/move_register_l1_20261031_011730/README.md)。

## 验证

配置比对确认只改变 `future_register.loss_type`；训练/联跑/测试3个入口通过检查。3个损失测试覆盖直接X-L1的时刻无关性、有效帧/GT平均、重复匹配及未匹配proposal零梯度，同时保留旧vMSE和X-MSE结果。

单场景、完整L规格的训练前向/反向、优化器更新和FP32无GT推理通过；register loss与独立的直接特征L1参考实现一致。真实未来RGB配合合成当前图及评分标签用于smoke，没有产生NAVSIM性能指标。

[初始实现与验证记录](../exp/method17_half_ablations/chain_register_l1_20261030_174113/README.md)。历史45份Action-DiT register训练配置仍然全部是vMSE；本次是新增加的显式X-L1对照，未改变此前实验的配置。

## 最终权重BF16复测：与同范围vMSE基线比较（2026-11-23）

两组均为半量42,555场景、M17-L、25轮／16,625次更新、完整12,146场景navtest。保留各自训练loss与最终权重，推理采用BF16＋Flash、2步、seed2、64候选。

| Register loss | 原FP32／10步 PDMS | BF16／2步 PDMS | Δ对同范围BF16 vMSE基线 | 本次完整结果 |
| --- | ---: | ---: | ---: | --- |
| vMSE | 93.5212 | 93.6594 | +0.0000 | [result](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/loss_bf16_flash2_local_20261123/m17_baseline_last/result.json) |
| X-L1 | 93.6052 | 93.5564 | -0.1029 | [result](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/loss_bf16_flash2_local_20261123/m17_register_l1_last/result.json) |

本次未来vMSE→X-L1的PDMS变化-0.1029分，为既有两份训练权重的点估计，没有新增多训练种子显著性结论。只换未来loss，保留加噪输入、t采样和Flow推理，与此前Query直接L1对齐的生成路径改动分开；两种loss原始数值也不能直接比较。相对原FP32分别变化+0.1382／-0.0487分，包含精度、注意力与步数的组合改变。全量A28使用不同训练范围，按本组M17半量基线计算差值。

所有分项及训练／测试配置见[BF16消融汇总](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/project_docs/PAPER_TABLE_ORDER_BF16_FLASH_2STEP_RESULTS_20261117.md)、[本地完成报告](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/loss_bf16_flash2_local_20261123/REPORT.md)。
