# 改动17：全量 navtrain / trainval

两版均使用加速后的改动17，从随机初始化的 L 尺寸 DiT 开始训练；网络、GT、loss、未来分辨率和推理方式与半量 `method17_baseline` 相同。只扩大训练场景集合，并按实际样本数更新学习率调度。

| 版本 | Python入口 | 训练场景 | 每轮val | 默认每轮步数 / 25轮总步数 | 指定DLC |
|---|---|---:|---|---:|---|
| 全量 navtrain | `run_training.py` | 85,109 | 独立的18,179个val场景 | 1,330 / 33,250 | `dlcrd7vgrx8497pl` |
| 全量 trainval（navtrainval） | `run_training_full.py` | 103,288＝85,109＋18,179 | 原val已参与训练，仅作训练子集监控 | 1,614 / 40,350 | `dlcrd7vgruhrjp07` |

两版都用完整的 `train_test_split=navtrain` token列表。普通入口按原 `train_logs` 取训练场景；full入口在构造数据集之前把 `train_logs` 和 `val_logs` 去重合并。没有经过半量启动器，也没有沿用 `navtrain_half` 的token筛选。最终独立成绩都使用 **FP32 navtest**。

## 模型与训练设置

- DiT：hidden 1024、24层、16 heads×64、FFN4096，随机初始化，含register分支413,522,947参数。
- 每场景64个proposal；每条为 `[Action 8 | Register 32]`。Action RoPE为0～7，Register RoPE独立为0～31；Register能看Action，Action看不见Register，组内全可见。
- 当前前视1152×672，DINOv3 ViT-L冻结原生权重、训练LoRA；不加scene query，使用3024个原生patch作为视觉K/V。
- 未来图384×384，每个GT对应+0.5～4.0s的8帧；EMA DINOv3-L每帧输出4个原生register，监督目标为每条32×1024。沿用EMA decay 0.999。
- human GT＋最多8条有效D8：物理坐标 `human L1 + 0.5 × D8 L1 coverage`。每个GT独立选最近proposal，允许共用proposal；同一proposal的register对齐该GT对应未来，采用X-prediction转v MSE和sigma下界0.1，按有效GT平均。
- 轨迹和register加噪输入仍全部锚定human GT及human未来；训练一次DiT前向，推理10步Euler。
- Scorer消费预测轨迹＋register，两者输入detach；视觉梯度路径保留。
- 沿用加速：关闭DiT梯度重算、推理在GPU内缓存视觉K/V、teacher batch 32、共享无损未来RGB缓存；joint验证跳过未来RGB训练目标，保留全部64候选评分诊断。
- 默认8机×8卡、每卡batch 1、累积1、总batch64、seed2、25轮、BF16训练。每轮保存权重并测FP32 val，结束后自动FP32 navtest。

## 配置与启动命令

共用agent配置：[drivoR_method17.yaml](../navsim/planning/script/config/common/agent/drivoR_method17.yaml)。它继承改动17的模型配置；数据范围由以下两个独立训练配置指定：

| 版本 | 训练配置 |
|---|---|
| navtrain | [method17_navtrain.yaml](../navsim/planning/script/config/training/method17_navtrain.yaml) |
| trainval | [method17_trainval.yaml](../navsim/planning/script/config/training/method17_trainval.yaml) |

```bash
cd /cpfs29jb/data/zhaozc/project/drive_future

# 全量navtrain：训练＋FP32 navtest
bash DrivoR/scripts/training/run_drivor_method17_navtrain_train_eval.sh

# 全量trainval：训练＋FP32 navtest
bash DrivoR/scripts/training/run_drivor_method17_trainval_train_eval.sh
```

只训练时，分别使用同名的 `_training.sh`。DLC自动提供节点地址与rank；脚本默认8机×8卡。若需指定输出标识，启动前设置 `DRIVOR_RUN_ID`。

单独测试已有checkpoint：

```bash
bash DrivoR/scripts/evaluation/run_drivor_method17_evaluation.sh navtrain /path/to/last.ckpt
bash DrivoR/scripts/evaluation/run_drivor_method17_evaluation.sh trainval /path/to/last.ckpt
```

## 数据与输出

图像/日志沿用 `data/navsim`，训练metric cache为 `data/metric_cache_navtrain`，测试cache为 `data/metric_cache_navtest`。D8 GT沿用 `Cosmos3forMultiGT/runtime/multigt_raw64/outputs/navtrain_diverse8_dense_0p1s_f64`，其中已经包含hist3补充场景的软链接；未来视频沿用 `runtime/rollouts/navtrain_diverse8_full_allcosmos_cuda_v1_gpu256`，384×384的RGB缓存复用 `DrivoR/exp/world4scorer_data/frames_diverse8`。

之前A27/A28全量数据核对覆盖103,288条场景：主批次103,083＋hist3补充205；其中61个场景无有效D8，保留human监督。相同GT/视频/缓存读取路径已有两次103,288场景的完整训练记录。本次复用这些数据与读取器，详见[A27/A28全量数据说明](DRIVOR_A27_A28_TRAINVAL_FULL.md)。

本次全量系列独立输出到：

```text
DrivoR/exp/method17_full_data/ke/
  training_drivoR_method17_navtrain/<RunID>/
  eval_navtest_drivoR_method17_navtrain/<RunID>/
  training_drivoR_method17_trainval/<RunID>/
  eval_navtest_drivoR_method17_trainval/<RunID>/
```

可用 `DRIVOR_METHOD17_OUTPUT_ROOT` 覆盖根目录。trainval训练额外写出 `trainval_full_scope.json` 和 `trainval_full_dataset.json`，记录实际合并日志与样本数。

## 验证与续接

两个Hydra配置和六个训练/联跑/测试入口通过本地smoke；实际模型与loss配置同加速版改动17，数据范围、训练入口、调度样本数及FP32测试均已核对。没有重新进行大规模模型验证，没有用smoke生成NAVSIM指标。

两台DLC均复用原有保留进程：navtrain接在未来576×336实验之后；trainval等待MoT所有节点退出成功且主节点FP32 navtest完成。独立监控进程检查完成记录和GPU空闲状态，然后通过8节点屏障启动新实验，不改写运行中的训练脚本。[本次续接记录](../exp/method17_full_data/chain_full_20261030_152427/README.md)。
