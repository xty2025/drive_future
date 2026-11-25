# 已训练 Action-DiT 的 navtest 评测

普通 Transformer 的三组 GT 对照使用 `run_drivor_query_gt_evaluation.sh <single_gt_long|single_gt_long_register|human_diverse8_l1> <checkpoint>`，固定 FP32；所选配置决定是否构造未来分支，推理无需未来 RGB 或 GT 数据。训练和自动测试命令见 [三个 GT 对照](../../project_docs/DRIVOR_QUERY_GT_BASELINES.md)。

`human_xl1_diverse8_l1` / `single_gt_long_xl1` 只替换训练轨迹 loss，测试沿用普通 DINOv3-L Action-DiT 网络和 10 步 Euler。两组独立 `*_train_eval.sh` 自动进行 FP32 navtest，命令见 [Action-DiT X L1](../../project_docs/DRIVOR_ACTION_DIT_X_L1.md)。

普通 Transformer Action/Future queries 使用 [run_drivor_query_register_evaluation.sh](run_drivor_query_register_evaluation.sh) 加完整 checkpoint 路径，固定 FP32。融合 Scorer 的 checkpoint 需追加 `agent.config.future_register.scorer.enabled=true`。四个训练后自动测试入口已分别选择对应的 Scorer 配置；完整命令见 [普通 Transformer queries](../../project_docs/DRIVOR_QUERY_REGISTER.md)。

新的 `human_diverse8_l1` / `human_diverse8_vmse` 只改变训练监督，测试使用普通DINOv3-L Action-DiT结构。训练后自动FP32 navtest命令见 [human + diverse8](../../project_docs/DRIVOR_ACTION_DIT_HUMAN_DIVERSE8.md)。

新的 DINOv3-L Action/Register 联合去噪模型使用 `run_drivor_action_dit_dinov3_vitl_register_evaluation.sh <register|register_scorer|register_staged> <checkpoint>`，默认 FP32、每卡 batch1、32 个 CPU 评分进程。三个训练后自动测试命令见 [未来 register 说明](../../project_docs/DRIVOR_ACTION_DIT_DINOV3_REGISTERS.md)。

其单 human GT 对照使用参数 `register_scorer_single_gt`，测试模型结构仍为 register Scorer、默认 FP32。训练与自动测试命令见 [单 GT 对照](../../project_docs/DRIVOR_ACTION_DIT_REGISTER_SINGLE_GT.md)。

pseudo-expert v MSE + registers 两版使用同一测试脚本，第一个参数分别为 `pseudo_expert_vmse_register` / `pseudo_expert_vmse_register_scorer`，第二个参数为完整 checkpoint，默认 FP32。测试只恢复模型，无需 pseudo-expert 或未来帧数据；完整命令见 [pseudo-expert + registers](../../project_docs/DRIVOR_ACTION_DIT_PSEUDO_EXPERT_VMSE_REGISTERS.md)。

DrivoR + CLOVER pseudo-expert coverage 使用 [run_drivor_pseudo_expert_evaluation.sh](run_drivor_pseudo_expert_evaluation.sh) 加完整 checkpoint 路径，内部使用原 `drivoR` 模型、FP32（`32-true`）、每卡 batch 1 和 32 个 CPU 评分进程；训练后自动测试同样默认 FP32。单独测试及训练后自动测试命令见 [pseudo-expert 说明](../../project_docs/DRIVOR_PSEUDO_EXPERT.md#4-pai-dlc-启动命令)。

DINOv3 和 V-JEPA 2 使用各自的 agent 配置。对应的“训练成功后自动测试”命令见 [DINOv3 说明](../../project_docs/DRIVOR_ACTION_DIT_DINOV3.md#6-训练成功后自动测试-navtest)和 [V-JEPA 2 说明](../../project_docs/DRIVOR_ACTION_DIT_VJEPA2.md#训练成功后自动测试-navtest)。下面默认脚本对应原有 DINOv2 checkpoint。

V-JEPA 2.1 使用 `agent=drivoR_action_dit_vjepa2_1_vitl`，完整训练后测试命令见 [V-JEPA 2.1 说明](../../project_docs/DRIVOR_ACTION_DIT_VJEPA2_1.md#训练成功后自动测试-navtest)。

原版 DrivoR 的 Bank / V-JEPA / 独立未来分支实验使用 [run_drivor_world_evaluation.sh](run_drivor_world_evaluation.sh)，第一个参数选择 `bank`、`vjepa2_vitl`、`vjepa2_1_vitl`、`vjepa2_world` 或 `vjepa2_world_multigt`，第二个参数是完整训练checkpoint。配置与训练后自动测试见[四组实验说明](../../project_docs/DRIVOR_WORLD4SCORER_VARIANTS.md)。

入口：[run_drivor_action_dit_trained_nav1_evaluation.sh](run_drivor_action_dit_trained_nav1_evaluation.sh)。默认评测指定的完整训练权重：

```text
DrivoR/exp/ke/training_drivoR_action_dit_navtrain/multinode/lightning_logs/version_3/checkpoints/epoch=24-step=33250.ckpt
```

脚本使用与该 checkpoint 匹配的 `agent=drivoR_action_dit`：当前单前视原生 DINOv2 patches、672×1148 图像、64 条候选、10 步 Euler、原 DrivoR Scorer。完整 checkpoint 严格恢复全部网络参数，评测无需先加载 Action-DiT 初始化文件。

## DLC 单节点启动

配置 **1 个节点、8 张 GPU**，启动命令填写：

```bash
cd /cpfs29jb/data/zhaozc/project/drive_future

NPROC_PER_NODE=8 \
DRIVOR_EXPERIMENT=eval_navtest_drivor_action_dit_navtrain_v3_epoch24 \
DRIVOR_RUN_ID=action_dit_v3_navtest_run1 \
bash DrivoR/scripts/evaluation/run_drivor_action_dit_trained_nav1_evaluation.sh
```

脚本自动激活 `/cpfs29jb/data/zhaozc/miniconda3/envs/drive_future`，内部使用 `torchrun --standalone --nnodes=1`。推理默认 BF16、每卡 batch 1；收齐预测后，rank 0 使用 32 个 CPU 进程计算 PDM 分数，不启动 Ray。

结果目录为：

```text
DrivoR/exp/ke/eval_navtest_drivor_action_dit_navtrain_v3_epoch24/action_dit_v3_navtest_run1/
```

逐场景结果在带时间戳的 CSV 中，汇总成绩在 `pdms_summary.txt`。更换 `DRIVOR_RUN_ID` 可区分重复评测。

## 数据与可覆盖参数

测试读取 `data/navsim/navsim_logs/test`、`data/navsim/sensor_blobs/test` 和 `data/metric_cache_navtest`。相机读取沿用现有本地/OSS 流程。

| 环境变量 | 默认值 / 用途 |
|---|---|
| `NPROC_PER_NODE` | 可见 GPU 数；DLC 命令中显式设为 8 |
| `DRIVOR_CHECKPOINT` | 上述 version_3 / epoch 24 checkpoint；可换为同一模型结构的完整权重 |
| `DRIVOR_EVAL_PRECISION` | `bf16-mixed` |
| `DRIVOR_EVAL_BATCH_SIZE` | `1`，每卡推理 batch |
| `DRIVOR_NUM_WORKERS` | `4`，每卡数据加载 workers |
| `DRIVOR_SCORE_WORKERS` | `32`，主进程评分池的 CPU 进程数 |
| `DRIVOR_EVAL_WORKER` | `single_machine_thread_pool`，启用其 `use_process_pool=true` |
| `NAVSIM_TEST_METRIC_CACHE_PATH` | `drive_future/data/metric_cache_navtest` |

命令末尾可追加 Hydra 参数；例如 `train_test_split.scene_filter.max_scenes=64` 限制评测规模。默认 DLC 命令不限制场景数，按完整 navtest 配置评测。

仅查看模型配置：

```bash
bash DrivoR/scripts/evaluation/run_drivor_action_dit_trained_nav1_evaluation.sh \
  --cfg job --package agent --resolve
```

## 本地验证

已核对权重的 epoch=24、global_step=33250，完成脚本语法和配置检查，并用该 checkpoint 跑通真实测试数据的双 A100/BF16 推理与 CPU 进程池评分。Smoke 场景上限为 2，实际与 metric cache 交集为 1 个场景，成功评分 1 个；该检查不代表全量 navtest 成绩。

验证记录：[validation.json](../../../artifacts/drivor_action_dit_v3_evaluation_20261015/validation.json)。


## 固定seed=2的独立navtest与99组复测

2026-10-31起，`run_pdm_score_multi_gpu.py`默认基础seed=2，并按场景token固定候选噪声，隔离每个场景的CPU/CUDA/NumPy/Python随机状态。训练和每轮val策略不变。99组复测使用4个8节点×8GPU的DLC，每节点顺序跑3～4组，统一FP32，输出到各原评测目录的新子目录。

所有训练后自动navtest入口现在都显式传入`seed=2`：覆盖原Action-DiT、Register、Diverse8、普通Transformer、World/Bank、Pseudo-expert、原半量和Method17半量/navtrain/trainval。即使训练使用其它seed，自动测试仍使用基础seed2。共用评测launcher也显式设置默认`seed=2`，每次测试会写入`seed_protocol.json`。

这里固定的是同一场景的Action/Register采样噪声，而不是对每个场景重复使用同一组噪声；场景seed由`(2 + int(scene_token, 16)) mod 2**64`得到。独立手工评测如需做多seed对照，仍可在共用评测命令末尾显式指定`seed=N`。

[完整说明、4个启动命令及任务JSON](../../project_docs/DRIVOR_SEED2_RETEST.md)。
