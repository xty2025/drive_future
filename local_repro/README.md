# 官方 DrivoR 复现 + Loop Evolution（plan v2）本机记录

仓库：`/mnt/zhaozc_workspace/DrivoR` = valeoai/DrivoR **固定提交 fc6e5aa**（plan v2 指定）。
参考配置：`/mnt/zhaozc_workspace/project/LQH/Drivor-orial/DrivoR-main`（数据布局、
train metric cache、环境激活方式与其 DLC 脚本一致）。

## 官方基线配置（不变项）

官方 README NAVSIM-v1 命令：`run_training_full.py`，4×A100 × batch16 × 累积1 =
**global batch 64**，AdamW lr 2e-4（base_batch_size 64，sqrt 缩放），seed2，25 epochs，
16-mixed，ref_num=4、one_token_per_traj、tf 256/1024、refiner_num_heads=1、
long_trajectory_additional_poses=2、prev_weight=0、inter_weight=0（yaml 默认）。
**官方调度器只算 batch_size×num_gpus（不含累积）**，ramp 10% + cosine，
T_max=ceil(dataset_size/64)×25。

16 卡等价：`16 × batch4 × 累积1 = 64`（`run_baseline_16gpu_dlc.sh`）。
单卡等价：`batch16 × 累积4`，`agent.num_gpus=4` → 调度器 global=64、lr/T_max 逐式一致
（`run_baseline_single_gpu_smoke.sh`；显存不足可切 batch8/4 并自动配 num_gpus/累积）。

## 数据与环境

| 项 | 位置 |
|---|---|
| 环境 | `/mnt/zhaozc_workspace/envs/drivor`（py3.10，torch 2.4.0 PPU；参考脚本的 drivorpython 环境缺 libcublas 已损坏，弃用） |
| 数据集 | `dataset` → `LQH/DrivoR-main-copy/dataset`（navsim_logs/sensor_blobs 的 trainval+test、maps） |
| 训练 metric cache | `exp/train_metric_cache` → `official_metric_cache_navtrain_20261005/metric_cache`（train 变体，官方训练 oracle 用） |
| navtest metric cache | `exp/metric_cache` → `drivor_official_navtest_full_cache_20261007/metric_cache`（official 类含 trajectory，136 log/12146 场景） |
| DINOv2 ViT-S 权重 | `weights` → `official_DrivoR_clean/weights`（vit_small_patch14_reg4_dinov2.lvd142m/model.safetensors） |

## Loop Evolution 实现（plan v2）

新增/改动（基线路径保持原样，全部改动带开关或默认不变）：

| 文件 | 内容 |
|---|---|
| `navsim/agents/drivoR/trajectory_edit.py` | 纯张量几何：控制反推（a/κ）、限幅/变化率/重积分、信任域/重建误差/去重 |
| `navsim/agents/drivoR/loop_evolution.py` | SharedCandidateBlock（无候选 self-attn、逐行深度嵌入、K/V 一次投影）、CandidateBank（64 槽、h0..h3、非原地 scatter 保梯度）、固定 7×32 波表、选父/编辑/收益/预筛/同层验收、三出口读出（FP32 logsigmoid/logsumexp，pdm_score 与 pred_pdms） |
| `navsim/agents/drivoR/score_module/scorer.py` | 提取 `score_components`（六头共享，forward 行为不变） |
| `navsim/agents/drivoR/drivor_model.py` | `loop_evolution.enabled` 互斥分支：48 proposal 生成器 + LoopEvolution，输出 64 槽 bank 与谱系元数据 |
| `navsim/agents/drivoR/loop_evolution_agent.py` | DrivoRLoopEvolutionAgent：训练构造后、优化器前显式 warm-start 迁移 |
| `navsim/agents/drivoR/loop_warmstart.py` | 官方 ckpt→loop 迁移（init_feature 前 48 行；layers.0 cross-attn in_proj 拆 Q/K/V；三 norm+FFN；深度表零、编辑头新初始化；weights_only=True；键映射日志+往返断言） |
| `navsim/agents/drivoR/layers/losses/loop_evolution_loss.py` | L_base + 0.25·h1 + 0.5·h2 + λrank + λedit + λgain；label_ok（TTC≠2、有限、范围）；0.5→0 非原地；按有效数归一再按场景平均，空集零 |
| `navsim/planning/script/run_training*.py` | `auto_resume` 开关（默认 true 保持基线行为）；val `drop_last_val` 可配（默认 true） |
| `navsim/planning/training/agent_lightning_module.py` | plan §8 修复：score_error 按真正选中 id gather、同 0..1 尺度（消除 [B]-[B,1] 广播与 log/线性混用）；hit@1 并列给分 |
| `config/common/agent/drivoR_loop_evolution.yaml` | proposal_num=48 + loop_evolution 全参数 + loop 损失权重 |
| `config/training/loop_evolution_training.yaml` | run_training.py 入口、冻结 fit/val 清单、auto_resume=false、drop_last_val=false、16 卡 batch4 |
| `tools/build_loop_manifests.py` | 由官方 split 确定性生成 fit/val/calibration/navtest 四清单（按 log 切分、断言互斥）：fit=13164、val=1381、calibration=16、navtest=1349 |
| `tests/test_loop_evolution.py` | 12 项回归 |

### 回归测试（12/12 通过）

7 波排程 vs 深度顺序参考逐位一致（几何/h0..h3/谱系/验收/选中）；padding 宽度
32/48/64 不变性；波表行数 [28×6,24]=192；全无效应急（有限零轨迹）；<8 有效根循环复用；
零编辑精确复制；±π 包角与零速父；编辑限幅与插值；三出口梯度均达共享块/深度表/编辑头/
收益头/分支偏置；读出公式与上游逐式一致；TTC=2/NaN 标签屏蔽与非原地映射；
官方→loop 迁移（前 48 行、Q/K/V 拆分、深度零、新头清单）。

### 训练口径

- 损失：L_base（生成器模仿+多样性[inter_weight=0 同官方] + h3 六项 BCE）
  + 0.25·h1 BCE + 0.5·h2 BCE + 0.1·rank + 0.1·edit + 0.1·gain。
- edit 损失需要 stage-B 离线可达编辑对（`pred["edit_targets"]`），当前为空集贡献 0；
  **gain 损失在线监督两轮×两分支全部几何有效草案**（含预筛落选/下降草案，plan §7.2
  stage C 语义的在线版）：无效草案以父几何替代送 oracle 保证安全并在损失中屏蔽，
  不捏造执行分；已提交子代包含在内不重复加权。oracle 成本 64+32=96 几何/场景。
  离线缓存重标（降成本）属 stage-C 基础设施，接口已留（children_both/attempted_valid）。
- 离散选父/预筛/验收 no_grad；几何进 bank 前 detach；h0=pos_embed(stop_grad(x))。
- 阈值（margin 0.005、安全 floor/tol、编辑限幅）为计划给出的起点，须在 calibration
  清单校准，禁止在 navtest 调。

## 脚本

```bash
# 本机单卡冒烟（global 64 等价）
bash local_repro/run_baseline_single_gpu_smoke.sh     # 官方基线
bash local_repro/run_loop_single_gpu_smoke.sh         # Loop 版

# 16 卡 DLC（单节点，Lightning DDP 自 spawn，勿套 torchrun）
bash local_repro/run_baseline_16gpu_dlc.sh
bash local_repro/run_loop_16gpu_dlc.sh [agent.warmstart_path=/path/official.ckpt]

# navtest 评测（FP32、seed2、batch1，基线/loop 通用）
bash local_repro/run_navtest_eval.sh drivoR_loop_evolution /path/last.ckpt
```

DLC 启动命令（镜像与本机一致）：

```bash
bash -lc 'set -euo pipefail; export DRIVOR_PYTHON=/mnt/zhaozc_workspace/envs/drivor/bin/python; bash /mnt/zhaozc_workspace/DrivoR/local_repro/run_loop_16gpu_dlc.sh'
```

## 冒烟结果（2026-12-05，单卡 PPU 96GB）

**官方基线**（`baseline_smoke2.log`，256 场景×25 小 epoch，batch16×累积4，num_gpus=4）：
exit 0；val/score_epoch 0.20→0.489 单调上升；loss 全有限；last.ckpt 保存。

**Loop 版**（`loop_smoke10.log`，128 场景，batch4×累积16，num_gpus=16，
warm-start 自本机官方 16 卡 50epoch 训练权重 `drivor_clean_16gpu_50epoch_20261008/last.ckpt`）：
exit 0；**完整机制激活**：
- no_op_rate 0.5（半数父位提交真实编辑）、**accept_rate 0.031**（C1 通过 h2 同层验收成为二轮父）
- gain_loss 0.014（双草案在线重标监督流通）、h1/h2/h3 三出口 BCE + rank 全有限
- score 0.830 / oracle 0.963 / regret 0.133；FP32 val score_epoch 0.487
- 迁移 405 张量（+共享别名），edit/gain/深度表保持新初始化
- 回归测试 12/12 通过

调试中修复的关键点（均已落代码）：
1. 混合精度下 v0/历史/读出 fp32 与 fp16 几何混算 → 编辑管线统一 fp32、注册转回 bank dtype；
2. 控制反推必须**序贯跟踪前向速度状态**（v_next=2v_seg−v_state），否则重建误差逐段累积
   （修复前好轨迹误差 2-9m，修复后可编辑率 0.5，剩余为物理不一致轨迹，按计划 keep-only）；
3. gain 监督门用几何可执行（editable&finite&trust），去重只门提交——计划要求无变化/下降草案也训练收益头；
4. edit/gain 头输出层近零初始化（计划"小幅编辑方向"意图），避免随机大编辑超信任域、收益全负；
5. DDP 静态图：空集损失回退零保持与对应头的计算图连接；
6. dedup_tol 0.01m、branch_bias ±0.15 为校准起点（须在 calibration 清单定型，禁 navtest 调）。

**冷启动说明**：scratch 生成器轨迹物理不一致时编辑门按计划 keep-only（gain 监督随生成器
模仿学习逐步解锁）；正式实验建议 warm-start 官方权重（脚本已支持 agent.warmstart_path）。

**navtest 评测链路**（`loop_navtest_mini2.log`）：loop smoke checkpoint 经
`run_navtest_eval.sh drivoR_loop_evolution`（FP32、seed2、batch1、official navtest 缓存）
8/8 场景成功，PDMS 0.4576（冒烟模型 sanity 值，非指标结论），逐场景 CSV 落盘。

## 逐条合规审计（plan v2，2026-12-05）

审计后补齐的强制项（16/16 回归通过）：
- §4 无效几何**有限占位**进算子（geometry_valid 独立掩码，杜绝 NaN×0）
- §3 同轮跨父去重**按父位优先级**、首选重复试备选（批量化 existing 去重 + 预分配 submitted 缓冲）
- §4 保留父 h2 非有限 → C2 原样回退、标记不可繁衍、无效历史从增益头输入屏蔽
- §3 配置断言 accept_margin≥0、depth=3、width≥28
- §8 Oracle 完整性：仅全有效几何有标签场景报完整 Oracle；`subset_max`/`oracle_complete_rate` 单列
- §6 validation_run 落盘 **token 合并 merged_predictions** + 预期 token 齐全断言（修复官方原 bug：写 rank0 局部）
- §8 **预生成索引**：波表常量在模块初始化构建，前向零索引构造
- 子代有效性继承父几何有效性；新增回归：被拒 C1 保留终池、倒车 keep-only、子代 h0/父几何保护、非有限保留父回退

**§5 参数核算**：整模差 −3,384,490 = 计划 −3,384,502 + branch_bias 12（计划表未列、正文要求的分支初始方向）✓

**§8 速度实测（如实报告，未达 ≤1.10× 工程目标）**：同卡 FP32 batch1、CUDA events、
30 次（`bench_loop_vs_baseline.py`）：
- 基线 scorer-only（64 几何、4 块、64 读出）：P50 1.86ms / P95 1.92ms
- loop 在线（48 根、7 波、128 读出+两轮编辑+选取）：P50 23.9ms / P95 24.1ms，峰值 324MB
- 分解：波+库+h3 读出 3.6ms（≈1.9× 基线，与 MAC 账 ~95% + 额外读出一致）；
  **编辑轮 ~10ms/轮为主开销**——batch=1 下 Python 级离散排程 kernel-launch-bound
- 已做：grouped 六头、K/V 一次投影、预生成索引、批量化去重；
  后续路径：编辑管线 torch.compile/CUDA graphs、槽位循环向量化、大 batch 摊薄

## 小数据过拟合 + navtest 抽样验证（2026-12-05，≤1h 预算）

设置：64 个 fit 场景 × 30 epoch，warm-start 官方训练权重，global batch 64（4×16），
`agent.scheduler_args.dataset_size=64`（debug 覆盖使 lr 正常 ramp），跳过 val。
日志 `overfit64.log`；navtest 前 128 场景 FP32 逐场景评测。

**过拟合成立（打分器在学）**：
- loss 3.20→1.51（−53%），h3 BCE 0.985→0.683，模仿 1.51→0.334
- regret 0.048→0.033（ep20），train/score ~0.95 vs oracle ~0.99

**navtest128 PDMS**：
| 模型 | PDMS |
|---|---|
| 官方源权重（全量 50epoch 训练） | **0.7350** |
| loop 过拟合 64 场景 ×30ep | 0.6881 |

解读（诚实）：64 场景过拟合相对全量训练源权重**泛化下降**（任何小数据过拟合都会遗忘，
本实验未设"基线同数据过拟合"对照，不能把差值归因于 loop 机制）。且本轮
**no_op_rate 从 0.52 升到 1.00（ep10 起）**：在线-only 训练下 gain 头学到"小编辑实际增益≈0"，
梯度把编辑头推向零编辑 → 预筛全拒 → 演化机制退化为纯 48+复制池。这正是计划 stage B
（离线可达编辑对监督 L_edit）的必要性实证——没有它，编辑不会朝"更大有益编辑"演化。

**结论**：管线端到端可用、打分器目标可学；要在 navtest 上看到 loop 的正效果，需要
(a) 全量数据 16 卡正式训练（脚本已交付），(b) stage-B 编辑监督保持演化活跃。
注：官方回调只存 last/best（val 跳过时 best 不产生），中间 epoch 无 checkpoint。

**未实现（诚实披露，属研究基础设施/可选消融）**：
- §7.2 三阶段离线管线（A 冻结生成器缓存蒸馏、B 离线可达编辑对、C 策略快照回放重标）——
  当前为在线联合训练：gain 走双草案在线重标（96 几何/场景），edit 损失留 `edit_targets`
  接口（空集零）；阶段冻结开关未建
- §2 多打分器消融（双残差适配器）、§8 各受控消融实验——非默认实现要求
- §6 viz 消费脚本更新（官方仅 notebook/cosine 脚本，不消费 for_viz 键；输出键已按 64 维谱系就位）
- §8 按 token 的 val 去重统计（validation_run 合并已做；训练内 val 指标仍按场景均值）