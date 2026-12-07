# DrivoR Loop Evolution — 最终方案与工程指南

代码：本仓库（valeoai/DrivoR @ fc6e5aa 基础 + Loop Evolution）。最终配置见
`navsim/planning/script/config/common/agent/drivoR_loop_evolution.yaml`。

## 1. 最终架构（~41.6M 参数，+2% vs DrivoR；FLOPs 1.00×）

数据流：
```
4路图像(672×1148) → ① DINOv2 ViT-S+LoRA(12块,冻结) → 64场景token
                  → ② 生成器(trajectory_decoder 4块+5 traj_head,冻结) → 48条初始轨迹
                  → ③ Loop进化(1共享块×3深度,7波×宽32) → 64条进化候选
                  → ④ 终排(scorer_attention 4独立块+6分项头) → pdm_score → 选优
```

- **③ Loop 本体**：`loop_evolution.py` 的 `SharedCandidateBlock`（cross-attn+FFN，无候选 self-attn），
  单块复用 3 深度（h0→h1→h2→h3），权重共享递推。`WAVES` 常量表 7 波调度，`CandidateBank`
  存 64 槽几何+各深度隐态（非原地 scatter 保梯度）。
  - h1 选 top-8 父；编辑头(`edit_mlp` 302→128→6, n_branches=4 草案)+收益头(`gain_mlp` 144→32→4)
    预筛提交 8 条 C1；h2 同层父子验收 → 8 条 C2；池 48+8+8=64。
  - 隐态继承（`_child_h0`：子代 h0+=0.1×父隐态）+ FiLM 区间条件（抗共享块塌缩）。
- **④ 终排**：`final_scorer_official=true` → 用官方 `scorer_attention`（4 独立块含候选 self-attn）
  打进化池。**共享块做终排会掉点（LoopDrive），故终排必须独立满容量块。**
- 编辑几何：`trajectory_edit.py`（控制反推 a/κ、限幅、重积分、信任域/去重）。
- 损失：`layers/losses/loop_evolution_loss.py`（h3 BCE + h1/h2 + rank + GT编辑监督 + 双草案收益监督）。
- agent：`loop_evolution_agent.py`（warm-start 迁移 `loop_warmstart.py`、冻结生成器、逐 epoch checkpoint）。

最终开关：scorer_mode=shared, final_scorer_official=true, n_branches=4, scorer_ffn_mult=1,
film_conditioning=true, hidden_carryover=0.1, freeze_generator=true, self_imitation_weight=0,
strategy=ddp_find_unused_parameters_true, lr=1e-4。

## 2. 最终结果（公平同数据对照，navtest 未见场景）

基线=官方 DrivoR 同数据/同 warm-start/同冻结过拟合，打静态 64；loop 打进化 64。
| 数据规模 | navtest1024 | 涨 | navtest512 | 涨 |
|---|---|---|---|---|
| 768 | 0.7339 | +0.48 | 0.7759 | +1.92 |
| 3072 | 0.7402 | +1.11 | 0.7884 | +3.17 |
| 4096 | 0.7430 | +1.39 | — | — |
基线 1024=0.7291 / 512=0.7567。**增益随数据增大（scaling 有效，未被拉平）**。
训练集可过拟合（regret→0.0013）。FLOPs 1.00×、参数+2%。

## 3. 核心结论（给下一个 agent）

- Loop 价值=**数据进化**（共享块递推精化候选，产出 oracle 1.0 > 人类 GT 的更优 target），
  非 scorer 权重共享。终排需独立满容量块。
- **飞轮保泛化版**：生成器冻结（泛化锚），进化优质候选作 scorer 更优训练分布（DriveSTA S2）。
  解冻生成器做 self-imitation 会过拟合伤泛化（已验证掉点），不要做。
- 涨点杠杆：数据规模（主）+ n_branches（~4 饱和）。不堆参数。

## 4. 工程优化待办（延迟，下一个 agent 构建/修改入口）

现状：FLOPs 与 DrivoR 持平（1855G，图像骨干主导），但**全模型推理延迟 1.32×（132→174ms）**，
scorer+进化部分 15.67×（2.5→39.6ms）。延迟差距纯由**调度开销**（batch1 小矩阵 kernel 启动 +
Python 波/编辑调度），非算力。优化目标≤基线：

1. **CUDA Graphs**（最高优先）：`loop_evolution.py` 的 7 波循环 + `_edit_round` 是固定形状
   （width=32, P=8, n_branches=4），适合 graph 捕获消除 kernel 启动开销。入口
   `LoopEvolution.forward` 的 `for wave, jobs in enumerate(WAVES)` 循环；用
   `torch.cuda.CUDAGraph` 捕获静态形状前向（需固定 batch/形状，推理 batch1 满足）。
   注意 `bank.pack/write_live` 的 gather/scatter 索引已预生成（`_wave_tables`），形状静态。
2. **编辑轮融合**：`_edit_round` 已向量化（去 per-parent 循环），但 n_branches 个草案仍串行
   `for br in range(n_branches)` 生成；可把 edit_mlp 对 n 分支批量化（一次前向 [B,P,n,302]）。
3. **dedup_mask** 全池距离 [B,P*n,64,8,3] 可降精度/分块；推理期可跳过 intra-round dedup。
4. **大 batch 摊薄**：推理 batch>1 时调度开销占比下降。
5. 计时基准脚本：`local_repro/bench_loop_vs_baseline.py`（FLOPs 用 torch.utils.flop_counter，
   延迟用 CUDA events P50/P95）。修改后用它回归算力/延迟。

## 5. 运行入口

- 训练（过拟合验证）：`local_repro/run_loop_single_gpu_smoke.sh`（参数见脚本）。
- 全量 16 卡：`local_repro/run_loop_16gpu_dlc.sh`（global64=16×4，freeze_generator=false 全量训练）。
- 公平基线：`local_repro/run_baseline_overfit.sh` / `run_baseline_16gpu_dlc.sh`。
- 评测：`local_repro/run_navtest_eval.sh <agent> <ckpt>`（FP32 seed2 逐场景，official navtest 缓存）。
- 回归测试：`tests/test_loop_evolution.py`（19 项：波表 vs 顺序参考逐位一致、padding 不变、
  三出口梯度、迁移、边界、n_branches 泛化）。`python -m pytest tests/test_loop_evolution.py`。
- 数据/权重/缓存软链与复现细节：`local_repro/README.md`。