# DrivoR Loop Evolution — 要求、尝试结论与工程指南

代码：本仓库（valeoai/DrivoR @ fc6e5aa 基础 + Loop Evolution）。配置见
`navsim/planning/script/config/common/agent/drivoR_loop_evolution.yaml`。

---

## 0. 用户要求（最高优先，下一个 agent 必须遵守）

1. **成功标准**：**从零训练**的 DrivoR+Loop 必须在 navtest 上**总分高于从零 DrivoR**，
   且**困难场景大幅涨点 + 简单场景不掉点**。只比 warm-start 弱基线涨点不算数。
2. **冻结模型前部**：Loop / 数据修改 / 进化**只操作打分器与轨迹**，**不能改生成器/感知前部**。
3. **方法参考**：充分参考 LoopDrive、DriveSTA、Universal Transformer/LoopFormer 等 Loop 做法，
   **让轨迹多过几次并进化**（权重共享递归，不堆参数）。
4. **门控进化**：既然 hard 已证明能涨、平均下降是因为 easy 掉点且 **easy 数量远多于 hard**，
   就要**加一层 Loop 或一个 Router**，让**简单场景不进化（保 baseline）、困难场景进化（拿涨点）**。
5. **无标签、按场景判断、零样本**：NAVSIM 没有 easy/hard 标签，**不能只凭结果倒推难度**；
   Router/门控必须**根据具体场景的内在运行状态判断**，迁移到别的数据集也成立（零样本）。
6. **不要乱加 BCE/distill/anti-override 等辅助损失**去拼凑；要靠**架构机制**（Loop/Router/额外层）
   本身实现 hard↑ + easy 不掉。充分发挥 **Loop + RSI（递归自改进）** 优势。
7. **scaling 验证**：小样本→大样本（768→6144→全量）证明 loop 增益随数据增大而非被拉平。

---

## 1. 真基线与「虚高」纠正（重要）

- **官方 clean 全量预训练** navtest1024 = **0.7483**。
- **从零 DrivoR**（768/25ep/lr2e-4/无 warm-start/无 freeze）navtest1024 = **0.7694**。
- 早期「+2.26」是对 **warm-start 的 overfit256 弱基线（0.7291，比官方还低 1.92）**，
  且混了数据量（loop 768 vs 基线 256）→ **虚高，不能证明 loop 有效**。
- 对官方强基线，warm-start loop 净涨仅 +0.34~0.77。**公平对比必须从零同数据同轮数。**

## 2. 两条本质不同的 Loop 红利（32 组实验结论）

| 机制 | hard(183) | easy(721) | 净 | 本质 |
|---|---|---|---|---|
| **进化驱动**（LCB+冻结锚 fso=true） | +2~3.56 | **−0.27** | **+0.49** | Loop 生成改进子代，冻结 teacher 验证采纳；保 easy 最佳，hard 温和 |
| **Loop 块打分器**（从零 fso=false） | **+24** | −8.6 | −3.3 | 权重共享块对 hard root 重排泛化红利巨大，但替换 4 独立块致 easy 校准崩 |

**核心障碍（诚实）**：
- **零样本门控无法干净分离 easy/hard**：margin / S_safe / teacher 置信度 / 组件蒸馏全都因
  **teacher 边界校准不足**而此消彼长（hard↑ 必 easy↓）。
- **放大全饱和**：n_branches 4→8、编辑幅度、3 轮递归 → hard 不增反降（小数据 + 冻结生成器 + 保守验证限制）。
- Loop 块 hard +24 红利被 easy 崩塌抵消；LCB 验证进化保守只拿 +3.56。
- **正路 = scaling**：全量训练让进化头泛化更好、teacher 校准更准，hard 红利有望释放且 easy 保住。

## 3. 已实现机制（代码入口，供下一个 agent 复用）

- **冻结锚逐位保 baseline**：`drivor_model.py` `official_pdm()` 逐位复刻官方 PDM 公式
  （sigmoid().log()+log(sum)，非 logsigmoid/logsumexp）→ root 选择与 baseline 逐场景一致。
  冻结前部须含 **pos_embed**（否则嵌入漂移翻 argmax）。
- **LCB 仲裁**（`drivor_model.py` arbiter="lcb"）：`Score_LCB = teacher_pdm − λ1·relu(d_ood−1) − λ2·u_epi`，
  `d_ood`=场景内 root 离散度归一化隐空间距离（零样本尺度不变），`u_epi`=teacher-student 分歧，
  +`S_safe(child)≥S_safe(root)` 安全门。**保 easy 最佳零样本机制**。
  joint roots+children 非对称 attn_mask（roots 只看 roots）修复子代单独 self_attn 的 OOD 虚高。
- **fusion 仲裁**（fso=false 路径，`fusion_safe_thr`）：safe→teacher root，risky→Loop 块。
  （S_safe 门控仍权衡，待 Router 学习版替代。）
- **N 轮权重共享递归**：`build_waves(n_roots,parent_slots,width,n_rounds)` 通用波表
  （depth=n_rounds+1），forward/loss 已泛化 N 轮；`repair_rounds` 控制。25 测试含 N=3。
- **zero-collapse 修复**（`loop_evolution_loss.py`）：未中标分支**不再回归零**（AWR/top-1 masked
  +beneficial 分支监督）——这是 n_branches 放大失效的根因之一。
- **oracle 门控 easy 蒸馏**（`distill_easy_thr`）：只在 oracle>thr 的 easy root 拉 student 向 teacher。
  （组件 MSE 保不住 argmax 排序，效果有限。）
- **Router 门控进化**（`router_enabled`，`router_head` 读 pooled h1 roots+ego→route{0,1,2}）：
  easy→route0 只 roots 保 baseline，hard→route2 进化。oracle-gain 监督，推理按场景内在判断。
- **fso=false teacher 支持**：`loop_evolution_agent.py` 为 fso=false 构建独立 official 架构 teacher
  并从 warm-start 加载 scorer_attention。

## 4. 当前实验与下一步

- **Fusion Router 过拟合确认（关键）**：胜任度输入版（fusion_router3）训练 fusion_acc=1.0，
  但 navtest 零样本 easy **−19.01**（hard +21.16）→ **learned Router 过拟合 768 训练场景**，
  记住「训练场景→选哪个打分器」，未见场景乱路由 easy→Loop → easy 崩。
  **这正是用户警告的零样本泛化失败**。Loop 块 hard +21 红利真实，但 learned Router 无法零样本保 easy。
- **内在门控（LCB）零样本保 easy（−0.27）但 hard 温和（+3.56）**，捕获不到 Loop 块 root 重排红利。
- **正路 = scaling**：768 调试必然过拟合；**全量 navtrain（~85k）16 卡 DLC 从零对比**让 Router
  见过足够多场景 → 不过拟合 → 零样本泛化。这是验证「hard 大涨 + easy 零样本不掉」的唯一正路。
- **参数量**：生产配置 DrivoR 40.79M → Loop+FusionRouter 41.66M（**+0.871M, +2.13%**，用户认可）。
  增量=loop_evolution 0.854M + fusion_router 0.017M；骨干/生成器/DrivoR 打分器不变。
- **DLC 提交**：`local_repro/run_scratch_16gpu_dlc.sh <agent>`（从零全量，global64=16×4）。
  dlc CLI 需 AccessKey（凭证不可由 agent 读取），**须用户提交或授权**。命名遵循 VLA-HUST 规范。
- **下一步**：① 用户提交全量 16 卡 DLC 从零 DrivoR vs Loop+FusionRouter；
  ② 若全量 Router 仍过拟合 → 回退 LCB 内在门控（零样本保 easy）+ 更强进化拿 hard；
  ③ 可选 SharedCandidateBlock 与打分器块真权重共享（增量降到 ~0.9%）。

## 5. 工程优化待办（延迟）

FLOPs 与 DrivoR 持平（1855G，图像骨干主导），全模型推理延迟 1.32×（调度开销，非算力）。
1. **CUDA Graphs**（最高优先）：`LoopEvolution.forward` 波循环固定形状，适合 graph 捕获。
2. **编辑轮融合**：`_edit_round` n_branches 草案批量化（一次前向 [B,P,n,302]）。
3. **dedup_mask** 降精度/分块；推理跳过 intra-round dedup。
4. 计时基准：`local_repro/bench_loop_vs_baseline.py`（FLOPs+P50/P95 延迟）。

## 6. 运行入口

- 从零公平对比：`local_repro/run_scratch.sh <drivoR|drivoR_loop_evolution>`（无 warm-start/无 freeze，
  SCENES/EPOCHS/LR 环境变量）；全量 16 卡 `run_scratch_16gpu_dlc.sh`。
- warm-start 训练：`local_repro/run_loop_single_gpu_smoke.sh`；全量 `run_loop_16gpu_dlc.sh`。
- 评测：`local_repro/run_navtest_eval.sh <agent> <ckpt>`（FP32 seed2 逐场景，official navtest 缓存）。
- 难度分桶分析：`local_repro/analyze_difficulty.py <baseline.csv> <cand.csv>`（hard<0.5/medium/easy>0.8）。
- 从零对比评测：`local_repro/eval_scratch_compare.sh`。
- 回归测试：`tests/test_loop_evolution.py`（25 项：波表 vs 顺序参考、padding 不变、三出口梯度、
  迁移、N=3 多轮、Router、LCB）。`python -m pytest tests/test_loop_evolution.py`。
- 数据/权重/缓存软链：`local_repro/README.md`。