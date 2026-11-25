# DiT 共用训练与评测加速（2026-10-29）

实现覆盖原 Action-DiT、S/B/L 尺寸、原生 Wan2.2/Wan2.1、带/不带 register 的版本，以及 MoT。维度、层数、head 数、token 顺序和 RoPE 模式仍由原配置决定。`run_training.py` 与 `run_training_full.py` 共用这套运行逻辑。

64 个 proposal、原 GT/轨迹 loss/register loss、EMA 更新频率、10 步 Euler、每轮 FP32 val、全部 epoch checkpoint 和最终 FP32 navtest 保持原设置。**val 仍同时计算最终选中轨迹与全部 64 条候选的分数，best/mean/lost/hit-rate 诊断全部保留。**

## 已启用的优化

| 优化 | 默认行为 / 开关 | 作用范围 |
|---|---|---|
| 验证不读取训练用的未来 RGB | Joint 规划验证只构造原 DrivoR targets；Stage1 future-only 仍保留完整未来 targets | Action/Register、Query/Register 及其衍生 agent；raw/cache-only 数据路径都支持 |
| 增大未来教师 batch | DINO teacher 的 `agent.config.future_register.teacher_batch_size=32`；不足时按实际帧数 | EMA、共享/冻结 DINO、register/patch 目标；VAE 目标保留原 batch 4 |
| 缓存 human 未来 RGB | `agent.config.future_register.human_image_cache_root=auto`；可设 `null` 禁用 | 缓存 resize 后的 uint8 RGB，逐帧复用，避免重复读/解码/resize 大图；不缓存 EMA 特征 |
| 缓存推理视觉 K/V | `agent.config.action_dit.inference_kv_cache=true` | 每次采样中，每层 K/V 计算一次供 10 步复用；原 Action-DiT、joint DiT、MoT 都支持 |
| 减少梯度重算 | S/B/L 随机 DiT 配置默认 `gradient_checkpointing=false`；通用覆盖为 `runtime.dit_gradient_checkpointing` | `null` 沿用模型设置；`false/true` 统一关闭/开启所有 DiT 模块，包括 MoT 两个专家；视觉骨干的独立重算设置不变 |

原 Action256、原1024预训练、Wan/MoT 等其他配置保留各自原有的梯度重算默认值，也可用同一个 runtime 开关覆盖。L 的完整模型短测占用约 15.7 GiB；更大的 Wan/MoT 应按整网显存决定是否关闭重算，其他优化不依赖关闭重算。

## 两种缓存不同

**视觉 K/V 是 GPU 显存里的临时 Tensor，不落盘。** 每层使用自己的 K/V 投影；MoT 两个专家也各自准备。缓存只活在一次采样调用中，不存到模型属性里，不跨 batch、场景或 optimizer step 复用。训练前向不使用这个 no-grad 缓存，因此视觉与 DiT 的梯度链路保持原样。L 的 FP32 短测额外占用约 0.55 GiB。

**human RGB 是数据磁盘缓存。** 默认目录为 `DrivoR/exp/human_future_rgb_cache/`，也可设置 `DRIVOR_HUMAN_FUTURE_CACHE_DIR`。目录按数据源、resize 分辨率和原始图片路径划分；每张图保存 uint8 CHW `.npy`，不增加 JPEG 压缩，缓存命中与原 resize 结果逐像素一致。临时文件完成后原子替换，支持多个 DataLoader worker 同时填充。不做 SHA/文件哈希扫描。第一次读取会建缓存，之后复用；EMA teacher 每步仍用当前 EMA 权重重新编码 RGB。

新增 DiT 可实现 `prepare_inference_context(scene, ego)` 和 `forward(..., inference_context=None)` 接口；无该接口时采样器沿用原路径。只有不随去噪时刻改变的条件 K/V 才能缓存，self-attention 与 action/register 的动态 Q/K/V 始终重新计算。

## 本地短测

同生产 PyTorch 2.7.1、A100 80GB，64 proposals、当前 3024 个视觉 patches。以下是分项测量，不是 64 卡端到端训练承诺，也不是 NAVSIM 性能指标。

| 项目 | 原设置 | 优化后 | 实测范围 |
|---|---:|---:|---|
| 完整 L 模型计算：DINO/EMA/DiT/Scorer、反向、AdamW/EMA | 0.781 秒 | 0.595 秒 | 耗时降低约 24%；合成输入及评分监督，不含 DataLoader、真实 Oracle、多机通信；显存 9.55→15.72 GiB |
| L DiT 前向＋反向＋AdamW | 0.259 秒 | 0.155 秒 | 关闭块重算；显存 6.72→12.86 GiB；所检查前向输出相同，梯度有浮点累加级差异 |
| DINO-L 编码 72 张未来帧 | 0.385 秒（batch 4） | 0.299 秒（batch 32） | 同输入、预训练权重的目标特征最大差异为 0 |
| L DiT 的 FP32 十步采样 | 1.820 秒 | 1.636 秒 | 包含首次准备 K/V 的开销，最终 action/register 最大差异为 0 |
| 真实 NAVSIM 场景的 8 张 human 未来图读取/resize | 0.243 秒 | 0.010 秒（缓存命中） | 仅图像环节、一个真实场景，RGB 逐像素一致；首次填充约 0.505 秒 |

旧模型、单向 mask、位置编码、MoT、原 checkpoint、全量入口和每轮验证进行了定向回归；新增测试覆盖 K/V 每层只投影一次、不同 batch 重建缓存、训练梯度保留、MoT 两路重算开关、Stage1 targets 保留、RGB 无损缓存及 val 的全部 64 条评分诊断。

完整证据：[短测目录](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/l_speed_options_20261029_180740)。未重启当前 DLC 训练；运行中的 Python 要恢复启动后才会加载新实现。后续新启动的评测进程会读取新代码。

## 启动

原 S/B/L 脚本可直接使用，新进程自动读取更新后的共用实现与默认配置。新实验应使用新的 RunID；在同一 RunID 续训时应先停止旧训练，再加载完整 checkpoint。

```bash
cd /cpfs29jb/data/zhaozc/project/drive_future

# L，含训练后 FP32 navtest
bash DrivoR/scripts/training/run_drivor_half_a28_dit1024_24l_random_train_eval.sh

# S / B
bash DrivoR/scripts/training/run_drivor_half_a28_dit384_12l_random_train_eval.sh
bash DrivoR/scripts/training/run_drivor_half_a28_dit768_12l_random_train_eval.sh

# 其他 DiT 使用同一开关，例如原 Action256 的 A28
bash DrivoR/scripts/training/run_drivor_half_a28_train_eval.sh \
  runtime.dit_gradient_checkpointing=false

# Wan / MoT 可保留重算，仍使用其他共用优化
bash DrivoR/scripts/training/run_drivor_half_a28_mot_train_eval.sh \
  runtime.dit_gradient_checkpointing=true
```

恢复原性能设置作对照可追加以下参数；验证中的全部 64 条评分一直保留：

```bash
runtime.dit_gradient_checkpointing=true \
agent.config.action_dit.inference_kv_cache=false \
agent.config.future_register.teacher_batch_size=4 \
agent.config.future_register.human_image_cache_root=null
```

需要观测真实多机瓶颈时，原脚本可追加 `runtime.performance_diagnostics.enabled=true`，每 25 步记录各 rank 的 data-wait/forward/loss-oracle/backward/optimizer 时间。无需改变模型或监督设置。

## Method17完整训练结果（2026-10-30 22:42）

同为42,555场景、25轮、16,625步和FP32 navtest，历史改动17为93.7520，本次加速384×384重跑为**93.5220**，差**-0.2300**点。该结果不能表述为完整训练后的性能完全不变；一次seed的差值也不足以判定稳定损失。局部缓存数值一致与完整优化过程得到相同最终权重，是不同层面的验证。

同加速设置下，576×336未来帧为93.2542，较384×384低0.2678点。配置、分项与比较边界见[Method17结果表](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/method17_half_ablations/ke/EXPERIMENT_RESULTS_SUMMARY.md)。

2026-10-31补充核查：已训练权重下，真实未来RGB的teacher batch4/32特征与固定噪声的十步K/V缓存输出均逐位一致。完整L DiT在**相同checkpointing设置下重复反向**也出现约0.2%～0.32%的部分BF16梯度差异，与开关重算的差异同量级；不能将差异直接归咎于关闭重算。最后10轮val均值仅差-0.0034点，独立navtest入口另存在未固定场景噪声的问题；尚不能证明加速稳定降低最终性能。[详细诊断与原始证据](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/method17_speed_accuracy_20261031_001004/README.md)。
