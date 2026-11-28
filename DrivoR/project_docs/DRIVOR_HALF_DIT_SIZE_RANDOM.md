# A28 半量：按 ViT-S / ViT-B / ViT-L 维度配置的随机 DiT

三版都独立继承原 A28，生成轨迹和未来 register 的 DiT 从随机初始化开始。视觉仍为预训练 DINOv3 ViT-L＋可训练 Q/V LoRA，未来目标仍使用 EMA；Scorer 和 GT/loss 沿用 A28。

| 规模 | 实验名 | 层数 | hidden | heads | head dim | Q/K/V各自宽度 | QKV合计宽度 | FFN | 联合DiT参数量 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ViT-S维度 | `a28_dit384_12l_random` | 12 | 384 | 6 | 64 | 384 | 1152 | 1536 | **30,552,835（30.55M）** |
| ViT-B维度 | `a28_dit768_12l_random` | 12 | 768 | 12 | 64 | 768 | 2304 | 3072 | **119,792,131（119.79M）** |
| ViT-L维度 | `a28_dit1024_24l_random` | 24 | 1024 | 16 | 64 | 1024 | 3072 | 4096 | **413,522,947（413.52M）** |

这里的“QKV合计3072”指L版的Q、K、V各1024维。实现中三者使用独立的Linear，与合并成一个3072维QKV投影的参数量一致。

这些参数量是 **Action/Register联合DiT**，包含scene/ego适配、时间MLP、输入输出层、帧/slot embedding；视觉编码器、EMA teacher和Scorer另计。每层保留`Self-Attention → Cross-Attention → FFN`，因此不会等于普通ViT编码器的参数量。

L版参数拆分：

| 部分 | 参数量 |
|---|---:|
| 24个完整block | 403,267,584 |
| 其中24层Cross-Attention | 100,810,752 |
| 原Action-DiT本体（含时间、scene/ego适配和轨迹I/O） | 411,411,459 |
| Register输入/输出层及帧/slot embedding | 2,111,488 |
| 联合DiT合计 | **413,522,947** |

约307M接近常规ViT-L只含Self-Attention和FFN的量级；当前结构保留独立视觉Cross-Attention，所以L版实际约413.52M。

共同设置：

- `action_dit.pretrained_path=null`，DiT不加载Action-DiT或Wan权重；采用现有模块的默认随机初始化。生成器的全部DiT参数参与训练。
- 当前图像是单前视672×1152，DINOv3-L输出3024个256维场景特征，经新建的`256→hidden`适配后用于各层Cross-Attention；ego也从256维适配到对应hidden。
- 64个proposal，每个包含8个Action和32个Register token。Register输出仍为32×1024，Scorer宽度仍256，预测轨迹和register进入Scorer前detach。
- 连续RoPE：A为0～7，R为8～39；保留原帧/slot embedding、单向mask（R读A，A不读R）、time＋ego的adaLN。三组未叠加RoPE重置或冻结ViT的其他消融。
- 半量42,555个train场景、原18,179个独立val场景；8机×8卡、每卡batch1、梯度累积1、global batch64、seed2、25轮。每轮保存权重并FP32 val，结束自动FP32 navtest。
- 轨迹监督保留`L1(H)+0.5×L1(D8)`，未来保留H＋有效D8对应的register X→v MSE，Scorer loss不变；各GT独立nearest匹配，允许多个GT选中同一proposal。

训练并自动测试，每条命令对应一个独立实验：

```bash
cd /cpfs29jb/data/zhaozc/project/drive_future

# ViT-S维度：12层，384维，6×64 heads，FFN1536
bash DrivoR/scripts/training/run_drivor_half_a28_dit384_12l_random_train_eval.sh

# ViT-B维度：12层，768维，12×64 heads，FFN3072
bash DrivoR/scripts/training/run_drivor_half_a28_dit768_12l_random_train_eval.sh

# ViT-L维度：24层，1024维，16×64 heads，FFN4096
bash DrivoR/scripts/training/run_drivor_half_a28_dit1024_24l_random_train_eval.sh
```

只训练时把`_train_eval.sh`换成`_training.sh`。单独FP32测试：

```bash
bash DrivoR/scripts/evaluation/run_drivor_half_ablation_evaluation.sh \
  a28_dit384_12l_random /absolute/path/to/last.ckpt
```

B/L版替换第一个参数为相应实验名。输出分别位于：

```text
DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_<variant>/<RunID>
DrivoR/exp/navtrain_half_ablations/ke/eval_navtest_drivoR_half_<variant>/<RunID>
```

| 规模 | 模型配置 | 训练配置 |
|---|---|---|
| S | [agent](../navsim/planning/script/config/common/agent/drivoR_half_a28_dit384_12l_random.yaml) | [training](../navsim/planning/script/config/training/half_a28_dit384_12l_random.yaml) |
| B | [agent](../navsim/planning/script/config/common/agent/drivoR_half_a28_dit768_12l_random.yaml) | [training](../navsim/planning/script/config/training/half_a28_dit768_12l_random.yaml) |
| L | [agent](../navsim/planning/script/config/common/agent/drivoR_half_a28_dit1024_24l_random.yaml) | [training](../navsim/planning/script/config/training/half_a28_dit1024_24l_random.yaml) |

验证包括15项配置/启动路由/FP32评测/小模型联合前后向与checkpoint恢复检查；三个实际尺寸的DiT均在本地GPU完成64个proposal、3024个场景K/V token的BF16前向、反向和一步AdamW更新，梯度有限，输出shape正确，且没有加载DiT预训练权重。GPU步骤输入为合成特征，不能当作NAVSIM成绩或整网训练吞吐。

[验证与参数量记录](../exp/navtrain_half_ablations/validation_dit_sizes_random_20261027/validation.json)。
