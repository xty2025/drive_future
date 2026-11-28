# A28 半量消融：Register 的 RoPE 从 0 开始

新版本：`a28_register_rope_reset`。独立基于 A28 半量配置，设置 `future_register.rope_mode=separate`。

| 项目 | A28 原配置 | 新版本 |
|---|---|---|
| token 顺序 | `[A8,R32]` | `[A8,R32]` |
| Action RoPE | `0～7` | `0～7` |
| Register RoPE | `8～39` | `0～31` |
| 第 f 帧、第 q 个 Register | `8+4f+q` | `4f+q` |
| 帧 / slot embedding | 输入投影后相加 | 相同 |
| Self-Attention | R读A，A不读R | 相同，仍为一次完整40-token attention |
| 当前 ViT / 未来 teacher | DINOv3-L QV LoRA / EMA | 相同 |
| Scorer | 轨迹＋预测register融合；两者detach | 相同 |

Q/K先按原方式投影和RMSNorm，再分别对A、R两段从0开始旋转，重新拼回后计算同一个带mask的attention；V、cross-attention和参数形状不变。该配置是Register连续编号0～31，同帧四个Register仍用四个不同位置。

所有旧配置默认 `rope_mode=continuous`，沿用原有编号。新模式没有增加参数或持久化buffer，旧state_dict保持兼容；测试新实验时应使用同名新配置恢复位置规则。

训练保持半量42,555场景、64个proposal、8机×8卡、global batch64、seed2、25轮。GT为human＋有效diverse8，轨迹loss为`L1(H)+0.5 L1(D8)`，未来loss仍是对应proposal的X→v MSE，Scorer loss不变。继续训练当前ViT的LoRA并使用EMA未来teacher。

训练并自动进行 FP32 navtest：

```bash
cd /cpfs29jb/data/zhaozc/project/drive_future
bash DrivoR/scripts/training/run_drivor_half_a28_register_rope_reset_train_eval.sh
```

只训练：

```bash
bash DrivoR/scripts/training/run_drivor_half_a28_register_rope_reset_training.sh
```

单独测试：

```bash
bash DrivoR/scripts/evaluation/run_drivor_half_ablation_evaluation.sh \
  a28_register_rope_reset /absolute/path/to/last.ckpt
```

输出分别在 `DrivoR/exp/navtrain_half_ablations/ke/training_drivoR_half_a28_register_rope_reset/<RunID>` 和 `eval_navtest_drivoR_half_a28_register_rope_reset/<RunID>`。

[模型配置](../navsim/planning/script/config/common/agent/drivoR_half_a28_register_rope_reset.yaml) · [训练配置](../navsim/planning/script/config/training/half_a28_register_rope_reset.yaml) · [验证记录](../exp/navtrain_half_ablations/validation_register_rope_reset_20261026/validation.json)。

同权重、同输入且保留单向mask时，R位置重置不会给Action打开新的前向读取通路；R读取A的相对相位改变，R输出和融合Scorer的排序可以改变。训练时未来loss仍会更新共享DiT。这里只做局部行为与梯度验证，NAVSIM成绩需训练和测试后确认。

本地验证：29项检查通过；另用64个候选、256维hidden、24×128注意力通道的两层GPU模型完成前向/反向。固定权重下Action输出最大差0，Register输出最大差0.0422304；梯度均有限，帧/slot embedding继续收到梯度。此数值来自随机小模型，不是NAVSIM测试分数。

已续接到 `dlc1aatxjf950vw7` 当前共享ViT实验的训练和FP32测试之后：[续接与输出记录](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_half_ablations/chain_register_rope_reset_20261026_151128/README.md)。
