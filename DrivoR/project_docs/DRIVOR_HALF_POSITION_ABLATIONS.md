# A28 半量：四组 DiT 位置编码实验

四组均使用42,555个训练场景、原18,179个独立val场景，入口为`run_training.py`。改动17、18、20独立继承L尺寸随机DiT（改动14），改动19继承原A28；位置实验之间不叠加。

| 改动 | DiT基线与初始化 | Self-Attention序列 | Action RoPE | Register RoPE | 输入的可学习PE |
|---|---|---|---|---|---|
| 17：L尺寸，Register RoPE重置 | 1024维、24层、16×64 heads、FFN4096；随机初始化 | [A8,R32] | 0～7 | **0～31** | R保留帧＋槽位embedding；A不新增PE |
| 18：L尺寸，Register前置、两段RoPE重置 | 同改动14，随机初始化 | **[R32,A8]** | **0～7** | **0～31** | R保留帧＋槽位embedding；A不新增PE |
| 19：原A28，可学习PE、关闭RoPE | 256维、30层、24×128 heads、FFN1024；沿用原FastWAM Action256预训练 | [A8,R32] | **关闭** | **关闭** | A新增独立8个embedding；R保留自己的帧＋槽位embedding |
| 20：L尺寸，可学习PE、关闭RoPE | 同改动14，随机初始化 | [A8,R32] | **关闭** | **关闭** | A新增独立8个embedding；R保留自己的帧＋槽位embedding |

原A28的DiT预训练路径仍为`/cpfs29jb/data/zhaozc/project/FastWam_re/checkpoints/ActionDiT_linear_interp_Wan22_alphascale_256hdim_1024ffn_3outdim.pt`。三组L尺寸配置的`action_dit.pretrained_path=null`。

## 注意力与PE

四组都用同一份基于token角色的mask，行是query、列是key：

| query / key | Action | Register |
|---|---|---|
| Action | 全部可见 | 不可见 |
| Register | 全部可见 | 全部可见 |

每个proposal内部8个Action互相可读，32个Register互相可读，不使用时间因果遮挡。不同proposal的Self-Attention互不相通，64个proposal展开成`B×64`组。Cross-Attention仍只读当前前视DINO特征，不在Action/Register之间建立额外通路。

改动17/18的`rope_mode=separate`按两段分别旋转Q/K，再进行同一次masked attention。A的位置是0～7，R的位置是0～31；这里**没有**把同帧4个R改为共享一个RoPE位置。改动18虽然把R放在前面，mask仍按角色构造，所以R可以读后面的A，A不能读前面的R。

改动19/20使用`rope_mode=none`、`action_pe=learned`：

```text
Action输入[f]       = Linear(noisy_action[f]) + action_position_embedding[f]
Register输入[f,s]   = Linear(noisy_register[f,s])
                      + future_time_embedding[f] + register_slot_embedding[s]
```

- `action_position_embedding`为可训练的`[8,D]`，按`Normal(0,0.02)`初始化；D在改动19/20中分别为256/1024。这张表在64个proposal间共享。
- R继续使用独立的`[8,D]`帧表与`[4,D]`槽位表，和Action的PE不共享参数。PE在输入投影后只加一次。
- 所有DiT block的Self-Attention均跳过Q/K的RoPE；Q/K归一化、V、Cross-Attention、FFN照旧。
- 去噪`t`的sinusoidal embedding＋MLP、与ego相加后的adaLN继续使用。它们是去噪条件，不是上述token位置PE。
- 当前DINOv3的二维RoPE照旧；关闭的只是联合DiT内Action/Register的RoPE。

改动17与18在同权重、同输入时是token排列的等价变换：A和R各自的位置相位相同，mask也同步排列。浮点运算的累加顺序可能带来差异，不能把两个启动入口理解为两种不同的信息流。已用同权重的前后向检查验证这一点，仍按要求保留两个独立实验。

## 沿用的A28流程

视觉仍为当前单前视672×1152，DINOv3-L＋QV LoRA，3024原生patch供DiT和Scorer使用；未来目标仍为EMA DINOv3每帧4个register、8帧共32×1024。每场景64条proposal，训练一次联合forward，推理仍为原10步Euler。

轨迹监督为`human L1 + 0.5 × mean_valid(diverse8 L1 coverage)`；未来仍按每条GT匹配的proposal索引监督对应register，使用原X→v MSE和sigma下界。GT匹配、loss权重、噪声/t采样、轨迹归一化不变。融合Scorer继续接收detach后的轨迹和register，当前视觉/ego仍正常回传。

默认8机×8卡、每卡batch1、累积1、总batch64、seed2、25 epochs。每epoch保存权重并FP32 val，训练结束自动FP32 navtest。输出仍在`DrivoR/exp/navtrain_half_ablations/ke/`各自的训练和测试目录。

| 改动 | 联合DiT参数量 | 新增Action PE参数 |
|---|---:|---:|
| 17 | 413,522,947 | 0 |
| 18 | 413,522,947 | 0 |
| 19 | 206,567,939 | 2,048 |
| 20 | 413,531,139 | 8,192 |

## 训练并自动FP32测试

每条命令对应一个独立实验：

```bash
cd /cpfs29jb/data/zhaozc/project/drive_future

# 17：L尺寸，Action在前；Register RoPE从0开始
bash DrivoR/scripts/training/run_drivor_half_a28_dit1024_24l_random_register_rope_reset_train_eval.sh

# 18：L尺寸，Register在前；Action/Register的RoPE各自从0开始
bash DrivoR/scripts/training/run_drivor_half_a28_dit1024_24l_random_register_first_rope_reset_train_eval.sh

# 19：原A28 DiT，独立可学习PE；Action/Register都关闭RoPE
bash DrivoR/scripts/training/run_drivor_half_a28_learned_pe_no_rope_train_eval.sh

# 20：L尺寸DiT，独立可学习PE；Action/Register都关闭RoPE
bash DrivoR/scripts/training/run_drivor_half_a28_dit1024_24l_random_learned_pe_no_rope_train_eval.sh
```

只训练时用各自的`_training.sh`。单独测试仍使用通用入口：

```bash
bash DrivoR/scripts/evaluation/run_drivor_half_ablation_evaluation.sh \
  a28_learned_pe_no_rope /absolute/path/to/last.ckpt
```

其他三版替换第一个参数为相应variant；测试会加载训练保存的PE参数。原有配置默认不开启Action PE，state-dict键保持兼容。

| 改动 | agent配置 | training配置 |
|---|---|---|
| 17 | [agent](../navsim/planning/script/config/common/agent/drivoR_half_a28_dit1024_24l_random_register_rope_reset.yaml) | [training](../navsim/planning/script/config/training/half_a28_dit1024_24l_random_register_rope_reset.yaml) |
| 18 | [agent](../navsim/planning/script/config/common/agent/drivoR_half_a28_dit1024_24l_random_register_first_rope_reset.yaml) | [training](../navsim/planning/script/config/training/half_a28_dit1024_24l_random_register_first_rope_reset.yaml) |
| 19 | [agent](../navsim/planning/script/config/common/agent/drivoR_half_a28_learned_pe_no_rope.yaml) | [training](../navsim/planning/script/config/training/half_a28_learned_pe_no_rope.yaml) |
| 20 | [agent](../navsim/planning/script/config/common/agent/drivoR_half_a28_dit1024_24l_random_learned_pe_no_rope.yaml) | [training](../navsim/planning/script/config/training/half_a28_dit1024_24l_random_learned_pe_no_rope.yaml) |

实现：[联合DiT](../navsim/agents/drivoR_action_dit_register/dit.py)、[模型配置接入](../navsim/agents/drivoR_action_dit_register/model.py)。

## 验证

37项针对性检查通过，覆盖配置相对父版本仅修改位置选项、半量训练和FP32测试入口、Scorer detach、checkpoint恢复、PE梯度、跨proposal隔离、各分支内部互相可读、R→A前向信息被阻断，以及旧RoPE配置兼容性。

四组实际尺寸DiT均在本地GPU完成64个proposal、3024个场景K/V的BF16前向、反向和一步AdamW。Action输出对Register输入的训练梯度恰为0；在同一计算模式下将Register输入扰动100倍，Action输出差值也为0。原A28版本实际加载指定Action256预训练权重，三组L尺寸不加载DiT权重；新增PE参与更新。

smoke使用合成特征，验证记录不代表整网吞吐或NAVSIM分数。本地使用Python3.12／PyTorch2.9.1作为验证环境，生产环境不变。[完整验证记录](../exp/navtrain_half_ablations/validation_position_ablations_20261027/validation.json)。
