# 改动17半量：未来patch池化目标消融

两组均基于加速后的改动17，使用42,555个训练场景、L规格随机DiT。未来帧保持基线的 **384×384**，本次只替换未来监督特征；此前576×336的草稿已调整。

| 版本 | 未来编码器和读出 | 每帧目标 | 每条proposal的目标 | 续接DLC |
|---|---|---|---|---|
| DINO patch4 | EMA DINOv3 ViT-L的 `x_norm_patchtokens`，24×24网格平均池化到2×2 | 4×1024 | 8帧×4＝32个1024维token | `dlcqj93bfsea2kzc` |
| VAE patch4 | 冻结Wan2.2 VAE，每帧独立编码为48×1×24×24，再平均池化到2×2 | 4×48 | 8帧×4＝32个48维token | `dlcsbo8i3ld3ajoc` |

DINO目标取原生patch特征，排除CLS和storage/register tokens。2×2按行展开，对应左上、右上、左下、右下。VAE使用预训练权重，编码器永久冻结；每张未来图作为长度1的视频独立送入，不压缩8个未来时刻。

当前图仍为1152×672的前视图，用DINOv3-L及LoRA提取3024个视觉patch K/V。DiT保持1024宽、24层、16×64 heads、FFN4096，随机初始化；`[Action8, Future32]`，两段RoPE分别从0开始，未来token读Action，Action不读未来token。

human＋最多8条有效D8轨迹继续使用物理坐标 `human L1 + 0.5 × D8 L1 coverage`。每个GT独立匹配最近proposal，使用同一proposal的32个未来token对齐对应视频；未来loss沿用X-prediction转v MSE、sigma下界0.1、有效GT平均。64组加噪输入仍以原human轨迹与human未来特征为锚点。

预测未来token继续进入融合Scorer，轨迹和未来token输入均detach。VAE版本按48维目标自动调整未来token输入/输出投影和Scorer压缩层，保留原融合方式。训练一次DiT前向，推理10步Euler。

## 配置与命令

| 版本 | Agent配置 | 训练配置 |
|---|---|---|
| DINO | [drivoR_half_method17_dino_patch4.yaml](../navsim/planning/script/config/common/agent/drivoR_half_method17_dino_patch4.yaml) | [half_method17_dino_patch4.yaml](../navsim/planning/script/config/training/half_method17_dino_patch4.yaml) |
| VAE | [drivoR_half_method17_vae_patch4.yaml](../navsim/planning/script/config/common/agent/drivoR_half_method17_vae_patch4.yaml) | [half_method17_vae_patch4.yaml](../navsim/planning/script/config/training/half_method17_vae_patch4.yaml) |

```bash
cd /cpfs29jb/data/zhaozc/project/drive_future

# DINOv3 patch → 2×2
bash DrivoR/scripts/training/run_drivor_half_method17_dino_patch4_train_eval.sh

# Wan2.2 VAE latent → 2×2
bash DrivoR/scripts/training/run_drivor_half_method17_vae_patch4_train_eval.sh
```

默认8机×8卡、总batch64、25轮，每轮保存权重和FP32 val，保留64候选评分诊断，结束后自动FP32 navtest。DINO teacher batch为32；VAE batch为4。两组均复用 `DrivoR/exp/world4scorer_data/frames_diverse8` 的384×384 RGB缓存。

输出位于 `DrivoR/exp/method17_half_ablations/ke/`，实验名分别为 `training_drivoR_half_method17_dino_patch4` / `training_drivoR_half_method17_vae_patch4`，测试目录使用对应的 `eval_navtest_drivoR_half_*` 名称。

## 续接与验证

DINO版接在 `dlcqj93bfsea2kzc` 当前改动17加速baseline之后；VAE版接在 `dlcsbo8i3ld3ajoc` 当前S尺寸实验之后。两组都等前序训练和FP32 navtest全部完成后再启动，使用新的RunID，按L尺寸随机初始化。

两份配置和六个训练/联跑/测试入口检查通过。一个真实场景的human＋8条D8未来帧完成384×384读取、时刻和缓存复读检查；两组均以完整L规格、64候选完成一次前向、反向、优化器更新及10步FP32无GT推理。输出分别为 `[1,64,8,4,1024]`、`[1,64,8,4,48]`，Scorer梯度截断通过。当前图与评分标签使用合成输入，该smoke不产生NAVSIM成绩。

[本次续接记录](../exp/method17_half_ablations/chain_patch4_20261030_154923/README.md) · [配置检查](../exp/method17_half_ablations/chain_patch4_20261030_154923/validation/config_validation.json) · [模型smoke](../exp/method17_half_ablations/chain_patch4_20261030_154923/validation/smoke_patch_targets.json)
