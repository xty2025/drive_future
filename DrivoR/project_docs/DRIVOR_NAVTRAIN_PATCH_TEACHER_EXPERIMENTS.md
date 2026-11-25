# 全量navtrain：七组预训练Patch教师实验

2026-11-01已将七组实验分别安排到七个既有DLC续接：第4–7组已启动，第1–3组等待原实验训练与测试完成后自动启动。[DLC映射、激活记录与核验](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/exp/navtrain_patch_teacher/chain_20261101_204422/README.md)。

这七组以当前随机初始化原Action-DiT的DINO patch×4实验为共同基础，训练集为完整navtrain的 **85,109个场景**，独立val为 **18,179个场景**。默认25轮、8节点×8卡、每卡batch1、33,250个优化器更新。Action-DiT保持hidden256、30层、24 heads×128、FFN1024，随机初始化；关闭DiT RoPE，Action使用可学习PE，未来token使用原有时间与槽位embedding。

| 编号／启动参数 | 当前帧骨干 | 未来帧教师 | 未来教师更新 |
|---|---|---|---|
| 1／`dinov2_ema` | DINOv2 ViT-L/14，reg4版 | 同一DINOv2的EMA | 有效Q/V权重的EMA，decay=0.999 |
| 2／`dinov2_frozen` | DINOv3 ViT-L/16 | DINOv2 ViT-L/14，reg4版 | 完全冻结 |
| 3／`sam3_frozen` | DINOv3 ViT-L/16 | 官方SAM3图像骨干，32层、1024维、patch14 | 完全冻结 |
| 4／`sam1_frozen` | DINOv3 ViT-L/16 | 官方SAM1 ViT-L，24层、1024维、patch16 | 完全冻结 |
| 5／`vjepa2_frozen` | DINOv3 ViT-L/16 | 官方V-JEPA 2 ViT-L | 完全冻结 |
| 6／`vjepa21_frozen` | DINOv3 ViT-L/16 | 官方V-JEPA 2.1 ViT-L/384 | 完全冻结 |
| 7／`dinov3_frozen` | DINOv3 ViT-L/16 | 独立的官方DINOv3 ViT-L/16 | 完全冻结，不进行EMA更新 |

已按照用户确认把原SAM2组替换为SAM1 ViT-L。官方SAM2 Large在配置中使用Hiera，阶段深度`[2,6,36,4]`，不是普通ViT-L；官方SAM3发布版也不是24层ViT-L，因此第3组完整保留其32层结构。两者都已核对官方GitHub代码，未自行截断层数。

所有当前帧骨干均训练原来的Q/V LoRA rank32与下游投影，其预训练基座冻结。第一组未来EMA跟踪`W_base + B@A`，不独立平均LoRA的A、B矩阵。其余六组的未来教师无LoRA、无可训练参数、无EMA更新，始终处于eval模式。

第7组直接对照当前正在运行的`navtrain_random_pe_dino_patch4`：当前帧DINOv3及其LoRA、原Action-DiT随机初始化、训练数据和loss全部沿用，仅把未来DINOv3 EMA改为独立的冻结预训练DINOv3。视觉部分只更新当前帧LoRA；Action-DiT和Scorer仍照常训练。测试验证：冻结教师与EMA教师在初始化时给出相同patch目标，修改当前帧LoRA并调用更新后，只有EMA教师改变，冻结教师保持不变。

**未来输入与目标契约**

未来输入统一为缓存中的 **384×384 uint8 RGB**，8个时间位置对应+0.5、+1.0、…、+4.0秒。每帧读取教师的原生patch特征，执行`adaptive_avg_pool2d(..., (2,2))`，按左上、右上、左下、右下的顺序输出4个token。七组目标统一为`[B,K,8,4,1024]`，每条候选的未来段为32个token。只编码有效未来帧，Teacher batch为32，分块后立即池化，不保留大尺寸patch网格。

| 教师 | 384输入产生的原生空间网格 | 读出位置 |
|---|---|---|
| DINOv2 ViT-L/14 | 27×27 | 最终归一化patch，排除CLS与4个原生register |
| SAM3 | 27×27 | 官方图像trunk最后一层，特征金字塔和分割头之前 |
| SAM1 ViT-L/16 | 24×24 | 最后一层Transformer，256维neck之前 |
| DINOv3 ViT-L/16 | 24×24 | 最终归一化patch，排除CLS和原生register |
| V-JEPA 2／2.1 | 24×24 | 原生最后一层归一化patch，预测器之前 |

Patch14不能整除384。这两组保持384图像输入，使用原生无padding卷积产生27×27完整patch；右侧、底部各6像素不形成完整patch，未把图像改成378、392或SAM默认的1008/1024。27×27到2×2使用PyTorch的标准adaptive-average规则，中间行／列会参与相邻池化区域。第一组当前图像仍为1152×672，DINOv2原生网格为48×82；其他组当前DINOv3为42×72。

DINOv2保留预训练的37×37绝对位置表，在当前帧和未来帧各自的网格上插值，避免先插到当前分辨率、再二次插到未来分辨率。SAM1仅插值位置表；相对位置使用官方适配逻辑。SAM3保留官方absolute-position tiling，并按27×27网格用官方函数生成global-attention RoPE，24×24局部窗口的RoPE保持原约定。

V-JEPA 2的官方图像适配是把**同一张图像复制成一个tubelet**；本实验对每个未来时间位置独立执行，不把相邻两个未来帧合并。V-JEPA 2.1使用原生单图像stem和image modality embedding。各组均保持8个未来时间位置，未加入跨未来帧的视频注意力。

输入归一化遵循各自官方模型：DINOv2、DINOv3、SAM1、V-JEPA采用ImageNet mean/std；SAM3采用mean/std均为0.5。目标保留教师原生特征尺度，未增加可学习的目标投影或额外归一化，因此各教师的future loss绝对大小不能直接横比。

**其余训练与测试设置**

- 轨迹监督保持human物理坐标X-L1＋0.5×Diverse8 L1，未来监督覆盖human与有效D8配对帧，未来loss仍为原vMSE。
- Scorer保持原有预测未来融合；部署时只使用预测的未来token，不执行未来教师，也不读取未来GT。
- 使用BF16训练、fused AdamW；关闭DiT梯度重算，启用推理Scene K/V缓存。当前视觉骨干继续使用原梯度重算设置。
- 训练启动seed=2，各rank沿用原训练随机数策略；每轮val为FP32。训练后的独立navtest强制 **base seed=2、FP32、逐场景固定随机数**，与GPU rank无关。中途val沿用现有策略，不等同于逐场景固定seed的navtest。
- 冻结教师的独立权重构造不推进初始化Action/Register头所用的CPU随机数状态。

**预训练权重**

权重均已在本地实际加载。SAM只使用官方发布模型的图像编码器；未使用下游任务微调权重，未加载提示编码器、分割头或文本编码器。

| 模型 | 本地文件（相对DrivoR目录） | 来源与加载核验 |
|---|---|---|
| DINOv2 | `weights/dinov2/vitl14_reg4/dinov2_vitl14_reg4_pretrain.pth` | 官方LVD142M发布文件；344个源tensor，仅忽略不参与图像推理的mask token，原生转换后343个tensor严格加载 |
| DINOv3 | `weights/dinov3/vitl16/model.safetensors` | 已缓存的官方ModelScope格式预训练权重；415个源tensor全部消费，转换后368个原生state tensor严格加载 |
| SAM1 | `weights/sam1/vitl/sam_vit_l_0b3195.pth` | 官方SAM ViT-L；345个image_encoder tensor严格加载，随后移除未用于原生patch读出的neck |
| SAM3 | `weights/sam3/official/sam3.pt` | ModelScope `facebook/sam3`，420个图像trunk tensor严格加载 |
| V-JEPA 2 | `weights/vjepa2/vitl/target_encoder.safetensors` | 已缓存的官方`vitl.pt`中的target_encoder，292个tensor严格加载 |
| V-JEPA 2.1 | `weights/vjepa2_1/vitl/ema_encoder.safetensors` | 官方`vjepa2_1_vitl_dist_vitG_384.pt`中的ema_encoder，302个tensor严格加载；这是官方蒸馏预训练ViT-L |

SAM3文件大小为3,450,062,241字节，下载后的SHA-256与ModelScope和官方Hugging Face公开文件元数据一致：`9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e`。下载来源与其余权重校验信息保存在对应权重目录的JSON记录中。

可通过`DRIVOR_DINOV2_VITL_WEIGHTS`、`DRIVOR_DINOV3_VITL_WEIGHTS`、`DRIVOR_SAM1_VITL_WEIGHTS`、`DRIVOR_SAM3_WEIGHTS`、`DRIVOR_VJEPA2_VITL_WEIGHTS`、`DRIVOR_VJEPA2_1_VITL_WEIGHTS`覆盖本地路径。训练和测试构造器只读本地文件，不会临时联网下载或在缺少权重时退回随机教师。

**七条训练后自动测试命令**

每组单独使用8节点×8张GPU的DLC，各节点执行该组的同一条命令，由平台提供rank和master地址。重跑时更换`DRIVOR_RUN_ID`。

```bash
# 1. 当前与未来均为DINOv2；未来EMA
DRIVOR_RUN_ID=navtrain_patch_teacher_dinov2_ema_seed2_run1 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_navtrain_patch_teacher_train_eval.sh 1

# 2. 当前DINOv3；未来冻结DINOv2
DRIVOR_RUN_ID=navtrain_patch_teacher_dinov2_frozen_seed2_run1 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_navtrain_patch_teacher_train_eval.sh 2

# 3. 当前DINOv3；未来冻结SAM3官方图像骨干
DRIVOR_RUN_ID=navtrain_patch_teacher_sam3_frozen_seed2_run1 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_navtrain_patch_teacher_train_eval.sh 3

# 4. 当前DINOv3；未来冻结SAM1 ViT-L
DRIVOR_RUN_ID=navtrain_patch_teacher_sam1_frozen_seed2_run1 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_navtrain_patch_teacher_train_eval.sh 4

# 5. 当前DINOv3；未来冻结V-JEPA 2 ViT-L
DRIVOR_RUN_ID=navtrain_patch_teacher_vjepa2_frozen_seed2_run1 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_navtrain_patch_teacher_train_eval.sh 5

# 6. 当前DINOv3；未来冻结V-JEPA 2.1 ViT-L
DRIVOR_RUN_ID=navtrain_patch_teacher_vjepa21_frozen_seed2_run1 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_navtrain_patch_teacher_train_eval.sh 6

# 7. 当前DINOv3继续训练LoRA；未来DINOv3完全冻结，不进行EMA更新
DRIVOR_RUN_ID=navtrain_patch_teacher_dinov3_frozen_seed2_run1 bash /cpfs29jb/data/zhaozc/project/drive_future/DrivoR/scripts/training/run_drivor_navtrain_patch_teacher_train_eval.sh 7
```

编号也可以换成首表中的参数名。只训练时使用同目录的`run_drivor_navtrain_patch_teacher_training.sh`；单独测试时使用`scripts/evaluation/run_drivor_navtrain_patch_teacher_evaluation.sh <编号> <checkpoint>`，该入口同样强制seed=2、FP32。加`--cfg job --resolve`只解析配置。

模型配置为`navsim/planning/script/config/common/agent/drivoR_navtrain_patch_teacher_<参数名>.yaml`；训练配置为`navsim/planning/script/config/training/navtrain_patch_teacher_<参数名>.yaml`。输出默认位于`DrivoR/exp/navtrain_patch_teacher/ke/`，可用`DRIVOR_NAVTRAIN_PATCH_TEACHER_OUTPUT_ROOT`覆盖。

**验证与官方代码**

195项相关检查通过；七组实际训练／测试入口共14次配置解析通过。七组均用真实预训练权重完成完整生产尺寸的单卡前向、反向、fused AdamW更新、EMA／冻结状态检查，以及不调用未来教师的FP32推理。未来输出均为`[1,64,8,4,1024]`，Teacher batch=32；单卡训练峰值allocated约18.35～19.63 GiB。PyTorch 2.7.1下双卡NCCL对SAM3所需复数buffer的DDP兼容性检查通过。

这些GPU检查使用合成输入，仅验证代码、权重、形状与梯度，不产生NAVSIM性能结论，也不代表七组64卡完整训练已经启动。

- [验证目录](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/future_patch_teacher_setup_20261101)
- [完整尺寸GPU验证](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/future_patch_teacher_setup_20261101/gpu_smoke.json)
- [14次入口配置解析](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/future_patch_teacher_setup_20261101/launcher_validation.json)
- [官方源码版本记录](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/future_patch_teacher_setup_20261101/source_revisions.json)
- [SAM3官方模型构造](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/third_party/sam3/sam3/model_builder.py:77)
- [SAM1官方ViT-L构造](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/third_party/segment_anything/segment_anything/build_sam.py:26)
- [SAM2官方Hiera-L配置，仅用于架构核对](/cpfs29jb/data/zhaozc/project/drive_future/DrivoR/third_party/sam2/sam2/configs/sam2/sam2_hiera_l.yaml:1)
