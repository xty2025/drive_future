# 固定seed=2，复测全部99组实验

范围已确认：**主表60组＋原半量24组＋改动17半量13组＋改动17全量2组，共99组**。不包括40次第16～20轮补测。每个实验仍使用原记录的最终/指定checkpoint，不重新训练或按测试分数挑权重。

## 固定种子的方式

独立`run_pdm_score_multi_gpu.py`默认`seed=2`。模型初始化、DataLoader设定固定种子；每个场景在模型预测前按`(2 + int(token,16)) % 2**64`设置独立随机序列。没有使用Python hash、SHA或文件哈希。

同场景的64组action噪声和register噪声可重复，分配到哪个GPU、处理顺序及DataLoader batch划分不影响这组随机输入。64个proposal内部仍使用不同噪声，不是复制同一个噪声64次。场景结束后恢复外部RNG状态，只操作当前进程使用的那张CUDA卡。输出保存`seed_protocol.json`记录协议、seed和精度。

本次改动只作用于独立navtest的predict入口；训练和每epoch val沿用原随机策略。以后新启动的正常navtest也默认固定seed=2。固定随机输入不承诺不同GPU硬件的所有浮点结果逐位一致。

## 4个DLC启动命令

**本次已复用4个现有DLC，每个8节点、每节点8张GPU，并挂好自动续接。** 不需要新建任务或逐节点执行。映射如下：

| 脚本 | 现有DLC | 补测组数 |
|---|---|---:|
| DLC 1脚本 | `dlc16mhamjyg8qtw` | 24 |
| DLC 2脚本 | `dlcsbo8i3ld3ajoc` | 27 |
| DLC 3脚本 | `dlcslntvvurid4mv` | 24 |
| DLC 4脚本 | `dlc1aktix72nfi39` | 24 |

每个任务完成当前训练和FP32测试后自动开始补测，补测后保留24小时。[实际续接核验](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_workspace_26585/chain_seed2_retest_20261031_130340/README.md)。

工作目录：`/cpfs29jb/data/zhaozc/project/drive_future`。四个任务分别填写：

```bash
# DLC 1
bash DrivoR/scripts/evaluation/run_drivor_seed2_retest_dlc1.sh

# DLC 2
bash DrivoR/scripts/evaluation/run_drivor_seed2_retest_dlc2.sh

# DLC 3
bash DrivoR/scripts/evaluation/run_drivor_seed2_retest_dlc3.sh

# DLC 4
bash DrivoR/scripts/evaluation/run_drivor_seed2_retest_dlc4.sh
```

总计32台机器、256张卡。**每台机器同一时间只运行一组实验，使用本机8张卡**；完成后顺序执行下一组。99组分配为29个节点各3组、3个节点各4组。当前四份清单分别24、27、24、24组；完整节点分配见[99组清单与32节点分配](../exp/seed2_retest/seed2_20261031_121442/EXPERIMENTS.md)。

原来“32节点、每节点2组”的容量只有64组。此处按确认后的99组安排3～4组，不遗漏实验。首次生成清单时91组已有完整原测试、8组仍在训练或等待续接。未完成组安排在后面，最多等待72小时，待原训练及首次navtest完成后读取其实际评测配置和最终checkpoint；不会拿尚未完成训练的中间`last.ckpt`冒充最终权重。

## 输出与复跑

每组结果写在自己的原评测RunID目录下：

```text
<原eval目录>/<原RunID>/seed2_20261031_121442/
  input_config/config.yaml
  code/hydra/config.yaml
  launch.log
  seed_protocol.json
  retest_status.json
  <时间戳>.csv
  predictions/
```

旧CSV、权重和训练日志保留。新的配置复制该实验实际使用的评测快照，保留Agent、模型和PDM评分参数；统一FP32、单机8卡、每卡batch1、seed2、本机32个CPU评分进程。旧快照中不参与navtest的巨大synthetic训练tokens/log_names列表置空，真实navtest过滤列表完整保留。

重复运行同一清单时，只有新目录中存在正确seed协议、FP32且12,146场景全部有效的完整CSV，才跳过该组。某组失败会记录日志并继续该节点的后续组，最终任务返回失败状态。完成自己的分配后，各节点等待同DLC的其余节点，避免主节点提前退出导致其他评测被结束。

沿用保留容器的要求，**同DLC的8个节点全部完成后保留24小时**。保留控制文件位于本批目录`job1..job4/<DLC ID>/retention_control.json`；需要直接结束时，启动前设`DRIVOR_RETEST_RETAIN_SECONDS=0`。

## 备用的新建任务JSON与提交方式（本次不使用）

四份JSON沿用已有可运行任务的镜像、数据挂载、quota和8节点×8卡资源规格，workspace显式为**26585**：

- [DLC 1任务配置](../exp/seed2_retest/seed2_20261031_121442/dlc1.job.json)
- [DLC 2任务配置](../exp/seed2_retest/seed2_20261031_121442/dlc2.job.json)
- [DLC 3任务配置](../exp/seed2_retest/seed2_20261031_121442/dlc3.job.json)
- [DLC 4任务配置](../exp/seed2_retest/seed2_20261031_121442/dlc4.job.json)

本次已挂到上述4个既有任务，无需执行下面的提交命令。以下仅保留为以后新建任务的参考，会实际创建4个新任务：

```bash
cd /cpfs29jb/data/zhaozc/project/drive_future
export PATH="/etc/dsw/runtime/export_bin:$PATH"
export ALIBABA_CLOUD_CREDENTIALS_URI="http://localhost:7002/api/v1/credentials/0"

for part in 1 2 3 4; do
  dlc submit pytorchjob -r cn-wulanchabu \
    -e pai-dlc.cn-wulanchabu.aliyuncs.com \
    --workspace_id 26585 --resource_id quota60vk066mkcw \
    --job_file "DrivoR/exp/seed2_retest/seed2_20261031_121442/dlc${part}.job.json"
done
```

2026-10-31已将4份脚本按用户指定顺序续接到既有任务；没有提交新的DLC。32节点核验通过，见[续接记录](/cpfs29jb/data/zhaozc/project/drive_future/artifacts/dlc_workspace_26585/chain_seed2_retest_20261031_130340/README.md)。

## 验证与比较口径

固定噪声及原rank-seed共9项检查、分配/配置裁剪/结果复用5项检查通过；双卡smoke验证同场景在不同GPU分配、不同顺序与batch划分下输出一致，外部CUDA RNG被恢复。91组可用原配置逐一核对Agent参数和checkpoint路径，8组等待原实验完成；6组代表性Hydra配置完成解析检查。smoke使用小型随机输出Agent，不是NAVSIM性能评测。

部分历史结果使用BF16，新结果统一FP32。因此这些历史行同时改变了精度和噪声协议；比较差值时不能全部归因于seed。原本FP32的改动17两版可以在相同场景噪声下直接重新比较。

[固定99组manifest](../exp/seed2_retest/seed2_20261031_121442/all99.json) · [验证目录](../exp/seed2_retest/seed2_20261031_121442/validation/)。
