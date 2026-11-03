# Sidney pi05 方形面包抓取实验交接报告

**交接日期：** 2026-10-18  
**项目目录：** `/home/catlab/RoboTwin`  
**当前状态：** 新 base model 的 LoRA 微调已完成；仿真评测与一轮关节位置稳定性诊断已完成。评测成功率为 3/5，尚未在真实机械臂上测试。

## 1. 实验目标与结论

目标是以 `~/pi05_models` 中的 Sidney pi05 模型为 base，在 RoboTwin 方形面包抓取示教数据上微调，再评估抓取表现和机械臂控制稳定性。

本轮得到的模型能完成部分抓取，但表现尚不稳定：

- 方形面包放入篮子评测：**3/5 成功（60%）**，成功种子为 0、2、3，失败种子为 1、4。
- 两个失败 episode 都到达任务步数上限，面包没有成功放入篮子。
- 单独对 seed 0 的一轮诊断成功，共执行 229 个动作端点。这一轮只用于关节跟踪诊断，**不纳入 3/5 成功率**。
- 关节命令存在较大的越界预测和跨查询跳变；单轮 seed 0 中实际模拟关节位置跟踪误差较小。由于失败种子没有采集相同的实测关节位置遥测，暂时不能断言失败由机械臂跟踪不稳造成。
- 目前只有仿真结果，没有真实机械臂测试。

## 2. 模型、数据与训练

### Base model

- 本地模型：`/home/catlab/pi05_models/official-e49e2ab6c11f-camera-map-v1`
- Revision：`e49e2ab6c11f07511573b67261bd129e88d0a416`
- 模型权重 SHA256：`9a5381c3260fc58fdb4b90d17b93f9090bcbfbcd8e0287f9bf2acea2477a2bc3`

### 数据集

- 路径：`/home/catlab/robotwin-vla-miniloop/data/lerobot/RoboTwin-bread-demo-clean-local50-aloha_agilex-joint`
- 转换后的数据共 50 个 demo、11,962 帧。
- 本次筛选出 **22 个方形面包 episode**：1、2、5、9、10、15、16、17、18、19、24、27、30、32、33、36、40、41、43、44、47、49，共 5,069 帧。
- 数据目标资产为 `075_bread/base1/base5`，动作标签为绝对关节目标。
- 微调使用的是以上可用的 22 个方形面包 demo。之前提到的另一份 50 条方形面包示教数据本轮未找到，因此没有使用。

### 训练配置与产物

配置文件：[`configs/sidney_pi05_bread_square_finetune.yaml`](../../../configs/sidney_pi05_bread_square_finetune.yaml)

训练脚本：[`scripts/finetune_sidney_pi05.py`](../../../scripts/finetune_sidney_pi05.py)

核心设置：LoRA rank 8、alpha 16、dropout 0；micro batch 1、梯度累积 8（有效 batch 8）；学习率峰值 2.5e-6、warmup 50 步，cosine 衰减到 2.5e-7；总计 5,216 个 micro steps，对应 652 次优化器更新。

训练命令：

```bash
cd /home/catlab/RoboTwin
TORCHDYNAMO_DISABLE=1 CUDA_VISIBLE_DEVICES=7 \
/home/catlab/RoboTwin/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python \
scripts/finetune_sidney_pi05.py \
  --config_path configs/sidney_pi05_bread_square_finetune.yaml
```

最终输出目录：

```text
/home/catlab/RoboTwin/outputs/sidney_pi05_bread_square_lora_652
```

Checkpoint 目录为 `checkpoints/000800`、`001600`、`002400`、`003200`、`004000`、`004800`、`005216`；`last` 指向 `005216`。Adapter 文件：

```text
outputs/sidney_pi05_bread_square_lora_652/checkpoints/005216/pretrained_model/adapter_model.safetensors
```

该 checkpoint 保存的是 LoRA adapter，推理时需要同时加载上述 base model。实验清单 `experiment_manifest.json` 记录了 base revision 和权重 SHA；检查确认 normalizer 与 base 一致，adapter 目录含 LoRA 权重。

## 3. 评测设置与结果

任务为 `place_square_bread_basket`，任务配置为 `square_bread_eval`，使用 5 个种子（0–4），每次策略查询返回 25 个动作。提示词固定为训练中使用的：

```text
Pick up the bread on the table and place it in the basket.
```

结果目录：

```text
eval_result/place_square_bread_basket/Pi_05/square_bread_eval/sidney_pi05_bread_square_lora_652-step5216/2026-10-18_08-31-21_402658/
```

其中 `_result.txt` 记录成功率 0.6；该目录保存 episode0–4 的评测视频。视频复核与结果一致：seed 0、2、3 成功，seed 1、4 失败。失败视频中面包未成功放进篮子，且 episode 到达 1000 步上限。

另有 seed 0 的单 episode 诊断结果，成功并在 229 步完成。它是独立运行，不能与五种子评测合并计算成功率。

## 4. 复现评测

本轮为适配 LeRobot/PEFT adapter 与 RoboTwin websocket 推理，新增评测桥接脚本：

[`scripts/serve_sidney_pi05_lerobot.py`](../../../scripts/serve_sidney_pi05_lerobot.py)

它在服务进程内加载 base 与 adapter，接收 RoboTwin 相机和状态输入，使用训练提示词并返回动作序列。Pi_05 原有模型文件没有改动。评测配置和参数暂存于 `/tmp/sidney_square_deploy.yml`、`/tmp/sidney_square_eval_args.txt)，临时文件可能已被清理或覆盖。

启动服务（端口 18083，模型 GPU 7）：

```bash
cd /home/catlab/RoboTwin
TORCHDYNAMO_DISABLE=1 HF_HUB_OFFLINE=1 \
/home/catlab/RoboTwin/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python -u \
scripts/serve_sidney_pi05_lerobot.py \
  --config /tmp/sidney_square_deploy.yml --gpu 7
```

另一个终端运行评测（物理 GPU 4）：

```bash
bash -c 'set -euo pipefail
export CUDA_VISIBLE_DEVICES=4
source /home/catlab/miniconda3/etc/profile.d/conda.sh
conda activate RoboTwin
export EVAL_ENV_TYPE=sim
export ROBOTWIN_EVAL_ARGS_FILE=/tmp/sidney_square_eval_args.txt
exec bash /home/catlab/RoboTwin/XPolicyLab/utils/setup_env_client.sh \
  /home/catlab/RoboTwin/XPolicyLab/utils /tmp/sidney_square_deploy.yml \
  RoboTwin 18083 RoboTwin place_square_bread_basket aloha_agilex Pi_05 \
  ckpt_name=sidney_pi05_bread_square_lora_652-step5216,action_type=joint \
  /home/catlab/RoboTwin -1 4 127.0.0.1 ws'
```

**GPU 注意事项：** 曾遇到仿真进程在 GPU 0 上 OOM。评测器的 `--device_id 4` 没有在 cuRobo 导入前限制 CUDA 可见设备，因此需在启动评测器的 shell 中设置 `CUDA_VISIBLE_DEVICES=4`。推理服务使用 GPU 7。评测结束后本轮服务和仿真进程已关闭，端口 18083 已释放。

## 5. 稳定性测量及其边界

报告文件：

- [稳定性摘要 JSON](simulation_stability_summary.json)
- [稳定性分析 Markdown](simulation_stability_report.md)
- `stability.jsonl`：五 episode 批次的策略查询记录（109 次）。
- `measured_qpos_endpoints.jsonl`：独立 seed 0 诊断运行的模拟关节位置端点遥测（229 条）。

### 策略输出与命令变化

五 episode 批次中，109 次策略查询均产生有限数值动作，没有 websocket 故障。推理延迟中位数 0.352 秒，P95 为 0.429 秒，最大 0.438 秒。

- 每次查询的首个机械臂关节目标与策略输入状态之差：中位数 0.275 rad，P95 2.552 rad，最大 6.071 rad；20/109 次超过 1 rad，29/109 次超过 0.5 rad。
- 单个已执行 25 步动作块内，相邻命令关节目标变化的最大值：中位数 0.054 rad，P95 0.190 rad，最大 0.279 rad；5 个动作块超过 0.2 rad。
- 多个预测维度超出方形面包示教数据的范围。例如左臂关节 1 的训练范围约为 [-0.99, 0] rad，而预测最小值约为 -7.16 rad；右臂关节 3 的训练范围约为 [0, 2.59] rad，而预测最大值约为 5.12 rad。模型预测 50 步，但评测只执行每次输出的前 25 步，所以预测极值包含未执行的尾部，不能据此认定这些尾部命令都实际送入仿真。

### 实际模拟关节位置跟踪

seed 0 的独立成功诊断中，记录了每个计划动作端点的模拟关节位置：

- 目标与实际端点位置残差：中位数 0.00505 rad、P95 0.00654 rad、最大 0.0386 rad。
- 连续动作端点之间实际关节位置变化：中位数 0.01557 rad、P95 0.09814 rad、最大 0.44207 rad。

这些数据来自 TOPP 规划后的动作端点，时间间隔并不固定，也不是每个仿真物理步的速度或加速度测量。它只能说明这一个成功 seed 中端点跟踪较好。RoboTwin 的策略观测 `get_left_arm_jointState()` 读取的是驱动目标值（drive target），不是实测 qpos；因此上文 6.071 rad 的偏差是策略观测状态与目标命令的偏差，不能称为实际机械臂位移。失败 seed 尚无相同 qpos 遥测。

## 6. 本轮代码变更

- 新增 `scripts/finetune_sidney_pi05.py`：训练入口及适配 Sidney pi05/LeRobot LoRA 微调所需的兼容处理。
- 新增 `configs/sidney_pi05_bread_square_finetune.yaml`：本轮训练配置。
- 新增 `scripts/serve_sidney_pi05_lerobot.py`：加载 base + PEFT adapter，并向 RoboTwin websocket 提供推理服务的桥接入口。
- 修改 `scripts/eval_policy_xpolicylab.py`：设置 `ROBOTWIN_QPOS_TRACE_FILE` 时记录模拟实际 qpos 与动作目标端点，供关节跟踪诊断使用。
- 原有 `XPolicyLab/policy/Pi_05/model.py` 未为本轮评测修改。
- 两个新增/修改的 Python 入口已通过 `py_compile` 语法检查。
- 训练及推理环境使用 `/home/catlab/RoboTwin/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python`（Python 3.11.17）。训练曾使用 Transformers 4.53.2 的临时 overlay：`/tmp/robotwin-pi05-transformers-4.53.2-overlay`；PaliGemma tokenizer 使用本地缓存。运行环境依赖如有变化，应先确认版本与模型可离线加载。

## 7. 后续建议

1. 对 seed 1、4 重跑带 `ROBOTWIN_QPOS_TRACE_FILE` 的评测，判断失败过程中命令目标与实际 qpos 是否持续偏离。
2. 固定相同种子与 checkpoint，比较原始输出和经过关节范围约束、动作变化限幅后的输出；逐 episode 保存视频和遥测，避免仅看汇总成功率。
3. 检查失败轨迹中的抓取接触、夹爪闭合时机和篮子放置阶段，再决定是否需要收集失败阶段的修正示教并继续微调。
4. 若需报告稳健成功率，应增加评测种子数；当前 5 个 episode 只提供初步估计，不能代表充分的泛化评估。
5. 所有结果均为仿真结果。接入真实机械臂前应先完成硬件关节范围、速度限制和急停策略核验，并逐步低速测试。

## 8. 主要产物索引

| 内容 | 路径 |
|---|---|
| 最终模型与训练日志 | `outputs/sidney_pi05_bread_square_lora_652/` |
| 最终 adapter | `outputs/sidney_pi05_bread_square_lora_652/checkpoints/005216/pretrained_model/adapter_model.safetensors` |
| 实验清单 | `outputs/sidney_pi05_bread_square_lora_652/experiment_manifest.json` |
| 本轮评测视频和成功率 | `eval_result/place_square_bread_basket/Pi_05/square_bread_eval/sidney_pi05_bread_square_lora_652-step5216/2026-10-18_08-31-21_402658/` |
| 稳定性摘要 | `outputs/sidney_pi05_bread_square_lora_652/reports/simulation_stability_summary.json` |
| 稳定性说明 | `outputs/sidney_pi05_bread_square_lora_652/reports/simulation_stability_report.md` |
| qpos 端点遥测 | `outputs/sidney_pi05_bread_square_lora_652/reports/measured_qpos_endpoints.jsonl` |
| 交接报告 | `outputs/sidney_pi05_bread_square_lora_652/reports/handoff.md` |
