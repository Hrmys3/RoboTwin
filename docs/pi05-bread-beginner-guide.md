# 从零理解并跑通 RoboTwin PI0.5 面包项目

> 更新：2026-10-19。面向没有机器学习基础、但能使用 Linux 终端的读者。本指南针对**当前这台机器已有的代码、数据、模型和环境**；复制到另一台机器时，应先逐项确认路径、GPU、依赖版本和模型文件。文中的训练与仿真命令供动手时执行，编写本指南时没有启动新训练或评测。

## 读完后你会做什么

1. 看懂 RoboTwin、示教数据、PI0.5 模型、checkpoint 和评测各自负责什么。
2. 用现有 Sidney 基座和旧 50 条示教检查环境，找到已经训练好的权重与报告。
3. 在本地仿真中评测一个**已有** checkpoint，读出完整任务成功率、每种面包放置率和机械臂遥测。
4. 需要继续微调时，复制配置、设定新实验目录、训练、筛选 checkpoint，并用独立场景验证收益。

**当前状态先记住：** 最新的全品类续训 LoRA 已保存到 `006400`，但截至本指南撰写时尚无该 checkpoint 的仿真成功率。以前的 2/10 和 0/10 都是其**方形专项父模型**的评测，不能写成新模型结果。更完整的历史见项目根目录的 `phase-summary-1018.md`。

---

## 1. 先建立一张脑内地图

### 1.1 这个项目在做什么

目标是让双臂机器人看到桌上的面包后，把面包放进篮子。仿真器负责生成桌面、面包、相机图像和机械臂运动；策略模型接收图像、关节状态和文字任务，预测接下来的一段动作；评测器执行动作并判断任务是否完成。

```mermaid
flowchart LR
  A[专家示教 HDF5] --> B[转换为 LeRobot 数据集]
  B --> C[训练 PI0.5 的 LoRA]
  D[Sidney 原始基座] --> C
  C --> E[LoRA checkpoint]
  D --> F[推理服务]
  E --> F
  G[RoboTwin 仿真场景] -->|三路 RGB、14 维状态、任务文字| F
  F -->|14 维动作序列| G
  G --> H[视频、成功率、关节遥测]
```

任务的完整成功包含把目标面包放进篮子，并满足夹爪等结束条件。**抓起来、放进篮子、完整任务成功是三个不同事件。**

### 1.2 零基础术语表

| 词 | 在本项目中的意思 |
| --- | --- |
| episode / 一条示教 | 一个场景从开始到结束的完整过程。旧数据有 50 条，每条帧数不同。 |
| frame / 帧 | 一个时刻的观测及动作。旧 50 条合计 11,962 帧。 |
| observation / 观测 | 头部、左腕、右腕三路 RGB 图像，加 14 维机器人关节状态和任务文字。 |
| action / 动作 | 左臂 6 个关节、左夹爪、右臂 6 个关节、右夹爪，合计 14 个数。Sidney 路线使用**绝对关节目标**。 |
| chunk / 动作块 | 模型一次预测连续 50 个动作，张量形状是 `[50, 14]`。仿真可只执行前 25 个再询问模型，也可执行 50 个；这会改变行为。 |
| base model / 基座 | 已预训练的大模型。本地 Sidney 基座在 `~/pi05_models/official-e49e2ab6c11f-camera-map-v1`。 |
| LoRA | 只训练少量附加参数的微调方法。LoRA 文件通常只有几 MB，推理仍需基座。 |
| checkpoint | 训练某个时刻保存的模型状态。这里的 `001600` 是 1,600 个 micro step，不是 1,600 次参数更新。 |
| micro step / 优化器更新 | 本地 Sidney 每累计 8 个 micro step 才更新一次参数。因此 `006400` = 800 次更新。 |
| loss | 模型在训练样本上的误差指标。下降表示更贴近示教，**不保证**仿真成功率提升。 |
| seed / 随机种子 | 固定场景或模型采样随机性的编号。两版模型比较时，场景、指令和模型采样规则要一致。 |
| 成功率 | `成功 episode 数 ÷ 完成评测的 episode 数`。例如 3/5 = 60%，但 5 场太少，不能代表稳定泛化。 |

直观理解训练：给模型看一帧示教，模型预测未来 50 步，和专家的动作比较，计算 loss，再用梯度调整 LoRA 参数。这个过程重复多次。验证需要让模型**自己闭环控制**仿真机器人，因为在真实执行中小误差会改变下一帧图像。

### 1.3 为什么有两种 PI0.5

本项目先跑过 **OpenPI/JAX** 旧 baseline，后来接入 **Sidney/LeRobot/PyTorch** 基座。二者都叫 PI0.5，但模型文件布局、训练入口、归一化及推理处理不同。

| 路线 | 主要用途 | 权重/报告位置 |
| --- | --- | --- |
| OpenPI/JAX 旧路线 | 最初的 `pi05-bread50-baseline` 和约 2,000+1,000 步试验 | `/home/catlab/robotwin-vla-miniloop/checkpoints/` 和 `reports/` |
| Sidney/LeRobot 路线 | 当前需要继续筛选和优化的基座、方形 LoRA、全品类 LoRA | `/home/catlab/pi05_models/` 与 `/home/catlab/RoboTwin/outputs/` |

下文的主操作流程使用 **Sidney 路线**。不要把 OpenPI/JAX checkpoint 放到 Sidney 的 `model_path`，也不要把 OpenPI 的归一化统计覆盖 Sidney 的前后处理文件。

---

## 2. 认识目录和“可用资产”

先打开终端，定义两个只影响当前终端的变量：

```bash
cd /home/catlab/RoboTwin
RW=/home/catlab/RoboTwin
POLICY_PY="$RW/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python"
SIM_PY=/home/catlab/miniconda3/envs/RoboTwin/bin/python
```

后续命令默认当前目录是 `/home/catlab/RoboTwin`。常用位置：

| 位置 | 内容 |
| --- | --- |
| `envs/place_bread_basket.py` | 原始面包任务，抽样 `075_bread/base0,1,3,5,6`。 |
| `envs/place_square_bread_basket.py` | 本地诊断任务，只抽样 `base1,base5`。 |
| `env_cfg/task_config/bread_miniloop_eval.yml` | 本地 25 步桥接评测所用仿真配置。 |
| `data/demo_clean/place_bread_basket/aloha_agilex/data/` | RoboTwin 原始 HDF5 示教。 |
| `/home/catlab/robotwin-vla-miniloop/data/lerobot/RoboTwin-bread-demo-clean-local50-aloha_agilex-joint/` | 已转换的旧 50 条 LeRobot 数据。 |
| `/home/catlab/pi05_models/official-e49e2ab6c11f-camera-map-v1/` | Sidney 原始基座、配置、前后处理及归一化。 |
| `scripts/finetune_sidney_pi05.py` | 从 Sidney 原始基座微调的本地入口。 |
| `scripts/continue_sidney_pi05_bread_all.py` | 从方形 LoRA 热启动，在旧 50 条上续训的入口。 |
| `scripts/serve_sidney_pi05_lerobot.py` | 把 LeRobot 模型接到 RoboTwin WebSocket 评测器。 |
| `scripts/run_sidney_bread_eval.sh` | 一次启动推理服务与仿真、保存遥测并汇总的脚本。 |
| `outputs/` | 本地 Sidney checkpoint、实验清单和稳定性报告。 |
| `eval_result/` | 仿真任务 `_result.txt` 和 episode 视频。 |

先看文件是否存在，以下命令都只读取：

```bash
test -x "$POLICY_PY" && echo '模型 Python 存在'
test -x "$SIM_PY" && echo '仿真 Python 存在'
test -f /home/catlab/pi05_models/official-e49e2ab6c11f-camera-map-v1/model.safetensors && echo 'Sidney 基座存在'
test -f outputs/sidney_pi05_bread_all_continue_800/checkpoints/006400/pretrained_model/adapter_model.safetensors && echo '全品类 LoRA 存在'
```

如果某行没有输出，先检查对应路径。基座必须保留整个目录，尤其是 `config.json`、`policy_preprocessor.json`、`policy_postprocessor.json` 和归一化的 `.safetensors` 文件。LoRA adapter 不能单独替代基座。

**面包范围：** 原始任务只抽样五类 `base0/1/3/5/6`；方形专项只抽 `base1/5`。资产文件中可能有 `base2/4`，但当前原始任务不会评到它们。要声称“所有七类”成功，必须另外准备会抽到它们的任务和示教。

---

## 3. 环境检查：先确定能加载什么

这台机器已有两个 Python 环境：模型在 Python 3.11 的 OpenPI `.venv` 中运行，仿真在 `RoboTwin` Conda 环境中运行。以前直接用 Python 3.10 的 `RoboTwin` 环境安装 OpenPI，依赖解析报 `Python>=3.11,<3.14`；不要因此把两套依赖混装。

```bash
"$POLICY_PY" --version
"$SIM_PY" --version
"$POLICY_PY" -c 'import torch, lerobot, peft; print("torch", torch.__version__, "lerobot", lerobot.__version__, "CUDA", torch.cuda.is_available())'
"$SIM_PY" -c 'import sapien; print("sapien", sapien.__version__)'
```

再运行已有的只读检查脚本：

```bash
"$POLICY_PY" scripts/check_sidney_competition_env.py
```

它检查 Sidney 基座文件、三路相机映射、50 步动作块、14 维输入输出、已转换数据以及两个环境。输出里的 `ready_for_local_protocol_check: true` 只说明**本机准备检查通过**；`official_image_verified` 和 `official_scoring_verified` 若为 `false`，仍不能宣称复现了赛方镜像/评分。

查看 GPU 和磁盘：

```bash
nvidia-smi
df -h /home/catlab/RoboTwin /home/catlab/robotwin-vla-miniloop
```

示例命令假定模型用物理 GPU 5、仿真用物理 GPU 4；若 GPU 被别人占用，请先换成可用编号。仿真端必须在导入 cuRobo 前设置 `CUDA_VISIBLE_DEVICES`，仅传 `--device_id` 曾导致 GPU 0 显存不足。训练示例用 GPU 7。

---

## 4. 数据：从旧 50 条认识一条样本

### 4.1 数据流和最小检查

旧数据是 **50 个 episode、11,962 帧**，各 episode 长度不同。训练会从某帧开始取未来 50 个动作；若临近该 episode 末尾，重复最后一个动作补足长度。**不能跨到下一条示教取动作**，否则会把两个不相关场景错误拼接。

```bash
ls -lah data/demo_clean/place_bread_basket/aloha_agilex/data/episode_0000000.hdf5
ls -lah /home/catlab/robotwin-vla-miniloop/data/lerobot/RoboTwin-bread-demo-clean-local50-aloha_agilex-joint/meta/info.json
"$POLICY_PY" - <<'PY'
import json
from pathlib import Path
p = Path('/home/catlab/robotwin-vla-miniloop/reports/conversion_RoboTwin-bread-demo-clean-local50-aloha_agilex-joint.json')
r = json.loads(p.read_text())
print('转换检查:', r['result'], 'episode:', r['episodes'], '帧:', r['frames'])
PY
```

期望看到 `PASS`、`50`、`11962`。旧数据的资产出现次数分别是 `base0 22`、`base1 13`、`base3 20`、`base5 16`、`base6 20`；一个场景可有两个面包，所以次数总和大于 50。

另一份“50 条、10,433 帧”来自同学新采集，包含随机光照和桌高变化，**目前不在本地训练数据目录**。不要把两份数据当成同一份，也不要以为本地续训已经使用了同学的新增示教。

### 4.2 如果换成自己的示教

先在 RoboTwin 内确认每条原始 HDF5 有三路图像、14 维状态与 14 维绝对动作，长度一致，动作都属于同一 episode。转换脚本位于 `/home/catlab/robotwin-vla-miniloop/scripts/01_convert_lerobot.py`，参数可先看：

```bash
"$POLICY_PY" /home/catlab/robotwin-vla-miniloop/scripts/01_convert_lerobot.py --help
```

转换示例，`NEW_REPO_ID` 必须是**新的**名字，因为脚本拒绝覆盖现有数据：

```bash
NEW_REPO_ID=RoboTwin-bread-my50-aloha_agilex-joint
"$POLICY_PY" /home/catlab/robotwin-vla-miniloop/scripts/01_convert_lerobot.py \
  --robotwin-root "$RW" \
  --project-root /home/catlab/robotwin-vla-miniloop \
  --raw-dir "$RW/data/demo_clean/place_bread_basket/aloha_agilex/data" \
  --repo-id "$NEW_REPO_ID" --episodes 50
```

这会在 `/home/catlab/robotwin-vla-miniloop/data/lerobot/$NEW_REPO_ID/` 新建数据。**当前 Sidney 训练脚本及服务脚本含旧数据路径/仓库 ID 常量；只转换新数据还不能直接拿现有配置训练。** 接入新数据时，须同步修改训练数据路径、`repo_id`、元数据读取和评测配置，并核对相机字段及状态动作顺序。首次动手建议先使用已验证的旧 50 条，避免同时排查数据格式与训练错误。

### 4.3 三路相机与归一化

Sidney 原始基座把评测接口名称映射为模型名称：

| 评测接口 | 模型字段 |
| --- | --- |
| `observation.images.base_0_rgb` | `observation.images.cam_high` |
| `observation.images.left_wrist_0_rgb` | `observation.images.cam_left_wrist` |
| `observation.images.right_wrist_0_rgb` | `observation.images.cam_right_wrist` |

图像是 RGB。左右腕不能接反。LeRobot 前后处理器负责 Sidney 的归一化和反归一化；不要在调用模型前后手工再做一次。14 维动作顺序是 `[左臂6, 左夹爪1, 右臂6, 右夹爪1]`。本项目本地 Sidney 代码按绝对目标执行；不能额外积分成“当前位置 + 预测变化量”。

---

## 5. 最短路径：先用**已有权重**跑一次仿真

训练很耗时，建议先验证现有模型推理与仿真。下面的例子评测全品类续训最终 LoRA `006400`，在旧训练示教之外选新的场景种子。**这是待执行示例；现在没有这份评测结果。**

### 5.1 为本次评测生成独立配置

现有 `configs/sidney_pi05_bread_all_final_eval.yml` 指向 `006400`，但默认使用固定提示词、每场只设一次推理种子、执行每个预测块的前 25 步。为了可重复对照，这里生成**新的配置文件与日志名**，打开逐次预测种子；不改原配置：

```bash
cd "$RW"
EVAL_TAG="all800-heldout-$(date -u +%Y%m%dT%H%M%SZ)"
export EVAL_TAG RW
"$POLICY_PY" - <<'PY'
import os
from pathlib import Path
import yaml
root = Path(os.environ['RW'])
tag = os.environ['EVAL_TAG']
cfg = yaml.safe_load((root / 'configs/sidney_pi05_bread_all_final_eval.yml').read_text())
cfg['inference_seed_mode'] = 'per_query'
cfg['inference_repeat'] = 0
cfg['stability_trace'] = str(root / 'outputs/sidney_pi05_bread_all_continue_800/reports' / f'{tag}_stability.jsonl')
cfg['ckpt_name'] = tag
dest = root / 'configs' / f'{tag}.yml'
dest.write_text(yaml.safe_dump(cfg, sort_keys=False))
print('评测配置:', dest)
print('模型路径:', cfg['model_path'])
PY
```

这个脚本生成的配置仍执行前 25 步（`project_execute_steps: 25`），用于**本地旧实验链路**下的 checkpoint 对照。如果需要按本机记录的赛方协议评测，应再把 `project_execute_steps` 改成 `50`、`project_gripper_clip` 改成 `false`、`prompt_mode` 改成 `observation`，并使用与赛方相同的任务配置；这会得到另一套实验，不能和 25 步结果直接相减。参考 `configs/sidney_pi05_competition_local_eval.yml` 和 `docs/sidney_competition_environment.md`。

### 5.2 启动模型与仿真

```bash
bash scripts/run_sidney_bread_eval.sh "configs/$EVAL_TAG.yml" "$EVAL_TAG" 5 4 0
```

参数依次为：部署 YAML、这次的唯一报告名、模型 GPU、仿真 GPU、种子组。种子组 `0` 对应从 `100000` 起的场景；`-1` 对应从 `0` 起的场景，后者与旧示教种子重叠，适合调试而不适合独立泛化结论。评测启动器会保存服务日志、仿真日志、逐场结果、关节遥测和汇总 JSON；若同名报告已经存在会拒绝覆盖。

**运行前检查：** 端口 18084 空闲、GPU 有余量，当前任务配置与动作语义相符。正常运行可能很久；出现进度等待并不代表卡死。看日志尾部：

```bash
tail -n 30 "outputs/sidney_pi05_bread_all_continue_800/reports/${EVAL_TAG}_server.log"
tail -n 30 "outputs/sidney_pi05_bread_all_continue_800/reports/${EVAL_TAG}_eval.log"
```

若中途报错，保留日志和配置。不要只看 shell 退出码；仿真完成后还要看 `_result.txt` 和视频。

### 5.3 读结果，不混淆指标

```bash
"$POLICY_PY" - "$EVAL_TAG" <<'PY'
import json, sys
from pathlib import Path
tag = sys.argv[1]
p = Path('outputs/sidney_pi05_bread_all_continue_800/reports') / f'{tag}_summary.json'
d = json.loads(p.read_text())
print('完整任务:', d['task_successes'], '/', d['episodes'])
for asset, row in d['by_asset'].items():
    print(asset, '放入篮子:', row['placed'], '/', row['appearances'])
print('首个关节目标差:', d['policy_first_target_minus_observed_drive_target_max_abs_rad'])
print('物理步关节变化:', d['per_episode_physics_step_delta_max_rad'])
PY
```

视频与仿真 `_result.txt` 在 `eval_result/place_bread_basket/Pi_05/bread_miniloop_eval/$EVAL_TAG/` 下最新时间戳目录。可用：

```bash
find "eval_result/place_bread_basket/Pi_05/bread_miniloop_eval/$EVAL_TAG" -name _result.txt -o -name 'episode*.mp4'
```

`task_successes / episodes` 是完整任务成功率；`by_asset.placed / appearances` 是对应资产最终进入篮子的比例。任务可能有两个面包，两个比例不能相加。`policy_first_target...` 测的是预测目标与**观测驱动目标**之间的差，`qpos` 才是实际仿真关节位置。报告中的“每物理步角度变化”也不是速度；算速度还需知道物理步时间。

---

## 6. 要开始微调时：先看已有成果，再建新实验

### 6.1 当前有哪些模型

| 模型 | 数据与训练 | 已知任务结果 |
| --- | --- | --- |
| Sidney 原始基座 | 原始固定 revision；本地未改权重 | 同学记录固定 5 场 3/5、51 场摸底 43/51。场景协议和本地 25 步评测不同。 |
| 同学新 50 条补训版 | 10,433 帧、652 次更新；本机没有这份新增数据文件 | 12 场配对原版 9/12、补训导出版 8/12；另一组重点重复原版 7/12、补训 6/12。 |
| 本地方形专项 LoRA | 旧 50 条中 22 条、5,069 帧；652 次更新 | 方形任务 3/5；原始全品类任务不同随机设置下 2/10 或 0/10。 |
| 本地全品类续训 LoRA | 从本地方形 LoRA 热启动，旧 50 条、11,962 帧；800 次更新 | `001600/003200/004800/006400` 均已保存，**尚未评测**。 |

这些结果的任务、数据和随机设置不同，不能排成一个严格的模型排行榜。尤其不能再重复同学已经做过的 50 条新示教采集与 12 场对照来声称“增加了证据”。

### 6.2 怎样看 checkpoint

```bash
ls -lah outputs/sidney_pi05_bread_square_lora_652/checkpoints/
ls -lah outputs/sidney_pi05_bread_all_continue_800/checkpoints/
ls -lah outputs/sidney_pi05_bread_all_continue_800/checkpoints/006400/pretrained_model/
cat outputs/sidney_pi05_bread_all_continue_800/experiment_manifest.json
```

`006400/pretrained_model/adapter_model.safetensors` 是全品类续训的 LoRA，约 2.5 MB。`last` 指向最后保存的目录。`experiment_manifest.json` 记录父 LoRA、Sidney 基座、旧数据、训练步数和归一化核对结果。**LoRA 的大小不等于模型总大小**；推理时会同时加载本地 Sidney 基座。

### 6.3 本地已有的训练命令

方形专项使用配置 `configs/sidney_pi05_bread_square_finetune.yaml`，从**原始 Sidney**训练。全品类续训使用 `configs/sidney_pi05_bread_all_continue.yaml`，从**方形 LoRA**继续训练。以下是已经用过的命令，提供复现方式；输出目录已存在，**不要原样重跑并覆盖既有结果**：

```bash
TORCHDYNAMO_DISABLE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=7 \
  "$POLICY_PY" -u scripts/finetune_sidney_pi05.py \
  --config_path configs/sidney_pi05_bread_square_finetune.yaml

TORCHDYNAMO_DISABLE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=7 \
  "$POLICY_PY" -u scripts/continue_sidney_pi05_bread_all.py \
  --config_path configs/sidney_pi05_bread_all_continue.yaml
```

第一次自己训练，应先复制配置成新文件，给 `output_dir` 和 `job_name` 一个全新实验名，再决定从哪个权重初始化。`continue_sidney_pi05_bread_all.py` 当前对父 LoRA 路径做了校验，适合复现既有续训；若想从另一个 checkpoint 接着训练，需要同时检查并修改脚本中的 `PARENT_ADAPTER` 和配置的 `policy.pretrained_path`，并验证加载的是已有 LoRA、归一化保持一致、优化器是否重置。不要仅改 YAML 路径便假定已经换了初始化来源。

推荐先筛选**现有四个全品类 checkpoint**，得到任务结果后才考虑新增训练。训练全流程至少应记下：基座 revision、父 checkpoint SHA、训练数据及 episode 列表、配置文件、随机种子、微调参数、训练日志、每个 checkpoint 的独立评测结果。

### 6.4 真要新训时的完整示例

下面演示**从现有方形父 LoRA 再开一个独立的 200 次更新实验**，用于比较较小学习率 `5e-7`。只有在已评测现有四个 checkpoint、确实需要新对照时才执行。它会消耗 GPU 时间，且**不会从 `006400` 继续**；初始化仍是脚本固定的方形父 LoRA。

先产生一个不会覆盖旧结果的配置：

```bash
cd "$RW"
TRAIN_TAG="sidney-all-lr5e7-$(date -u +%Y%m%dT%H%M%SZ)"
export TRAIN_TAG RW
"$POLICY_PY" - <<'PY'
import os
from pathlib import Path
import yaml
root = Path(os.environ['RW'])
tag = os.environ['TRAIN_TAG']
cfg = yaml.safe_load((root / 'configs/sidney_pi05_bread_all_continue.yaml').read_text())
cfg['output_dir'] = f'outputs/{tag}'
cfg['job_name'] = tag
cfg['steps'] = 1600                 # 1600 micro steps / 8 = 200 次更新
cfg['save_freq'] = 800              # 保存更新 100 和 200 时的权重
cfg['optimizer']['lr'] = 5e-7
cfg['scheduler']['peak_lr'] = 5e-7
cfg['scheduler']['decay_lr'] = 5e-8
cfg['scheduler']['num_warmup_steps'] = 20
cfg['scheduler']['num_decay_steps'] = 200
dest = root / 'configs' / f'{tag}.yaml'
dest.write_text(yaml.safe_dump(cfg, sort_keys=False))
print('新实验配置:', dest)
print('父权重:', cfg['policy']['pretrained_path'])
print('输出:', cfg['output_dir'])
PY
```

确认输出目录尚不存在，然后训练：

```bash
test ! -e "outputs/$TRAIN_TAG" && echo '新实验名可用'
set -o pipefail
TORCHDYNAMO_DISABLE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=7 \
  "$POLICY_PY" -u scripts/continue_sidney_pi05_bread_all.py \
  --config_path "configs/$TRAIN_TAG.yaml" \
  2>&1 | tee "outputs/${TRAIN_TAG}.log"
```

训练结束后查看：

```bash
ls -lah "outputs/$TRAIN_TAG/checkpoints/"
cat "outputs/$TRAIN_TAG/experiment_manifest.json"
sha256sum "outputs/$TRAIN_TAG/checkpoints/last/pretrained_model/adapter_model.safetensors"
```

若要评测这个新权重，先从第 5.1 节生成的评测 YAML 复制一份、换新的评测名，并把 `model_path` 指向 `outputs/$TRAIN_TAG/checkpoints/last/pretrained_model`，同时给 `stability_trace` 换一个唯一文件名，再按第 5.2 节启动。**训练命令成功退出和 adapter 存在，只能证明训练产物完成；评测结果才说明任务表现。**

---

## 7. 学会优化：一次只回答一个问题

### 7.1 先把目标量化

“成功率高”需要定义：评测哪些资产、哪些场景布局、多少种子，什么条件算成功。建议先覆盖原任务的五类面包，并分别报告：

- 完整任务成功 `成功场数 / 总场数`，例如 8/20。
- 每类面包的出现次数、稳定夹起次数、放进篮子次数。
- 左侧、右侧、双面包同侧等布局。
- 机械臂的命令跳变、实测 qpos 端点残差、单物理步变化及异常最大值。

**稳定性不是单个数。** 一个模型的中位数很好、却在少数场景预测 6 rad 级别异常，仍不能说机械臂稳定。报告还应记录最差 episode 的视频和对应时间段。仿真 qpos 遥测不能替代真实机械臂验证。

### 7.2 配对对照怎么做

比较 A、B 两个 checkpoint 时，保持任务 YAML、场景 seed、任务文字、模型推理随机设置、执行步数和限幅设置一致。当前服务脚本支持 `inference_seed_mode: per_query`，并按以下公式给每次预测重设随机种子：

```text
inference_seed = 10000000 + scene_seed × 100
                 + repeat × 1000000000 + query_index
```

`repeat` 为 0、1、2；同场景重复实验必须在两模型使用相同 repeat。仅在 episode 开始设一次种子，模型 A 与 B 只要路径稍有差异、调用模型次数不同，之后的采样随机数就可能错位。配对评测还需核对初始物体位姿；种子相同也不保证两次渲染的像素完全相同。

建议流程：先用少量覆盖五类的**未训练场景**筛掉明显退步的 checkpoint；再对胜出候选增加独立场景，并对关键失败场景做 3 次推理重复。保存逐场结果和视频，别只报平均数。`0/3`、`1/4`、`3/5` 这种小样本有较大波动，不能据此宣布泛化成功。

### 7.3 如何决定调什么

| 观察到的失败 | 先核查 | 可能的下一步 |
| --- | --- | --- |
| 一开始就抓错面包/偏位 | 相机左右映射、RGB 顺序、任务文字、资产标注 | 修正输入或补该资产/布局的高质量示教。 |
| 碰到面包却夹不稳 | 夹爪闭合时机、接近角度、物体滑动/弹飞视频 | 补稳定夹取和起抬阶段示教。 |
| 已夹起但放置失败 | 搬运路径、篮子位置、释放/撤离动作 | 补轻放、张爪和撤离阶段示教。 |
| 偶发 6 rad 级命令异常 | 动作索引、反归一化、被执行的前 25/50 步、预测随机性 | 先定位异常来源，再评估合理执行层约束。 |
| 训练 loss 降低但任务失败增加 | 训练与评测场景差异、是否过拟合、checkpoint 时间点 | 优先筛更早 checkpoint，增加独立评测，之后才加训练。 |

现有续训的控制参数是 LoRA `rank=8, alpha=16`、batch 1、累积 8（有效 batch 8）、峰值学习率 `1e-6`、20 次更新预热、余弦降至 `1e-7`，共 800 次更新。**先在现有 200/400/600/800 次更新 checkpoint 中选**；若都不合适，再用新实验分别比较 `5e-7`、`1e-6`、`2e-6` 学习率及 200–800 次更新预算。保持数据、随机设置、LoRA 秩和执行协议不变，才能看出学习率的影响。只有确认模型容量不足且数据质量足够时才考虑 `rank=16`。

对动作限幅同理：现有严格限幅前 3 场 0/3，较宽限幅前 4 场 1/4，但它们不是完整的配对实验。限幅可能降低关节跳变，也可能让末端到不了抓取位置；须在**同场景、同采样种子**下同时测成功率与物理步指标。

### 7.4 如何避免数据泄漏与重复工作

旧 50 条示教的场景种子与部分既有评测种子重叠；这些评测适合链路检查，不适合当独立泛化分数。新数据要记录每条的场景 seed、资产种类、光照、桌高、指令、是否成功、视频与人工复核结果。只补证实薄弱的阶段与布局，不把同学已采的 50 条当作“待补”再采一遍。同学新数据本机未找到，获得后先核验来源和质量再决定并入训练。

---

## 8. 常见报错与处理顺序

| 现象 | 先看哪里 | 常见原因/处理 |
| --- | --- | --- |
| `Python>=3.11` 依赖不满足 | `"$POLICY_PY" --version` | 用 OpenPI `.venv` 跑模型脚本；Conda `RoboTwin` 环境用于仿真。 |
| `ModuleNotFoundError: lerobot` | 当前 `which python` 和 `"$POLICY_PY"` | 可能误用仿真 Python；训练/推理改用模型环境。 |
| 找不到 `model.safetensors` 或 tokenizer | 基座目录、`~/.cache/openpi/big_vision/paligemma_tokenizer.model` | 本机离线脚本依赖完整基座与已缓存 tokenizer。 |
| 模型服务未就绪 | `${EVAL_TAG}_server.log` | 检查 GPU 显存、配置 `model_path`、端口 18084、处理器文件。 |
| 仿真在 GPU 0 OOM | `${EVAL_TAG}_eval.log`、`nvidia-smi` | 在仿真进程启动前限制 `CUDA_VISIBLE_DEVICES`；启动脚本已按传入的仿真 GPU 设置。 |
| 评测退出但不知道成败 | `eval_result/.../_result.txt`、视频、汇总 JSON | 进程退出状态不等于任务成功；逐场看视频。 |
| 有 `.safetensors` 却无法单独加载 | 是否为 `adapter_model.safetensors` | LoRA 需要 Sidney 原始基座及一致的配置/前后处理。 |
| 同一场景有时成功有时失败 | 推理 seed、执行 25/50 步、文字指令、场景配置 | 先固定对照协议，再讨论训练改进。 |
| 改配置后“效果提升” | 原始与新实验的场景、模型、执行协议是否相同 | 确保一次只改变一个变量，并保留旧结果作为对照。 |

---

## 9. 历史 OpenPI/JAX baseline 的复现入口

如果需要研究最初的 zip baseline，而不是 Sidney 路线，入口在 `/home/catlab/robotwin-vla-miniloop/scripts/01_...06_...`。脚本用途按编号分别是：转换示教、注册训练配置和统计归一化、准备 OpenPI 基础权重、训练、离线推理检查、启动服务和仿真。该路线曾用旧 50 条训练 2,000 步，再从 checkpoint `1999` 的权重热启动 1,000 步；单场仿真先 0/1、后 1/1。基础权重准备脚本 `03_prepare_pi05_weights.py` 会联网下载大文件；本机已有相关缓存和 checkpoint，复现时先检查，避免重复下载。

查看历史报告：

```bash
ls -lah /home/catlab/robotwin-vla-miniloop/reports/
cat /home/catlab/robotwin-vla-miniloop/reports/train_pi05-bread-demo-clean-local-main-s2000-lr5e5.json
cat /home/catlab/robotwin-vla-miniloop/reports/train_pi05-bread-demo-clean-local-from1999-plus1000.json
```

如果确需评测 OpenPI checkpoint，使用它自己的 `06_run_pi05.py`：

```bash
"$POLICY_PY" -u /home/catlab/robotwin-vla-miniloop/scripts/06_run_pi05.py \
  --stage run \
  --run-name pi05-bread-demo-clean-local-from1999-plus1000 \
  --step 999 --gpu 7 --sim-gpu 6 --port 18082 \
  --execute-steps 25 --episodes 1 --trace
```

`--step` 必须是该 run 下真实保存的数字目录；`--run-name` 用实际实验名。这里复核的仍只是单场，不代表五类资产的成功率。OpenPI 的 `use_delta_joint_actions` 属于其内部数据变换设置，不意味着把 Sidney 的绝对动作再改成增量动作。

---

## 10. 每次实验的最小交接清单

把以下信息放进实验报告，别人才能复现：

1. 日期、任务名、任务 YAML、场景种子列表、指令来源、执行每块前 25 步还是 50 步。
2. 基座 revision/路径、LoRA checkpoint 路径和 SHA256、是否用了推理限幅或夹爪裁剪。
3. 数据来源、episode 数、帧数、五类资产的次数、训练/评测是否有场景重叠。
4. LoRA 秩、alpha、学习率、预热、batch、累积数、**micro step 与优化器更新次数都写出**。
5. 完整任务成功率、每资产阶段结果、种子级结果、视频、异常 qpos 与动作统计。
6. 失败日志与尚未验证的事项。不要用 loss、单次成功或训练结束状态代替任务结论。

已有记录可从 `phase-summary-1018.md`、`outputs/sidney_pi05_bread_square_lora_652/reports/handoff.md`、`docs/sidney_competition_environment.md` 和 `/home/catlab/notes-on-fine-tuning-the-new-base-model/Sidney基座测试与补训记录_2026-10-17.md` 开始读。**推荐动手顺序：环境检查 → 旧数据报告 → 已有 checkpoint 的小规模评测 → 配对筛选四个全品类 checkpoint → 按失败阶段补数据或调参。**
