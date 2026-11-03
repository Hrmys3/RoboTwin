# Sidney 面包任务：赛方协议适配状态

依据：`/home/catlab/notes-on-fine-tuning-the-new-base-model/Sidney基座测试与补训记录_2026-10-17.md`、同目录的 `注意事项`，以及 `/home/catlab/评测说明/评测使用说明.md`。本文件记录本机可复现的部分，不把本机仿真称为赛方镜像。

## 已准备的推理协议

- 固定基座：`SidneyXie/pi05_robotwin` revision `e49e2ab6c11f07511573b67261bd129e88d0a416`；本地完整目录在 `/home/catlab/pi05_models/official-e49e2ab6c11f-camera-map-v1`。保留原前后处理和归一化。
- 三路 RGB 和 14 维绝对关节状态/动作沿用 Sidney 顺序。`TORCHDYNAMO_DISABLE=1` 由启动脚本设置。
- 本地赛方协议配置为 `chunk50 + q50`、逐次预测固定采样种子、使用场景实际指令，不做夹爪裁剪、关节限幅或程序化动作修正。种子为 `10000000 + scene_seed*100 + repeat*1000000000 + query_index`。
- 固定五场种子为 `2,3,4,8,11`。本地启动器通过 `ROBOTWIN_EVAL_SEEDS` 指定它们；固定种子若初始化失败会报错，不会悄悄替换。
- 原有 25 步桥接及限幅配置仍用于旧实验复核；新配置是 `configs/sidney_pi05_competition_local_eval.yml`。

## 本机环境与边界

- 模型/训练 Python：`XPolicyLab/policy/Pi_05/openpi/.venv/bin/python`，LeRobot/PyTorch。仿真 Python：`/home/catlab/miniconda3/envs/RoboTwin/bin/python`，SAPIEN/RoboTwin。不要将模型依赖安装到仿真环境。
- 当前本地 `demo_clean` 可用于协议冒烟检查，但赛方五场的 **86.4 分**还包含步数和稳定度；本地汇总脚本只给出任务成功率与遥测，不能复算赛方评分。
- 赛方说明明确：镜像 `robotwin-bread-bench:latest` 内含仿真、LeRobot 0.6.1 policy server 与评分程序；宿主机只需把完整模型只读挂到 `/model`，或把 LoRA 只读挂到 `/model` 并把基座只读挂到 `/base`。正式分数必须取容器写出的 `_result.txt`；本地汇总不能代替它。
- 当前机器没有 `docker`/`podman`，也没有赛方 tar；`/home/catlab` 所在磁盘仅剩约 5.2 GB。赛方说明要求约 20 GB tar 加载后另占一份镜像空间，因此目前无法在本机载入镜像。
- `/home/catlab/评测说明/测试镜像地址.txt` 中的签名下载链接标注生成时间 2026-10-10 03:39 UTC、有效期 604800 秒，已于 2026-10-17 03:39 UTC 到期。不要把这个含签名参数的 URL 复制到公开报告。
- 本地训练/推理环境是 LeRobot 0.4.4，与赛方镜像 LeRobot 0.6.1 不同。现有 LoRA 布局和 `pi05` 类型与赛方说明表面吻合，但只有在赛方镜像中实际加载并完成评测才能确认兼容。
- 旧 50 条示教的种子文件包含固定五场的全部种子。须核查同场景配置与赛方数据规则；固定五场不能当作独立泛化集。
- 同学新采的 50 条与本地旧 50 条不同；新数据文件未出现在本地训练目录。训练继续使用 Sidney 原处理器，不能把 OpenPI/JAX 权重或归一化混入。

## 本地固定五场的启动准备

先运行 `python scripts/check_sidney_competition_env.py`。完整仿真耗时较长，准备阶段不自动启动。手动运行时：

```bash
SIDNEY_REPORT_DIR="$PWD/outputs/sidney_pi05_competition_local/reports" \
SIDNEY_EVAL_ARGS="$PWD/configs/sidney_pi05_competition_local_eval_args.txt" \
ROBOTWIN_EVAL_SEEDS=2,3,4,8,11 \
bash scripts/run_sidney_bread_eval.sh \
  configs/sidney_pi05_competition_local_eval.yml base 5 4 -1
```

不要拿这组本地结果与赛方 86.4 分直接比较。得到赛方镜像与评分程序后，先以原始 Sidney 重现同学的 3/5 和评分，再比较其他权重。
