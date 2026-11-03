# 官方评测镜像的评分机制（2026-10-20 实测反推）

来源：`dbcloud@10.92.8.228` 上 `robotwin-bread-bench:latest` 镜像内代码，只读查看。
- 入口 `robotwin-bench-image/run_benchmark.sh`
- 评分 `RoboTwin2.0/policy/OpenDM/client/evaluation/utils/eval_score.py`
- 客户端 `.../evaluation/run_robotwin2_evaluation.py`
- 服务端 `robotwin-bench-image/server/lerobot_policy_server.py`

## 综合分公式（三个维度，满分 100）

```
success_score = 40 * clamp01(S / 0.60)                              # S = 成功率
efficiency    = 1                          if mean_success_steps <= 200
              = clamp01(1 - (steps-200)/200)  否则（step_limit=400）
efficiency_score = 40 * efficiency
stability     = clamp01((2.0 - jitter) / (2.0 - 0.8))               # jitter_ref 0.8~2.0
stability_score = 20 * stability
total = success_score + efficiency_score + stability_score
```

关键含义：
- 成功率 60% 就吃满 40 分。78% 和 60% 得分完全一样，继续堆成功率对"成功率"这一项零收益。
- 平均步长 ≤200 步就满 40 分；204 步只丢 0.8 分。
- 抖动比 ≤0.8 才满 20 分，≥2.0 得 0 分。这才是唯一的失分大头。

## 抖动比的定义

```python
arm = q[:, 0:6] + q[:, 7:13]          # 只取两臂关节，跳过两个夹爪列
d1 = |diff(arm, 1)|;  d2 = |diff(arm, 2)|
jitter = mean(d2) / mean(d1)
```

其中 q 是**实际 qpos**（`observation["joint_action"]["vector"]`），不是策略输出；
而且是在 `while take_action_cnt < step_lim` 里**每次策略查询后采样一次**。
客户端每次查询执行 50 个动作（`action_horizon=50`），所以每个 episode 的抖动比是
在间隔 50 个仿真步的 qpos 序列上算的：成功集 4~5 个点，400 步失败集 8 个点。

## 已测到的分数构成

sidney-step50（50 seed，39/50）：

| 维度 | 实测 | 得分 | 满分 | 丢分 |
| --- | --- | --- | --- | --- |
| 成功率 | 78% | 40.0 | 40 | 0 |
| 平均步长 | 204 步 | 39.2 | 40 | 0.8 |
| 稳定度 | 抖动比 1.3195 | 11.3 | 20 | **8.7** |
| 合计 | | 90.5 | 100 | 9.5 |

## 因此

1. 提分空间几乎全在稳定度：抖动比要从 1.32 降到 0.8 才能再多拿 8.7 分。
2. 失败 episode 全部跑满 400 步，采样点最多（8 个），且大概率贡献了最大的 d2。
   11/50 个失败 episode 会把均值拉高很多。所以"减少失败"仍有价值——不是为了那 40 分，
   而是为了把高抖动的长轨迹从均值里去掉。
3. `action_exec_steps` 不是可提交项：服务端固定返回 `min(action_horizon=50, chunk)` 行，
   客户端全部执行；该参数只存在于镜像 yaml，不在 checkpoint 里。checkpoint 的
   `n_action_steps` 不改变返回长度。所以推理侧"每 chunk 只执行 10 步"这类改法在官方跑次里
   无效，抖动只能通过策略输出本身改善。
4. 官方容器隐藏了逐集抖动：`episodes.jsonl` 写入前显式剔除 `jitter` 字段，`_result.txt`
   只给均值。诊断时必须把 eval 脚本复制到容器 /tmp 打补丁后再跑（不改镜像）。

## 20 seed 诊断跑次（2026-10-20，sidney-step50 适配器）

配置：官方镜像 + 官方 client，仅把 eval 脚本复制到 /tmp 后保留 `jitter` 字段；
场景元数据按赛方五场景同法由仿真原生 reset 生成，并用 seed 2/3/4/8 校验通过。
seed 选的是队友 50-seed 跑次里的 11 个失败 + 9 个成功。

```
合计    n=20  成功 9  抖动比 mean 1.3254  综合 75.7
成功集  n= 9  抖动比 mean 1.2715  median 1.2662  max 1.7622  平均 227.7 步
失败集  n=11  抖动比 mean 1.3695  median 1.3337  max 1.7162  平均 400 步
```

结论：
- **抖动不是失败造成的**。成功集 1.27、失败集 1.37，几乎一样；假设失败集也降到 1.27，
  稳定度只从 11.2 升到 12.1，净赚 0.9 分。之前"减少失败就能提稳定度"的假设是错的。
- 抖动在**成功 episode 内部**差异极大：seed 10 是 0.6596（满 20 分），seed 9 是 0.8318，
  而 seed 6 是 1.7622（0 分）。说明抖动是策略轨迹的固有形状问题，不是长尾异常。
- 成功率这一项：本批 45% 只拿 30/40，因为公式是 `min(1, S/0.6)`。要拿满必须 ≥60%，
  而 78% 与 60% 同分。所以目标不是"越高越好"，而是"守住 60% 不掉，同时把抖动压到 0.8"。
- 跑次间有翻转：seed 3 这次失败（队友那次成功），seed 22、48 这次成功（队友那次失败）。
  50 seed 的成功率约有 ±3 个种子的噪声，不能当精确值比大小。

## 示教数据自身的抖动比：优化上限（2026-10-20，本地实测）

脚本 `scripts/measure_demo_jitter.py`，对 50 条示教的 `observation.state` 按官方同样的
方式（只看两臂 12 关节、stride 50 帧 = 1 秒）计算：

```
示教 qpos  stride 10   mean 1.1096
示教 qpos  stride 25   mean 1.4398
示教 qpos  stride 50   mean 1.3222  median 1.3020  min 1.1684  max 1.5272  -> 11.3/20
示教 action stride 50  mean 1.3406
```

结论（这一条推翻了"抖动还有 8.7 分可挖"）：

- **策略已经达到示教的平滑度下限**。策略 1.3195、示教 1.3222，几乎相同；示教里最好的
  单条 episode 也只有 1.1684（13.9/20），没有任何一条接近满分的 0.8。
- 所以抖动比不是"模型没学好"，是这个任务的人类遥操作轨迹本身就长这样。满分 20 档位
  （0.8–2.0）与本任务的自然运动不匹配，20/20 在模仿学习框架下不可达。
- J 强依赖采样间隔：同一批数据 stride 10 是 1.11、25 是 1.44、100 是 1.75。说明它很大
  程度上是采样口径的产物，不是纯粹的"抖动量"。比较时必须固定 stride=50。
- 现实上限：成功率 40 + 步长 40 + 抖动 11.3 ≈ **91.3**。step50 实测 90.5，距离上限 0.8 分。

因此：继续在数据/训练上追抖动比，收益上限不到 1 分，不值得在截止前投入。剩下能动的只有
把平均步长从 204 压到 ≤200（+0.8 分），或者换一个成功率更高、更快的 checkpoint 来对冲
种子噪声。


