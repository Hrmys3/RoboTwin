# 官方镜像 50-seed 候选对比（2026-10-20）

同一镜像 `robotwin-bread-bench:latest`（ID 92fadd7bf456）、同一 50 个场景（seed 0–49，
场景元数据由仿真原生 reset 生成并校验过官方五场景）、每集上限 400 步。

| 模型 | 成功 | 成功率 | 平均步长 | 抖动比 | 综合分 |
| --- | --- | --- | --- | --- | --- |
| step50（firstgrasp30，队友） | 39/50 | 78% | 204 | 1.3195 | **90.5** |
| 006400（全品类续训 800 更新） | 39/50 | 78% | 209 | 1.3322 | 89.2 |
| sequential12-plus050 | 40/50 | 80% | 216 | 1.2900 | 88.7 |
| sequential12-plus100 | 34/50 | 68% | 211 | 1.3457 | 88.6 |

## step50 对 006400 的逐种子配对

```
成功数相同：39/50 对 39/50，净差 0
只有 step50 成功：seed 6, 17, 25, 36, 41
只有 006400 成功：seed 5, 22, 24, 43, 44
步长 204 对 209 -> 步长分 39.2 对 38.1
抖动 1.3195 对 1.3322 -> 稳定度 11.3 对 11.1
合计 90.5 对 89.2
```

结论：
1. 两个模型成功率完全相同，但成功的种子只有 40/50 重合。也就是说单种子差异很大，
   50 seed 的总数相同属于巧合级别的接近，不能从这对数据得出"某方更强"。
2. 006400 输在步长：210 左右 vs 204，正好卡在 200 分界线上，一个差 1.1 分。
   抖动只差 0.013，折算 0.2 分，可忽略。
3. 因此没有理由用 006400 替换 step50。**提交 step50。**

## 一个会导致直接得 0 的打包缺陷（006400 首次跑次即失败）

006400 第一次在官方镜像里启动，第一条 episode 就 500：

```
ValueError: All image features are missing from the batch.
batch keys:      observation.images.base_0_rgb / left_wrist_0_rgb / right_wrist_0_rgb
policy expects:  observation.images.cam_high / cam_left_wrist / cam_right_wrist
```

原因：我们在本地训练出的 checkpoint，`policy_preprocessor.json` 第一步
`rename_observations_processor` 的 `rename_map` 是空的；而赛方 client 送进来的是
`base_0_rgb / left_wrist_0_rgb / right_wrist_0_rgb`。Sidney 基座和队友的 step50 包都带着
这三条改名映射，所以能跑。

修复：把基座 `policy_preprocessor.json` 里的三条映射抄进我们自己的副本：

```json
{"observation.images.base_0_rgb": "observation.images.cam_high",
 "observation.images.left_wrist_0_rgb": "observation.images.cam_left_wrist",
 "observation.images.right_wrist_0_rgb": "observation.images.cam_right_wrist"}
```

已验证 006400 与基座的 normalizer 统计完全一致（逐张量最大差 0.0，仅标量维度写法不同
`[]` vs `[1]`），所以这次改动只动相机字段名，不动归一化数值。

**所有本地训练的 adapter 在提交前都必须做这项检查**，否则官方容器会在第一次推理时 500。

## 复现位置

- 远程：`~/robotwin-official-tests/probe-20261020/`（我新建；models-006400、p50、out、out50）
- 本地：`docs/probe-50seeds-006400.jsonl`、`docs/step50-50seeds.jsonl`
- 脚本：`scripts/compare_seed_runs.py`（逐种子配对）、`scripts/measure_demo_jitter.py`
