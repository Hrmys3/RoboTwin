# Sidney PI05 square-bread simulation check

## Evaluation

- Checkpoint: `outputs/sidney_pi05_bread_square_lora_652/checkpoints/005216/pretrained_model`
- Task/config: `place_square_bread_basket` / `square_bread_eval`
- Five sequential seeds (0–4), 1,000 low-level action limit per episode, 25 returned actions per policy query.
- Result: **3/5 success (60%)**. Seeds 0, 2, and 3 succeeded; seeds 1 and 4 failed at the 1,000-step limit.
- Failure video: `eval_result/place_square_bread_basket/Pi_05/square_bread_eval/sidney_pi05_bread_square_lora_652-step5216/2026-10-18_08-31-21_402658/episode1.mp4` and `episode4.mp4`.
- Aggregate result: same directory, `_result.txt`.

The failure clips show the task was not completed: one or both square loaves remained outside the basket. The task requires both breads placed and both grippers open.

## Command stability signals

| Signal | Median | P95 | Maximum |
|---|---:|---:|---:|
| Inference latency | 0.352 s | 0.429 s | 0.438 s |
| Largest first-target difference from observed arm state per query | 0.275 rad | 2.552 rad | **6.071 rad** |
| Largest adjacent arm-target change within the 25 executed actions | 0.054 rad | 0.190 rad | 0.279 rad |

Across 109 policy queries, 20 first targets differed from the observed arm state by more than 1 rad; five executed chunks had an adjacent arm-target change above 0.2 rad. Predictions were finite and the server had no inference faults.

The observed joint state comes from RoboTwin's `get_drive_target()` calls, not measured joint position. These numbers describe commanded target continuity. They do not measure actual joint tracking error, velocity, acceleration, or hardware safety.

The model predicts a 50-step horizon, while the evaluator executes the first 25 actions. The full-horizon prediction ranges exceed the 22 selected square-demo episodes on most arm joints. Examples include left joint 1: training range about `[-0.99, 0.00]` rad versus predicted `[-7.16, 0.11]` rad; left joint 6: training `[-1.28, 0.98]` versus predicted `[-5.87, 1.80]`; right joint 3: training `[0.00, 2.59]` versus predicted `[0.06, 5.12]`. Full-horizon extrema include the unexecuted final 25 predictions; the observed 6.07 rad target/state difference is from an executed replan point.


## Actual simulated joint-position check

A separate seed-0 diagnostic run succeeded in 229 high-level actions. The evaluator recorded actual simulated arm qpos after each completed TOPP-planned action (229 samples):

- Target-to-actual endpoint error: median `0.0051 rad`, P95 `0.0065 rad`, maximum `0.0386 rad`.
- Actual qpos change between consecutive planned-action endpoints: median `0.0156 rad`, P95 `0.0981 rad`, maximum `0.4421 rad`.
- Trace: `outputs/sidney_pi05_bread_square_lora_652/reports/measured_qpos_endpoints.jsonl`.

These samples confirm close endpoint tracking for this successful episode. Each action can span a different TOPP trajectory duration, and sampling was not done at every physics substep; therefore these endpoint differences do not provide peak velocity or acceleration. The qpos diagnostic was one seed only, so it does not establish tracking behavior on the two failed seeds.

## Interpretation

The adapter can complete the task in some randomized layouts, but 60% on five episodes is a small and weak reliability result. The largest target discontinuities and out-of-demo-range outputs are a meaningful command-stability concern. RoboTwin's provided observation exposes drive targets, so confirming physical joint motion requires adding qpos telemetry inside the simulator control loop. This evaluation did not run on physical hardware.

Suggested next experiment: compare the unchanged adapter against an inference-time joint-range and slew-rate limiter on the same seed set. Keep the raw checkpoint fixed and compare both success rate and target-jump metrics; only then decide whether to fine-tune with corrective demonstrations.
