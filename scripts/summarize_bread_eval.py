#!/usr/bin/env python3
"""Summarize RoboTwin bread placement and simulated joint endpoint telemetry."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def read_jsonl(path: Path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def percentile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    index = fraction * (len(values) - 1)
    lo, hi = math.floor(index), math.ceil(index)
    return values[lo] * (hi - index) + values[hi] * (index - lo) if lo != hi else values[lo]


def distribution(values):
    values = [float(value) for value in values if value is not None]
    return {
        "count": len(values),
        "median": percentile(values, 0.5),
        "p95": percentile(values, 0.95),
        "max": max(values) if values else None,
    }


def sum_recorded(rows, key):
    return sum(row.get(key, 0) for row in rows) if any(key in row for row in rows) else None


def wilson(successes, total, z=1.96):
    if not total:
        return [None, None]
    rate = successes / total
    denom = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denom
    half = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denom
    return [max(0, center - half), min(1, center + half)]


def summarize(episodes, qpos, commands):
    by_asset = defaultdict(lambda: {"appearances": 0, "placed": 0, "fell_below_table": 0, "episodes_present": 0, "task_success_when_present": 0})
    for episode in episodes:
        seen = set()
        for bread in episode["breads"]:
            entry = by_asset[bread["asset"]]
            entry["appearances"] += 1
            entry["placed"] += int(bread["in_basket"])
            entry["fell_below_table"] += int(
                bread.get("fell_below_table", bread["final_position"][2] < 0.50)
            )
            seen.add(bread["asset"])
        for asset in seen:
            by_asset[asset]["episodes_present"] += 1
            by_asset[asset]["task_success_when_present"] += int(episode["task_success"])
    for entry in by_asset.values():
        entry["placement_rate"] = entry["placed"] / entry["appearances"]
        entry["task_success_rate_when_present"] = entry["task_success_when_present"] / entry["episodes_present"]
        entry["placement_wilson95"] = wilson(entry["placed"], entry["appearances"])
    successes = sum(bool(episode["task_success"]) for episode in episodes)
    return {
        "episodes": len(episodes),
        "task_successes": successes,
        "task_success_rate": successes / len(episodes) if episodes else None,
        "task_success_wilson95": wilson(successes, len(episodes)),
        "by_asset": dict(sorted(by_asset.items())),
        "simulated_qpos_endpoint_target_error_max_abs_rad": distribution(
            row.get("target_minus_actual_max_abs_rad") for row in qpos
        ),
        "simulated_qpos_consecutive_endpoint_delta_max_abs_rad": distribution(
            row.get("actual_qpos_endpoint_delta_max_abs_rad") for row in qpos
        ),
        "policy_first_target_minus_observed_drive_target_max_abs_rad": distribution(
            row.get("first_arm_target_minus_state_max_abs") for row in commands
        ),
        "policy_executed_chunk_adjacent_target_delta_max_abs_rad": distribution(
            row.get("executed_max_arm_step_delta") for row in commands
        ),
        "policy_queries": len(commands),
        "raw_executed_arm_targets_outside_demo_range": sum_recorded(
            commands, "raw_executed_arm_targets_outside_demo_range"
        ),
        "applied_arm_targets_outside_demo_range": sum_recorded(
            commands, "applied_arm_targets_outside_demo_range"
        ),
        "arm_target_adjusted_elements": sum_recorded(commands, "arm_target_adjusted_elements"),
        "raw_executed_arm_targets_outside_safety_range": sum_recorded(
            commands, "raw_executed_arm_targets_outside_safety_range"
        ),
        "applied_arm_targets_outside_safety_range": sum_recorded(
            commands, "applied_arm_targets_outside_safety_range"
        ),
        "per_episode_physics_step_delta_max_rad": distribution(
            row.get("arm_physics_step_delta_rad", {}).get("max") for row in episodes
        ),
        "per_episode_physics_second_difference_max_rad": distribution(
            row.get("arm_physics_second_difference_rad", {}).get("max") for row in episodes
        ),
        "notes": [
            "Per-asset placement means final basket position; task success additionally requires both grippers open.",
            "Qpos is measured at planned-action endpoints, not every physics step; endpoint delta is not velocity.",
            "Policy-observed joint state is a drive target, not measured qpos.",
            "Physics-step arm changes are sampled only when ROBOTWIN_PHYSICS_STABILITY=1; each value is the largest absolute change across 12 arm joints.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--qpos", type=Path, required=True)
    parser.add_argument("--commands", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(read_jsonl(args.episodes), read_jsonl(args.qpos), read_jsonl(args.commands))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
