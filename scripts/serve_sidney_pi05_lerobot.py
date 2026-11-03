#!/usr/bin/env python3
"""Serve the Sidney LeRobot/PEFT PI05 adapter through RoboTwin's WS protocol.

This is an evaluation-only bridge. It installs a Model implementation into
RoboTwin's existing PI05 server process and leaves the normal OpenPI model
loader untouched.
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
TRAINING_SCRIPT_DIR = ROOT / "scripts"
PROJECT = Path("/home/catlab/robotwin-vla-miniloop")
DATA_ROOT = PROJECT / "data" / "lerobot"
REPO_ID = "RoboTwin-bread-demo-clean-local50-aloha_agilex-joint"
PROMPT = "Pick up the bread on the table and place it in the basket."


class SidneyAdapterModel:
    """RoboTwin's model interface backed by a LeRobot PI05 PEFT checkpoint."""

    def __init__(self, model_cfg: dict[str, Any]):
        sys.path.insert(0, str(TRAINING_SCRIPT_DIR))
        # Reuse the exact Transformers overlay and LeRobot plugin registration
        # verified during fine-tuning; importing this module does not train.
        import finetune_sidney_pi05  # noqa: F401

        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
        from lerobot.policies.factory import make_policy, make_pre_post_processors
        from XPolicyLab.utils.process_data import get_robot_action_dim_info

        self.task_name = model_cfg["task_name"]
        self.action_type = model_cfg.get("action_type", "joint")
        if self.action_type != "joint":
            raise ValueError("Sidney adapter checkpoint was trained for joint actions")
        self.robot_action_dim_info = get_robot_action_dim_info(model_cfg["env_cfg_type"])
        self.execute_steps = int(model_cfg.get("project_execute_steps", 25))
        if not 1 <= self.execute_steps <= 50:
            raise ValueError("project_execute_steps must be in [1, 50]")
        self.max_arm_step_rad = model_cfg.get("max_arm_step_rad")
        if self.max_arm_step_rad is not None:
            self.max_arm_step_rad = float(self.max_arm_step_rad)
            if not 0.0 < self.max_arm_step_rad <= 1.0:
                raise ValueError("max_arm_step_rad must be in (0, 1]")
        self.clip_to_demo_range = bool(model_cfg.get("clip_to_demo_range", False))
        self.gripper_clip = bool(model_cfg.get("project_gripper_clip", True))
        self.inference_seed_mode = model_cfg.get("inference_seed_mode", "episode")
        if self.inference_seed_mode not in {"episode", "per_query"}:
            raise ValueError("inference_seed_mode must be 'episode' or 'per_query'")
        self.prompt_mode = model_cfg.get("prompt_mode", "fixed")
        if self.prompt_mode not in {"fixed", "observation"}:
            raise ValueError("prompt_mode must be 'fixed' or 'observation'")
        self.inference_repeat = int(model_cfg.get("inference_repeat", 0))
        if self.inference_repeat < 0:
            raise ValueError("inference_repeat must be nonnegative")
        self.demo_range_margin_rad = float(model_cfg.get("demo_range_margin_rad", 0.0))
        if self.demo_range_margin_rad < 0:
            raise ValueError("demo_range_margin_rad must be nonnegative")
        self.arm_action_indices = np.asarray([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12])
        self.trace_path = Path(model_cfg.get("stability_trace", "/tmp/sidney-pi05-stability.jsonl"))
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self.trace_path.write_text("", encoding="utf-8")
        self._query = 0
        self._case_seed: int | None = None
        self._case_instruction: str | None = None
        self._observation: dict[str, Any] | None = None
        self._latest_env_idx_list = [0]

        checkpoint = Path(model_cfg["model_path"]).resolve()
        is_adapter = (checkpoint / "adapter_model.safetensors").is_file()
        if not is_adapter and not (checkpoint / "model.safetensors").is_file():
            raise FileNotFoundError(f"No PI05 base or PEFT adapter weights under {checkpoint}")
        os.environ["HF_LEROBOT_HOME"] = str(DATA_ROOT)
        cfg = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
        cfg.pretrained_path = str(checkpoint)
        cfg.device = "cuda"
        metadata = LeRobotDatasetMetadata(repo_id=REPO_ID, root=DATA_ROOT / REPO_ID)
        self.demo_arm_min = np.asarray(metadata.stats["action"]["min"], dtype=np.float32)[self.arm_action_indices]
        self.demo_arm_max = np.asarray(metadata.stats["action"]["max"], dtype=np.float32)[self.arm_action_indices]
        self.policy = make_policy(cfg, ds_meta=metadata).eval()
        if is_adapter:
            self.preprocessor, self.postprocessor = make_pre_post_processors(
                cfg, pretrained_path=str(checkpoint)
            )
        else:
            processor_dir = finetune_sidney_pi05._prepare_processor_compat_dir()
            self.preprocessor, self.postprocessor = make_pre_post_processors(
                cfg,
                pretrained_path=str(processor_dir),
                preprocessor_overrides={"rename_observations_processor": {"rename_map": {}}},
            )
        self.model = self.policy
        print(
            f"[SIDNEY LEROBOT READY] checkpoint={checkpoint}; adapter={is_adapter}; "
            f"execute_steps={self.execute_steps}; trace={self.trace_path}",
            flush=True,
        )

    def update_obs(self, obs: dict[str, Any]) -> None:
        self._observation = obs
        self._latest_env_idx_list = [obs.get("env_idx", 0)]

    def prepare_case(self, case_meta: dict[str, Any]) -> dict[str, Any]:
        """Reset stochastic PI05 action sampling for reproducible paired trials."""
        import random
        import torch

        seed = int(case_meta["seed"])
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self._case_seed = seed
        self._case_instruction = case_meta.get("instruction")
        self._query = 0
        print(f"[CASE] seed={seed}; task={case_meta.get('task_name')}", flush=True)
        return {"seed": seed}

    def update_obs_batch(self, obs_list: list[dict[str, Any]]) -> None:
        if len(obs_list) != 1:
            raise ValueError("This evaluation bridge currently supports one simulator env")
        self.update_obs(obs_list[0])

    def get_action(self, **kwargs):
        return self.get_action_batch(env_idx_list=self._latest_env_idx_list, **kwargs)[0]

    def get_action_batch(self, env_idx_list=None, **kwargs):
        import torch
        from XPolicyLab.utils.process_data import pack_robot_state, unpack_robot_state

        if self._observation is None:
            raise RuntimeError("update_obs() must be called before get_action_batch()")
        env_idx_list = env_idx_list or self._latest_env_idx_list
        if len(env_idx_list) != 1:
            raise ValueError("This evaluation bridge currently supports one simulator env")

        obs = self._observation
        if self.prompt_mode == "observation":
            prompt = obs.get("instruction") or self._case_instruction
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("Competition evaluation requires a nonempty scene instruction")
        else:
            prompt = PROMPT
        inference_seed = None
        if self.inference_seed_mode == "per_query":
            if self._case_seed is None:
                raise RuntimeError("prepare_case() must run before per-query sampling")
            import random

            inference_seed = (
                10000000 + self._case_seed * 100
                + self.inference_repeat * 1000000000 + self._query
            )
            random.seed(inference_seed)
            np.random.seed(inference_seed % (2**32))
            torch.manual_seed(inference_seed)
            torch.cuda.manual_seed_all(inference_seed)
        if "images" in obs and "state" in obs:
            state = np.asarray(obs["state"], dtype=np.float32)
            images = obs["images"]
            camera_values = {
                "cam_high": images["cam_high"],
                "cam_left_wrist": images["cam_left_wrist"],
                "cam_right_wrist": images["cam_right_wrist"],
            }
        else:
            state = pack_robot_state(
                obs, "joint", self.robot_action_dim_info, source_type="obs"
            ).astype(np.float32)
            from XPolicyLab.policy.Pi_05.model import extract_image

            camera_values = {
                "cam_high": extract_image(obs, ["cam_high", "cam_head", "head_camera", "top_camera"]),
                "cam_left_wrist": extract_image(obs, ["cam_left_wrist", "left_camera", "left_wrist", "wrist_left"]),
                "cam_right_wrist": extract_image(obs, ["cam_right_wrist", "right_camera", "right_wrist", "wrist_right"]),
            }

        batch: dict[str, Any] = {
            "observation.state": torch.from_numpy(state).unsqueeze(0),
            "task": [prompt],
        }
        for name, image in camera_values.items():
            value = np.asarray(image)
            if value.ndim != 3:
                raise ValueError(f"Camera {name} must be a 3D image, got {value.shape}")
            if value.shape[-1] in (1, 3):
                value = np.transpose(value, (2, 0, 1))
            if value.shape[0] != 3:
                raise ValueError(f"Camera {name} must have three channels, got {value.shape}")
            image_tensor = torch.from_numpy(np.ascontiguousarray(value))
            if image_tensor.dtype == torch.uint8:
                image_tensor = image_tensor.to(torch.float32).div_(255.0)
            else:
                image_tensor = image_tensor.to(torch.float32)
                if image_tensor.max() > 1.0:
                    image_tensor = image_tensor / 255.0
            batch[f"observation.images.{name}"] = image_tensor.unsqueeze(0)

        started = time.perf_counter()
        processed = self.preprocessor(batch)
        with torch.inference_mode():
            normalized_actions = self.policy.predict_action_chunk(processed)
        if normalized_actions.shape != (1, 50, 14):
            raise RuntimeError(f"Unexpected predicted action shape {tuple(normalized_actions.shape)}")
        actions = self.postprocessor(normalized_actions[0].detach().cpu())
        if isinstance(actions, dict):
            actions = actions.get("action")
        actions = np.asarray(actions.detach().cpu() if hasattr(actions, "detach") else actions)
        if actions.shape != (50, 14) or not np.isfinite(actions).all():
            raise RuntimeError(f"Invalid absolute action chunk: {actions.shape}")

        returned = actions[: self.execute_steps].copy()
        if self.gripper_clip:
            returned[:, [6, 13]] = np.clip(returned[:, [6, 13]], 0.0, 1.0)
        arm_indices = self.arm_action_indices
        raw_returned_arm = returned[:, arm_indices].copy()
        if self.clip_to_demo_range:
            returned[:, arm_indices] = np.clip(
                returned[:, arm_indices],
                self.demo_arm_min - self.demo_range_margin_rad,
                self.demo_arm_max + self.demo_range_margin_rad,
            )
        if self.max_arm_step_rad is not None:
            previous = state[arm_indices].copy()
            for step in range(len(returned)):
                target = returned[step, arm_indices]
                limited = previous + np.clip(
                    target - previous, -self.max_arm_step_rad, self.max_arm_step_rad
                )
                returned[step, arm_indices] = limited
                previous = limited
        summary = {
            "query": self._query,
            "seed": self._case_seed,
            "inference_seed": inference_seed,
            "instruction": prompt,
            "inference_seconds": time.perf_counter() - started,
            "execute_steps": self.execute_steps,
            "state": state.tolist(),
            "raw_action_min": actions.min(axis=0).tolist(),
            "raw_action_max": actions.max(axis=0).tolist(),
            "executed_first_action": returned[0].tolist(),
            "raw_first_arm_target_minus_state_max_abs": float(
                np.abs(raw_returned_arm[0] - state[arm_indices]).max()
            ),
            "arm_target_adjusted_elements": int(
                np.count_nonzero(np.abs(raw_returned_arm - returned[:, arm_indices]) > 1e-6)
            ),
            "raw_executed_arm_targets_outside_demo_range": int(
                np.count_nonzero(
                    (raw_returned_arm < self.demo_arm_min)
                    | (raw_returned_arm > self.demo_arm_max)
                )
            ),
            "applied_arm_targets_outside_demo_range": int(
                np.count_nonzero(
                    (returned[:, arm_indices] < self.demo_arm_min)
                    | (returned[:, arm_indices] > self.demo_arm_max)
                )
            ),
            "raw_executed_arm_targets_outside_safety_range": int(
                np.count_nonzero(
                    (raw_returned_arm < self.demo_arm_min - self.demo_range_margin_rad)
                    | (raw_returned_arm > self.demo_arm_max + self.demo_range_margin_rad)
                )
            ),
            "applied_arm_targets_outside_safety_range": int(
                np.count_nonzero(
                    (returned[:, arm_indices] < self.demo_arm_min - self.demo_range_margin_rad)
                    | (returned[:, arm_indices] > self.demo_arm_max + self.demo_range_margin_rad)
                )
            ),
            "clip_to_demo_range": self.clip_to_demo_range,
            "max_arm_step_rad": self.max_arm_step_rad,
            "first_arm_target_minus_state_max_abs": float(
                np.abs(returned[0, arm_indices] - state[arm_indices]).max()
            ),
            "executed_max_arm_step_delta": float(
                np.abs(np.diff(returned[:, arm_indices], axis=0)).max()
            ) if len(returned) > 1 else 0.0,
            "gripper_clipped": self.gripper_clip,
            "finite": True,
        }
        with self.trace_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(summary, allow_nan=False) + "\n")
        self._query += 1
        # The WS server's legacy API expects one action chunk per env. A
        # single-env get_action() unwraps this outer list and returns all
        # temporal action dictionaries in the chunk.
        return [
            unpack_robot_state(
                returned, "joint", self.robot_action_dim_info, source_type="obs"
            )
        ]

    def reset(self):
        self._observation = None
        self._latest_env_idx_list = [0]

    def reset_obsrvationwindows(self):
        self.reset()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=7)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["OPENPI_DATA_HOME"] = str(PROJECT / "pretrained" / "cache")
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    # Install the Transformers overlay before importing RoboTwin's Pi_05
    # module, which imports OpenPI and Transformers transitively.
    sys.path.insert(0, str(TRAINING_SCRIPT_DIR))
    import finetune_sidney_pi05  # noqa: F401

    import XPolicyLab.policy.Pi_05.model as pi05_model

    # The normal Pi_05 model stays unchanged on disk; this replacement only
    # exists in this process before the existing WS server instantiates it.
    pi05_model.Model = SidneyAdapterModel
    sys.path.insert(0, str(ROOT / "XPolicyLab"))
    server = runpy.run_path(str(ROOT / "XPolicyLab" / "setup_policy_server.py"))
    os.chdir(ROOT / "XPolicyLab")
    server["main"](cfg)


if __name__ == "__main__":
    main()
