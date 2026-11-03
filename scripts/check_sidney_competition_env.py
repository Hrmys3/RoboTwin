#!/usr/bin/env python3
"""Read-only preflight for the local Sidney training and competition-style eval stack."""

import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
BASE = Path("/home/catlab/pi05_models/official-e49e2ab6c11f-camera-map-v1")
DATA = Path("/home/catlab/robotwin-vla-miniloop/data/lerobot/RoboTwin-bread-demo-clean-local50-aloha_agilex-joint")
POLICY_PY = ROOT / "XPolicyLab/policy/Pi_05/openpi/.venv/bin/python"
SIM_PY = Path("/home/catlab/miniconda3/envs/RoboTwin/bin/python")
EVAL_CFG = ROOT / "configs/sidney_pi05_competition_local_eval.yml"
REQUIRED_BASE = (
    "model.safetensors",
    "config.json",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
    "policy_preprocessor_step_3_normalizer_processor.safetensors",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
)


def probe(python: Path, source: str) -> dict:
    result = subprocess.run(
        [str(python), "-c", source], capture_output=True, text=True, check=True
    )
    return json.loads(result.stdout)


def main() -> int:
    issues = []
    for name in REQUIRED_BASE:
        if not (BASE / name).is_file():
            issues.append(f"missing base component: {name}")
    for path in (DATA / "meta/info.json", POLICY_PY, SIM_PY):
        if not path.is_file():
            issues.append(f"missing local environment component: {path}")
    if issues:
        print(json.dumps({"ready": False, "issues": issues}, indent=2))
        return 1

    pre = json.loads((BASE / "policy_preprocessor.json").read_text())
    pre_text = json.dumps(pre)
    for key in ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb",
                "cam_high", "cam_left_wrist", "cam_right_wrist"):
        if key not in pre_text:
            issues.append(f"missing camera mapping key: {key}")
    model = json.loads((BASE / "config.json").read_text())
    if model.get("chunk_size") != 50 or model.get("n_action_steps") != 50:
        issues.append("base checkpoint does not specify chunk50 + q50")
    if model.get("input_features", {}).get("observation.state", {}).get("shape") != [14]:
        issues.append("base checkpoint does not expect a 14-dimensional state")
    if model.get("output_features", {}).get("action", {}).get("shape") != [14]:
        issues.append("base checkpoint does not produce a 14-dimensional action")

    cfg = yaml.safe_load(EVAL_CFG.read_text())
    required = {
        "project_execute_steps": 50,
        "project_gripper_clip": False,
        "prompt_mode": "observation",
        "inference_seed_mode": "per_query",
    }
    for key, expected in required.items():
        if cfg.get(key) != expected:
            issues.append(f"competition protocol mismatch: {key}")
    if any(cfg.get(key) for key in ("clip_to_demo_range", "max_arm_step_rad")):
        issues.append("competition protocol must not apply arm clipping")
    if Path(cfg["model_path"]).resolve() != BASE:
        issues.append("evaluation config is not using the pinned Sidney base")

    policy = probe(POLICY_PY, "import json,sys,torch,lerobot,transformers,peft,av; print(json.dumps({'python':sys.version.split()[0], 'torch':torch.__version__, 'lerobot':lerobot.__version__, 'transformers':transformers.__version__, 'peft':peft.__version__, 'pyav':av.__version__, 'cuda':torch.cuda.is_available()}))")
    simulator = probe(SIM_PY, "import json,sys,sapien; print(json.dumps({'python':sys.version.split()[0], 'sapien':sapien.__version__}))")
    seed_path = ROOT / "data/demo_clean/place_bread_basket/aloha_agilex/seed.txt"
    train_seeds = {int(value) for value in seed_path.read_text().split()} if seed_path.is_file() else set()
    fixed_seeds = {2, 3, 4, 8, 11}
    report = {
        "ready_for_local_protocol_check": not issues,
        "official_image_verified": False,
        "official_scoring_verified": False,
        "policy_environment": policy,
        "simulator_environment": simulator,
        "fixed_eval_seeds_overlapping_old_training": sorted(fixed_seeds & train_seeds),
        "issues": issues,
    }
    print(json.dumps(report, indent=2))
    return int(bool(issues))


if __name__ == "__main__":
    sys.exit(main())
