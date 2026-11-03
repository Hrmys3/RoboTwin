#!/usr/bin/env python3
"""Fine-tune the pinned Sidney RoboTwin PI05 checkpoint with local bread demos.

The training loop is LeRobot/PyTorch. It uses eight microbatches per optimizer
update, restores the checkpoint's saved normalizer/unnormalizer, and saves a
standalone LoRA adapter checkpoint without changing the source model directory.
"""

import dataclasses
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _install_isolated_transformers_patch() -> Path:
    """Apply OpenPI's pinned Transformers overlay in /tmp, never in uv's cache."""
    spec = importlib.util.find_spec("transformers")
    if spec is None or spec.origin is None:
        raise RuntimeError("Transformers is not installed in the active Python environment")
    source_package = Path(spec.origin).resolve().parent
    patch_root = (
        ROOT
        / "XPolicyLab/policy/Pi_05/openpi/src/openpi/models_pytorch/transformers_replace"
    )
    overlay_root = Path(tempfile.gettempdir()) / "robotwin-pi05-transformers-4.53.2-overlay"
    target_package = overlay_root / "transformers"
    if not (target_package / "__init__.py").is_file():
        shutil.copytree(source_package, target_package, copy_function=shutil.copy2, dirs_exist_ok=True)
    for source in patch_root.rglob("*"):
        if source.is_file():
            target = target_package / source.relative_to(patch_root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    sys.path.insert(0, str(overlay_root))
    import transformers
    from transformers.models.siglip import check

    if transformers.__version__ != "4.53.2" or not check.check_whether_transformers_replace_is_installed_correctly():
        raise RuntimeError(
            "OpenPI PI05 requires Transformers 4.53.2 with its transformers_replace overlay"
        )
    return overlay_root


TRANSFORMERS_OVERLAY = _install_isolated_transformers_patch()

import torch

from lerobot.configs import parser
from lerobot.configs.train import TrainPipelineConfig
from lerobot.utils.import_utils import register_third_party_plugins
import lerobot.policies.pi05.configuration_pi05  # noqa: F401 -- register the PI05 config choice

register_third_party_plugins()


SOURCE_MODEL = Path(
    "/home/catlab/pi05_models/official-e49e2ab6c11f-camera-map-v1"
)
SOURCE_DATASET = Path(
    "/home/catlab/robotwin-vla-miniloop/data/lerobot/"
    "RoboTwin-bread-demo-clean-local50-aloha_agilex-joint"
)
ACCUMULATION_STEPS = 8
EXPECTED_EPISODES = [
    1, 2, 5, 9, 10, 15, 16, 17, 18, 19, 24,
    27, 30, 32, 33, 36, 40, 41, 43, 44, 47, 49,
]
SOURCE_NORMALIZER = (
    SOURCE_MODEL / "policy_preprocessor_step_3_normalizer_processor.safetensors"
)
SOURCE_TOKENIZER_MODEL = Path(
    "/home/catlab/.cache/openpi/big_vision/paligemma_tokenizer.model"
)


def _prepare_processor_compat_dir() -> Path:
    """Make a temp processor copy without obsolete, explicitly disabled steps."""
    target_dir = Path(tempfile.gettempdir()) / "robotwin-sidney-pi05-processors-lerobot044"
    target_dir.mkdir(parents=True, exist_ok=True)
    if not SOURCE_TOKENIZER_MODEL.is_file():
        raise FileNotFoundError(f"Cached PaliGemma tokenizer not found: {SOURCE_TOKENIZER_MODEL}")
    tokenizer_dir = target_dir / "paligemma_tokenizer"
    from transformers import AutoTokenizer, GemmaTokenizer
    import sentencepiece

    tokenizer = GemmaTokenizer(vocab_file=str(SOURCE_TOKENIZER_MODEL), padding_side="right")
    tokenizer.save_pretrained(tokenizer_dir)
    local_tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    sp_tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(SOURCE_TOKENIZER_MODEL))
    for prompt in (
        "Task: Pick up the bread on the table and place it in the basket.",
        "Task: Pick up bread, State: 1 2 3 4;\nAction: ",
    ):
        expected = sp_tokenizer.encode(prompt, out_type=int)
        actual = local_tokenizer.encode(prompt, add_special_tokens=False)
        if actual != expected:
            raise RuntimeError("Local Gemma tokenizer does not match cached PaliGemma token IDs")
    if len(local_tokenizer) != sp_tokenizer.vocab_size():
        raise RuntimeError("Local Gemma tokenizer vocabulary size differs from PaliGemma SentencePiece")

    disabled_steps = {
        "relative_actions_processor",
        "absolute_actions_processor",
    }
    for filename in ("policy_preprocessor.json", "policy_postprocessor.json"):
        source = SOURCE_MODEL / filename
        config = json.loads(source.read_text(encoding="utf-8"))
        retained = []
        for step in config["steps"]:
            if step["registry_name"] in disabled_steps:
                if step.get("config", {}).get("enabled") is not False:
                    raise RuntimeError(
                        f"Refusing to remove active processor step {step['registry_name']}"
                    )
                continue
            if step["registry_name"] == "tokenizer_processor":
                step["config"]["tokenizer_name"] = str(tokenizer_dir)
            retained.append(step)
        config["steps"] = retained
        (target_dir / filename).write_text(
            json.dumps(config, indent=2) + "\n", encoding="utf-8"
        )
    for state_file in SOURCE_MODEL.glob("policy_*processor*.safetensors"):
        shutil.copy2(state_file, target_dir / state_file.name)
    return target_dir


def _package_tokenizer(output_dir: Path) -> Path:
    """Bundle the verified tokenizer beside each saved checkpoint processor."""
    source_dir = (
        Path(tempfile.gettempdir())
        / "robotwin-sidney-pi05-processors-lerobot044"
        / "paligemma_tokenizer"
    )
    output_tokenizer = output_dir / "paligemma_tokenizer"
    shutil.copytree(source_dir, output_tokenizer, dirs_exist_ok=True)
    for processor_json in output_dir.glob(
        "checkpoints/*/pretrained_model/policy_preprocessor.json"
    ):
        config = json.loads(processor_json.read_text(encoding="utf-8"))
        for step in config.get("steps", []):
            if step.get("registry_name") == "tokenizer_processor":
                step["config"]["tokenizer_name"] = str(output_tokenizer.resolve())
        processor_json.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return output_tokenizer


def _install_checkpoint_processor_override(train_module: Any) -> None:
    """Keep Sidney's saved normalization; only adapt inputs already in camera order."""
    original_factory = train_module.make_pre_post_processors
    processor_dir = _prepare_processor_compat_dir()

    def factory_with_source_stats(policy_cfg, pretrained_path=None, **kwargs):
        if pretrained_path:
            pre = dict(kwargs.get("preprocessor_overrides") or {})
            post = dict(kwargs.get("postprocessor_overrides") or {})
            # The stock training entrypoint supplies both data stats and
            # normalization modes from its default policy config. Remove those
            # overrides so the saved Sidney processor config and state load as-is.
            pre.pop("normalizer_processor", None)
            post.pop("unnormalizer_processor", None)
            # The LeRobot dataset already contains Sidney's cam_* keys.
            pre["rename_observations_processor"] = {"rename_map": {}}
            kwargs["preprocessor_overrides"] = pre
            kwargs["postprocessor_overrides"] = post
        return original_factory(policy_cfg, pretrained_path=processor_dir, **kwargs)

    train_module.make_pre_post_processors = factory_with_source_stats


def _install_square_episode_sampler(train_module) -> None:
    """Load the dataset once without decoding images for episode index mapping."""
    from torch.utils.data import Sampler

    original_make_dataset = train_module.make_dataset
    original_data_loader = train_module.torch.utils.data.DataLoader

    class SquareEpisodeSampler(Sampler[int]):
        def __init__(self, indices: list[int]):
            self.indices = indices

        def __iter__(self):
            order = torch.randperm(len(self.indices)).tolist()
            return iter(self.indices[index] for index in order)

        def __len__(self):
            return len(self.indices)

    def make_full_dataset(config):
        # LeRobot's built-in episodes= selection decodes every image while
        # building its absolute-to-relative row map. Load all rows efficiently,
        # then filter training samples with the sampler below.
        full_dataset_config = dataclasses.replace(config.dataset, episodes=None)
        full_config = dataclasses.replace(config, dataset=full_dataset_config)
        dataset = original_make_dataset(full_config)
        selected_ranges = []
        selected_frames = 0
        for episode in dataset.meta.episodes:
            episode_index = int(episode["episode_index"])
            if episode_index in EXPECTED_EPISODES:
                start = int(episode["dataset_from_index"])
                end = int(episode["dataset_to_index"])
                selected_ranges.append((start, end))
                selected_frames += end - start
        if len(selected_ranges) != len(EXPECTED_EPISODES):
            raise RuntimeError(
                f"Expected {len(EXPECTED_EPISODES)} selected episodes, found {len(selected_ranges)}"
            )
        dataset._square_demo_ranges = selected_ranges
        dataset._square_demo_frames = selected_frames
        return dataset

    class FilteredDataLoader(original_data_loader):
        def __init__(self, dataset, *args, **kwargs):
            if getattr(dataset, "_square_demo_ranges", None):
                indices = [
                    index
                    for start, end in dataset._square_demo_ranges
                    for index in range(start, end)
                ]
                kwargs.pop("shuffle", None)
                kwargs["sampler"] = SquareEpisodeSampler(indices)
                print(
                    f"[SAMPLER] episodes={len(dataset._square_demo_ranges)}; frames={len(indices)}",
                    flush=True,
                )
            super().__init__(dataset, *args, **kwargs)

    train_module.make_dataset = make_full_dataset
    train_module.torch.utils.data.DataLoader = FilteredDataLoader


def _install_recorded_lora(train_module: Any) -> None:
    """Use PI05's built-in targets with the rank/alpha/dropout from prior runs."""
    from peft import LoraConfig
    from lerobot.policies.pretrained import PreTrainedPolicy

    original_wrap = PreTrainedPolicy.wrap_with_peft

    def wrap_with_recorded_lora(self, peft_config=None, peft_cli_overrides=None):
        targets = self._get_default_peft_targets()
        config = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            target_modules=targets["target_modules"],
            modules_to_save=[],
        )
        return original_wrap(self, peft_config=config)

    PreTrainedPolicy.wrap_with_peft = wrap_with_recorded_lora


def _install_gradient_accumulation(train_module, accumulation_steps: int) -> None:
    """Accumulate microbatches before stepping optimizer/scheduler once."""
    if accumulation_steps < 1:
        raise ValueError("accumulation_steps must be positive")
    state = {"micro_step": 0}

    def update_policy(
        train_metrics,
        policy,
        batch,
        optimizer,
        grad_clip_norm,
        accelerator,
        lr_scheduler=None,
        lock=None,
        rabc_weights_provider=None,
    ):
        if rabc_weights_provider is not None:
            raise ValueError("This run does not enable RA-BC weighting")
        start_time = time.perf_counter()
        policy.train()
        with accelerator.autocast():
            loss, output_dict = policy.forward(batch)
        accelerator.backward(loss / accumulation_steps)

        state["micro_step"] += 1
        grad_norm_value = 0.0
        if state["micro_step"] % accumulation_steps == 0:
            if grad_clip_norm > 0:
                grad_norm = accelerator.clip_grad_norm_(policy.parameters(), grad_clip_norm)
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    policy.parameters(), float("inf"), error_if_nonfinite=False
                )
            with lock if lock is not None else nullcontext():
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if lr_scheduler is not None:
                lr_scheduler.step()
            if hasattr(grad_norm, "item"):
                grad_norm_value = grad_norm.item()
            else:
                grad_norm_value = float(grad_norm)

        train_metrics.loss = loss.detach().item()
        train_metrics.grad_norm = grad_norm_value
        train_metrics.lr = optimizer.param_groups[0]["lr"]
        train_metrics.update_s = time.perf_counter() - start_time
        return train_metrics, output_dict

    train_module.update_policy = update_policy


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@parser.wrap()
def main(cfg: TrainPipelineConfig) -> None:
    if not SOURCE_MODEL.is_dir() or not (SOURCE_MODEL / "model.safetensors").is_file():
        raise FileNotFoundError(f"Pinned Sidney model not found: {SOURCE_MODEL}")
    if not SOURCE_NORMALIZER.is_file():
        raise FileNotFoundError(f"Sidney normalizer not found: {SOURCE_NORMALIZER}")
    if not SOURCE_DATASET.is_dir():
        raise FileNotFoundError(f"LeRobot training dataset not found: {SOURCE_DATASET}")
    if Path(cfg.policy.pretrained_path).resolve() != SOURCE_MODEL.resolve():
        raise ValueError("policy.pretrained_path must point to the pinned Sidney checkpoint")
    if Path(cfg.dataset.root).resolve() != SOURCE_DATASET.resolve():
        raise ValueError("dataset.root must point to the validated local bread dataset")
    if list(cfg.dataset.episodes or []) != EXPECTED_EPISODES:
        raise ValueError("dataset.episodes must be the audited 22 square-bread episodes")
    if cfg.steps % ACCUMULATION_STEPS:
        raise ValueError(
            f"steps={cfg.steps} must be divisible by accumulation={ACCUMULATION_STEPS}"
        )
    if cfg.peft is None:
        raise ValueError("PEFT must be enabled for this LoRA fine-tuning run")
    if cfg.resume:
        raise ValueError("This experiment must initialize from the original Sidney weights")
    if cfg.policy.push_to_hub:
        raise ValueError("Hub upload is disabled for this local experiment")

    output_dir = Path(cfg.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing run: {output_dir}")
    cfg.output_dir = output_dir
    optimizer_updates = cfg.steps // ACCUMULATION_STEPS

    from lerobot.scripts import lerobot_train as train_module

    _install_checkpoint_processor_override(train_module)
    _install_recorded_lora(train_module)
    _install_gradient_accumulation(train_module, ACCUMULATION_STEPS)
    _install_square_episode_sampler(train_module)

    print(f"[SOURCE_MODEL] {SOURCE_MODEL}", flush=True)
    print(f"[TRANSFORMERS_OVERLAY] {TRANSFORMERS_OVERLAY}", flush=True)
    print(f"[SOURCE_SHA256] {_sha256(SOURCE_MODEL / 'model.safetensors')}", flush=True)
    print(f"[DATASET] {SOURCE_DATASET}", flush=True)
    print(f"[EPISODES] {len(EXPECTED_EPISODES)} square-bread episodes", flush=True)
    print(
        f"[TRAIN] micro_steps={cfg.steps}; optimizer_updates={optimizer_updates}; "
        f"batch={cfg.batch_size}; accumulation={ACCUMULATION_STEPS}",
        flush=True,
    )
    print("[ACTIONS] absolute joint targets; no second delta transform", flush=True)
    print("[PROCESSORS] checkpoint normalization retained; camera rename disabled for cam_* data", flush=True)
    train_module.train(cfg)

    last = output_dir / "checkpoints" / "last" / "pretrained_model"
    if not last.is_dir():
        raise RuntimeError(f"Training completed without final model directory: {last}")
    output_tokenizer = _package_tokenizer(output_dir)
    adapter_file = last / "adapter_model.safetensors"
    if not adapter_file.is_file():
        adapter_file = last / "model.safetensors"
    if not adapter_file.is_file():
        raise RuntimeError(f"No model/adapter weights saved under {last}")

    candidates = list(last.glob("*normalizer_processor*.safetensors"))
    if not candidates:
        raise RuntimeError(f"No saved preprocessor normalizer found under {last}")
    source_norm_hash = _sha256(SOURCE_NORMALIZER)
    saved_norm_hashes = {path.name: _sha256(path) for path in candidates}
    from safetensors.torch import load_file

    source_norm_state = load_file(SOURCE_NORMALIZER, device="cpu")
    saved_norm_state = load_file(candidates[0], device="cpu")
    norm_values_match = source_norm_state.keys() == saved_norm_state.keys() and all(
        torch.equal(source_norm_state[key].reshape(-1), saved_norm_state[key].reshape(-1))
        for key in source_norm_state
    )
    if not norm_values_match:
        raise RuntimeError(
            "Saved checkpoint normalizer values differ from the Sidney source; "
            "inspect the saved processors before evaluation"
        )

    manifest = {
        "source_model": str(SOURCE_MODEL),
        "source_model_revision": "e49e2ab6c11f07511573b67261bd129e88d0a416",
        "source_model_sha256": _sha256(SOURCE_MODEL / "model.safetensors"),
        "dataset_root": str(SOURCE_DATASET),
        "dataset_episodes": EXPECTED_EPISODES,
        "dataset_frames_all": 11962,
        "sampler": "uniform random frame sampling over the selected square-bread episodes",
        "target_assets": ["075_bread/base1", "075_bread/base5"],
        "action_representation": "absolute joint targets",
        "normalizer_sha256": source_norm_hash,
        "saved_normalizer_sha256": saved_norm_hashes,
        "normalizer_values_match_source": norm_values_match,
        "tokenizer_source": str(SOURCE_TOKENIZER_MODEL),
        "tokenizer_sha256": _sha256(SOURCE_TOKENIZER_MODEL),
        "tokenizer_output_dir": str(output_tokenizer),
        "lora": {"rank": 8, "alpha": 16, "dropout": 0.0},
        "lora_targets": "PI05Policy default: expert q/v projections and action projections",
        "batch_size": cfg.batch_size,
        "gradient_accumulation_steps": ACCUMULATION_STEPS,
        "effective_batch_size": cfg.batch_size * ACCUMULATION_STEPS,
        "micro_steps": cfg.steps,
        "optimizer_updates": optimizer_updates,
        "output_dir": str(output_dir),
    }
    (output_dir / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[PASS] adapter={adapter_file}", flush=True)
    print("[PASS] normalizer tensor values match Sidney source", flush=True)
    print(f"[MANIFEST] {output_dir / 'experiment_manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
