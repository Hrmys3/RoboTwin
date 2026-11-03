#!/usr/bin/env python3
"""Continue the square-bread LoRA adapter on all 50 local bread demonstrations."""

import hashlib
import json
from pathlib import Path

import finetune_sidney_pi05 as prior
import torch
from lerobot.configs import parser
from lerobot.configs.train import TrainPipelineConfig

ROOT = prior.ROOT
PARENT_ADAPTER = (
    ROOT
    / "outputs/sidney_pi05_bread_square_lora_652/checkpoints/005216/pretrained_model"
)
SCENES = ROOT / "data/demo_clean/place_bread_basket/aloha_agilex/scene_info.json"
ACCUMULATION_STEPS = 8


def install_trainable_adapter(train_module):
    from peft import PeftModel

    original_make_policy = train_module.make_policy

    def make_trainable_policy(*args, **kwargs):
        policy = original_make_policy(*args, **kwargs)
        if not isinstance(policy, PeftModel):
            raise TypeError(f"Expected PeftModel from parent adapter, got {type(policy)}")
        trainable = 0
        for name, parameter in policy.named_parameters():
            parameter.requires_grad_("lora_" in name)
            if parameter.requires_grad:
                trainable += parameter.numel()
        if trainable == 0:
            raise RuntimeError("No LoRA adapter parameters were enabled for training")
        print(f"[PARENT ADAPTER] loaded={PARENT_ADAPTER}; trainable_parameters={trainable}", flush=True)
        return policy

    train_module.make_policy = make_trainable_policy

    original_save_checkpoint = train_module.save_checkpoint

    def save_adapter_with_config(*args, **kwargs):
        original_save_checkpoint(*args, **kwargs)
        checkpoint_dir = kwargs.get("checkpoint_dir", args[0] if args else None)
        policy = kwargs.get("policy", args[3] if len(args) > 3 else None)
        if checkpoint_dir is None or policy is None:
            raise RuntimeError("Cannot record the continued adapter's policy config")
        policy.config.save_pretrained(Path(checkpoint_dir) / "pretrained_model")

    train_module.save_checkpoint = save_adapter_with_config


def scene_counts():
    scenes = json.loads(SCENES.read_text(encoding="utf-8"))
    if len(scenes) != 50:
        raise RuntimeError(f"Expected 50 annotated bread episodes, found {len(scenes)}")
    counts = {}
    for episode in scenes.values():
        for key in ("{B}", "{C}"):
            asset = episode["info"].get(key)
            if asset:
                counts[asset] = counts.get(asset, 0) + 1
    expected = {f"075_bread/base{i}" for i in (0, 1, 3, 5, 6)}
    if set(counts) != expected:
        raise RuntimeError(f"Bread assets differ from audited task: {counts}")
    return dict(sorted(counts.items()))


@parser.wrap()
def main(cfg: TrainPipelineConfig) -> None:
    if Path(cfg.policy.pretrained_path).resolve() != PARENT_ADAPTER.resolve():
        raise ValueError("Expected the completed square-bread LoRA adapter as parent")
    if Path(cfg.dataset.root).resolve() != prior.SOURCE_DATASET.resolve():
        raise ValueError("Expected the validated local 50-demo LeRobot dataset")
    if cfg.dataset.episodes is not None:
        raise ValueError("All 50 episodes must be included")
    if not cfg.policy.use_peft or cfg.peft is not None or cfg.resume:
        raise ValueError("Load the existing PEFT adapter without wrapping it again or resuming optimizer state")
    if cfg.steps % ACCUMULATION_STEPS:
        raise ValueError("steps must be divisible by eight microbatches per optimizer update")
    if not (PARENT_ADAPTER / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(PARENT_ADAPTER / "adapter_model.safetensors")

    output_dir = Path(cfg.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite prior output: {output_dir}")
    cfg.output_dir = output_dir
    assets = scene_counts()

    from lerobot.scripts import lerobot_train as train_module

    prior._install_checkpoint_processor_override(train_module)
    prior._install_gradient_accumulation(train_module, ACCUMULATION_STEPS)
    install_trainable_adapter(train_module)

    print(f"[DATASET] all 50 episodes / 11962 frames; assets={assets}", flush=True)
    print(f"[TRAIN] micro_steps={cfg.steps}; optimizer_updates={cfg.steps // ACCUMULATION_STEPS}", flush=True)
    train_module.train(cfg)

    last = output_dir / "checkpoints/last/pretrained_model"
    if not (last / "adapter_model.safetensors").is_file():
        raise RuntimeError(f"Adapter missing after training: {last}")
    prior._package_tokenizer(output_dir)
    from safetensors.torch import load_file

    source_norm = load_file(prior.SOURCE_NORMALIZER, device="cpu")
    saved_norm_files = list(last.glob("*normalizer_processor*.safetensors"))
    if not saved_norm_files:
        raise RuntimeError("Saved normalizer is missing")
    saved_norm = load_file(saved_norm_files[0], device="cpu")
    normalizer_matches = source_norm.keys() == saved_norm.keys() and all(
        torch.equal(source_norm[key].reshape(-1), saved_norm[key].reshape(-1))
        for key in source_norm
    )
    if not normalizer_matches:
        raise RuntimeError("Continued checkpoint normalizer differs from source model")

    manifest = {
        "parent_adapter": str(PARENT_ADAPTER),
        "parent_adapter_sha256": prior._sha256(PARENT_ADAPTER / "adapter_model.safetensors"),
        "base_model": str(prior.SOURCE_MODEL),
        "base_model_sha256": prior._sha256(prior.SOURCE_MODEL / "model.safetensors"),
        "dataset": str(prior.SOURCE_DATASET),
        "dataset_episodes": 50,
        "dataset_frames": 11962,
        "bread_asset_counts": assets,
        "micro_steps": cfg.steps,
        "optimizer_updates": cfg.steps // ACCUMULATION_STEPS,
        "effective_batch_size": cfg.batch_size * ACCUMULATION_STEPS,
        "normalizer_values_match_base": normalizer_matches,
        "final_adapter": str(last / "adapter_model.safetensors"),
    }
    (output_dir / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[PASS] final adapter={last / 'adapter_model.safetensors'}", flush=True)


if __name__ == "__main__":
    main()
