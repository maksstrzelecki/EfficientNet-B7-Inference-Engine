"""Iterative magnitude pruning of EfficientNet-B7 with optional fine-tuning.

Implements an iterative pruning pipeline built on `torch-pruning`: each step
prunes a fixed fraction of channels by magnitude, optionally fine-tunes the
resulting model on ImageNetV2 to recover accuracy, and records every produced
checkpoint (raw and fine-tuned) together with its complexity metrics in a
`manifest.json` file for later benchmarking.
"""
import copy
import json
from pathlib import Path
import argparse

import torch
import torch.nn as nn
import torch_pruning as tp
from torchvision.models import EfficientNet_B7_Weights, efficientnet_b7

from finetune import finetune_model
from inference import get_inference_device

def prune_and_finetune_step(
    model: nn.Module,
    step_pruning_ratio: float = 0.15,
    epochs: int = 0,
    dataset_dir: str | Path = "data/imagenetv2",
    train_variant: str = "mixed",
    test_size: str = "small",
    test_variant: str = "mixed",
    batch_size: int = 8,
    grad_accum_steps: int = 2,
    lr: float = 1e-4,
    freeze_bn: bool = False,
    num_workers: int = 8,
    seed: int = 42,
) -> tuple[nn.Module, nn.Module | None, dict]:
    """Perform a single magnitude-pruning step with optional fine-tuning.

    Counts the model's MACs and parameters before pruning, applies one
    `MagnitudePruner` step that removes `step_pruning_ratio` of channels
    (rounded to multiples of 8, ignoring the classifier layer), and counts the
    complexity again. If `epochs` is greater than zero, the pruned model is
    fine-tuned via `finetune.finetune_model()` to recover accuracy.

    Args:
        model: The model to prune (modified in place).
        step_pruning_ratio: Multiplicative channel pruning ratio for this step
            (e.g. 0.15 removes 15% of channels per step).
        epochs: Number of fine-tuning epochs after pruning; 0 skips fine-tuning.
        dataset_dir: Root directory containing the ImageNetV2 dataset.
        train_variant: ImageNetV2 variant used for fine-tuning.
        test_size: Preset size of the held-out validation set excluded from training.
        test_variant: Variant of the held-out validation set.
        batch_size: Physical batch size for fine-tuning.
        grad_accum_steps: Gradient accumulation steps for fine-tuning.
        lr: Initial learning rate for fine-tuning.
        freeze_bn: Whether to freeze BatchNorm running statistics during fine-tuning.
        num_workers: Number of DataLoader worker processes for fine-tuning.
        seed: Random seed for reproducible fine-tuning.

    Returns:
        A tuple of (raw_model, finetuned_model, step_info) where:
        - raw_model is a CPU copy of the model right after pruning (before
          fine-tuning),
        - finetuned_model is the fine-tuned model, or None if epochs == 0,
        - step_info is a dict with 'step_pruning_ratio', 'params', 'macs', and
          'finetune_summary' (the fine-tuning summary or None).
    """
    device = next(model.parameters()).device
    model.eval()

    example_inputs = torch.randn(1, 3, 600, 600, device=device)
    base_macs, base_params = tp.utils.count_ops_and_params(model, example_inputs)

    importance = tp.importance.MagnitudeImportance(p=2)
    ignored_layers = [model.classifier]

    pruner = tp.pruner.MagnitudePruner(
        model=model,
        example_inputs=example_inputs,
        importance=importance,
        iterative_steps=1,
        pruning_ratio=step_pruning_ratio,
        ignored_layers=ignored_layers,
        round_to=8,
    )
    pruner.step()

    new_macs, new_params = tp.utils.count_ops_and_params(model, example_inputs)
    print(
        f"Pruned step ({step_pruning_ratio:.0%} target) | "
        f"Parameters: {base_params / 1e6:.2f} M -> {new_params / 1e6:.2f} M | "
        f"MACs: {base_macs / 1e9:.2f} GMACs -> {new_macs / 1e9:.2f} GMACs"
    )

    step_info = {
        "step_pruning_ratio": step_pruning_ratio,
        "params": int(new_params),
        "macs": int(new_macs),
        "finetune_summary": None,
    }

    if epochs == 0:
        return model, None, step_info

    raw_model = copy.deepcopy(model).cpu()
    finetuned_model, ft_summary = finetune_model(
        model=model,
        output_path=None,
        dataset_dir=dataset_dir,
        train_variant=train_variant,
        test_size=test_size,
        test_variant=test_variant,
        epochs=epochs,
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        lr=lr,
        freeze_bn=freeze_bn,
        num_workers=num_workers,
        seed=seed,
    )
    finetuned_model.eval()
    step_info["finetune_summary"] = ft_summary

    return raw_model, finetuned_model, step_info


def prune_model(
    output_dir: str | Path = "pruned_models",
    step_pruning_ratio: float = 0.15,
    num_steps: int = 5,
    epochs_per_step: int = 0,
    dataset_dir: str | Path = "data/imagenetv2",
    train_variant: str = "mixed",
    test_size: str = "small",
    test_variant: str = "mixed",
    batch_size: int = 8,
    grad_accum_steps: int = 2,
    lr: float = 1e-4,
    freeze_bn: bool = False,
    num_workers: int = 8,
    seed: int = 42,
) -> Path:
    """Run the full iterative pruning pipeline and save checkpoints plus a manifest.

    Loads a pretrained EfficientNet-B7, records its baseline complexity, and
    then repeats `num_steps` iterations of prune-then-optionally-fine-tune.
    After each step, the raw pruned model is always saved to disk; if
    fine-tuning was performed, the fine-tuned model is saved as well and becomes
    the input for the next step (otherwise the raw model continues the chain).
    `manifest.json` is rewritten after every step so it always reflects the
    latest state, listing the baseline complexity, the run configuration, and
    one entry per saved model with its parameter/MAC counts and reductions
    relative to the baseline.

    Args:
        output_dir: Directory where pruned checkpoints and manifest.json are saved.
        step_pruning_ratio: Multiplicative channel pruning ratio per step.
        num_steps: Number of iterative pruning steps.
        epochs_per_step: Fine-tuning epochs after each pruning step; 0 disables
            fine-tuning entirely.
        dataset_dir: Root directory containing the ImageNetV2 dataset.
        train_variant: ImageNetV2 variant used for fine-tuning.
        test_size: Preset size of the held-out validation set excluded from training.
        test_variant: Variant of the held-out validation set.
        batch_size: Physical batch size for fine-tuning.
        grad_accum_steps: Gradient accumulation steps for fine-tuning.
        lr: Initial learning rate for fine-tuning.
        freeze_bn: Whether to freeze BatchNorm running statistics during fine-tuning.
        num_workers: Number of DataLoader worker processes for fine-tuning.
        seed: Random seed for reproducibility.

    Returns:
        Path to the written manifest.json file.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"

    device = get_inference_device()
    model = efficientnet_b7(weights=EfficientNet_B7_Weights.DEFAULT).to(device).eval()

    example_inputs = torch.randn(1, 3, 600, 600, device=device)
    base_macs, base_params = tp.utils.count_ops_and_params(model, example_inputs)

    print(
        f"Baseline EfficientNet-B7 | Device: {device} | "
        f"Parameters: {base_params / 1e6:.2f} M | MACs: {base_macs / 1e9:.2f} GMACs"
    )

    models_manifest: list[dict] = []

    for step in range(1, num_steps + 1):
        print(f"\n=== Pruning Iteration [{step}/{num_steps}] ===")
        raw_model, finetuned_model, step_info = prune_and_finetune_step(
            model=model,
            step_pruning_ratio=step_pruning_ratio,
            epochs=epochs_per_step,
            dataset_dir=dataset_dir,
            train_variant=train_variant,
            test_size=test_size,
            test_variant=test_variant,
            batch_size=batch_size,
            grad_accum_steps=grad_accum_steps,
            lr=lr,
            freeze_bn=freeze_bn,
            num_workers=num_workers,
            seed=seed,
        )

        params = step_info["params"]
        macs = step_info["macs"]
        params_reduction = 1.0 - (params / base_params)
        macs_reduction = 1.0 - (macs / base_macs)

        raw_filename = f"step_{step:02d}_raw.pth"
        raw_path = out_dir / raw_filename
        torch.save(raw_model, raw_path)
        print(f"Saved raw model to: {raw_path}")

        models_manifest.append({
            "id": f"step_{step:02d}_raw",
            "step": step,
            "variant": "raw",
            "file": raw_filename,
            "step_pruning_ratio": step_pruning_ratio,
            "params": params,
            "macs": macs,
            "params_reduction": round(params_reduction, 4),
            "macs_reduction": round(macs_reduction, 4),
            "best_val_top1": None,
            "best_epoch": None,
        })

        if finetuned_model is not None:
            ft_filename = f"step_{step:02d}_ft.pth"
            ft_path = out_dir / ft_filename
            torch.save(finetuned_model, ft_path)
            print(f"Saved fine-tuned model to: {ft_path}")

            ft_summary = step_info["finetune_summary"] or {}
            models_manifest.append({
                "id": f"step_{step:02d}_ft",
                "step": step,
                "variant": "finetuned",
                "file": ft_filename,
                "step_pruning_ratio": step_pruning_ratio,
                "params": params,
                "macs": macs,
                "params_reduction": round(params_reduction, 4),
                "macs_reduction": round(macs_reduction, 4),
                "best_val_top1": ft_summary.get("best_val_top1"),
                "best_epoch": ft_summary.get("best_epoch"),
            })
            model = finetuned_model
        else:
            model = raw_model

        manifest_data = {
            "base_model": {
                "name": "efficientnet_b7",
                "params": int(base_params),
                "macs": int(base_macs),
            },
            "config": {
                "step_pruning_ratio": step_pruning_ratio,
                "num_steps": num_steps,
                "epochs_per_step": epochs_per_step,
                "train_variant": train_variant,
                "test_size": test_size,
                "test_variant": test_variant,
                "seed": seed,
            },
            "models": models_manifest,
        }
        manifest_path.write_text(
            json.dumps(manifest_data, indent=2),
            encoding="utf-8",
        )

    print(f"\nPruning finished. Manifest saved to: {manifest_path}")
    return manifest_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Iteratively prune EfficientNet-B7 with optional fine-tuning and manifest tracking."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("pruned_models"),
        help="Directory to save pruned checkpoints and manifest.json (default: pruned_models).",
    )
    parser.add_argument(
        "--step-pruning-ratio",
        type=float,
        default=0.1,
        help="Multiplicative channel pruning ratio per step (default: 0.1).",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=5,
        help="Number of iterative pruning steps (default: 5).",
    )
    parser.add_argument(
        "--epochs-per-step",
        type=int,
        default=0,
        help="Fine-tuning epochs after each step; 0 disables fine-tuning (default: 0).",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("data/imagenetv2"),
        help="Directory containing ImageNetV2 dataset (default: data/imagenetv2).",
    )
    parser.add_argument(
        "--train-variant",
        choices=["matched-frequency", "threshold-0.7", "top-images", "mixed"],
        default="mixed",
        help="ImageNetV2 variant used for training (default: mixed).",
    )
    parser.add_argument(
        "--test-size",
        choices=["single", "small", "medium", "full", "custom"],
        default="small",
        help="Test set preset size excluded from training (default: small).",
    )
    parser.add_argument(
        "--test-variant",
        choices=["matched-frequency", "threshold-0.7", "top-images", "mixed"],
        default="mixed",
        help="Test set variant excluded from training (default: mixed).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Physical batch size per forward pass (default: 4).",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=4,
        help="Gradient accumulation steps (default: 4).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Initial learning rate for AdamW (default: 1e-4).",
    )
    parser.add_argument(
        "--freeze-bn",
        action="store_true",
        help="Freeze BatchNorm2d running stats during fine-tuning.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="Number of DataLoader worker processes (default: 8).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )

    args = parser.parse_args()
    prune_model(
        output_dir=args.output_dir,
        step_pruning_ratio=args.step_pruning_ratio,
        num_steps=args.num_steps,
        epochs_per_step=args.epochs_per_step,
        dataset_dir=args.dataset_dir,
        train_variant=args.train_variant,
        test_size=args.test_size,
        test_variant=args.test_variant,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.lr,
        freeze_bn=args.freeze_bn,
        num_workers=args.num_workers,
        seed=args.seed,
    )