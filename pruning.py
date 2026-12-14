import copy
from pathlib import Path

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