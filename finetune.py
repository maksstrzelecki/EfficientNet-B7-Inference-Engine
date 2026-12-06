from PIL import Image
from collections import defaultdict
from pathlib import Path
import random
from typing import Callable

import torch
from torch.utils.data import DataLoader, Dataset
import torch.nn as nn
from torchvision import transforms
from torchvision.models import EfficientNet_B7_Weights

from imagenetv2 import get_samples


class ImageNetV2Dataset(Dataset):
    def __init__(self, samples: list[dict], transform: transforms.Compose) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[index]
        with Image.open(sample["path"]) as img:
            rgb = img.convert("RGB")
            tensor = self.transform(rgb)
        return tensor, int(sample["class_id"])


def get_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(
            600,
            scale=(0.8, 1.0),
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    val_transform = EfficientNet_B7_Weights.DEFAULT.transforms()
    return train_transform, val_transform


def split_train_val_samples(
    dataset_dir: str | Path = "data/imagenetv2",
    train_variant: str = "mixed",
    test_size: str = "small",
    test_variant: str = "mixed",
    test_num_classes: int | None = None,
    test_samples_per_class: int | None = None,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    test_samples = get_samples(
        size=test_size,
        variant=test_variant,
        seed=seed,
        num_classes=test_num_classes,
        samples_per_class=test_samples_per_class,
        dataset_dir=dataset_dir,
    )
    test_paths = {Path(sample["path"]).resolve() for sample in test_samples}

    all_samples = get_samples(
        size="full",
        variant=train_variant,
        seed=seed,
        dataset_dir=dataset_dir,
    )
    available = [
        sample
        for sample in all_samples
        if Path(sample["path"]).resolve() not in test_paths
    ]
    if not available:
        raise ValueError("No training samples left after excluding test samples.")

    by_class: dict[int, list[dict]] = defaultdict(list)
    for sample in available:
        by_class[int(sample["class_id"])].append(sample)

    rng = random.Random(seed)
    train_samples: list[dict] = []
    val_samples: list[dict] = []

    for class_id in sorted(by_class.keys()):
        pool = sorted(by_class[class_id], key=lambda item: str(item["path"]))
        rng.shuffle(pool)

        if val_ratio > 0.0 and len(pool) >= 2:
            n_val = max(1, round(len(pool) * val_ratio))
            n_val = min(n_val, len(pool) - 1)
        else:
            n_val = 0

        val_samples.extend(pool[:n_val])
        train_samples.extend(pool[n_val:])

    rng.shuffle(train_samples)
    rng.shuffle(val_samples)

    print(
        f"Dataset split | excluded test: {len(test_paths)} | "
        f"train: {len(train_samples)} | val: {len(val_samples)}"
    )
    return train_samples, val_samples


def default_loss_fn(
    logits: torch.Tensor,
    targets: torch.Tensor,
    inputs: torch.Tensor | None = None,
    label_smoothing: float = 0.1,
) -> torch.Tensor:
    return nn.functional.cross_entropy(
        logits, 
        targets, 
        label_smoothing=label_smoothing
    )


def set_train_mode(model: nn.Module, freeze_bn: bool = False) -> None:
    model.train()
    if freeze_bn:
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    val_loader: DataLoader,
    loss_fn: Callable = default_loss_fn,
    device: torch.device = torch.device("cpu"),
    use_amp: bool = True,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    amp_enabled = use_amp and device.type in {"cuda", "mps"}
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float16

    for inputs, targets in val_loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            logits = model(inputs)
            loss = loss_fn(logits, targets, inputs=inputs)

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        correct += int((logits.argmax(dim=1) == targets).sum().item())
        total += batch_size

    if total == 0:
        return 0.0, 0.0

    val_loss = total_loss / total
    val_top1 = (correct / total) * 100.0
    return val_loss, val_top1