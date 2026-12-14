from PIL import Image
from collections import defaultdict
from pathlib import Path
import random
import time
from typing import Callable

import torch
from torch.utils.data import DataLoader, Dataset
import torch.nn as nn
from torchvision import transforms
from torchvision.models import EfficientNet_B7_Weights

from imagenetv2 import get_samples
from inference import get_inference_device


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


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable = default_loss_fn,
    device: torch.device = torch.device("cpu"),
    grad_accum_steps: int = 1,
    max_grad_norm: float = 1.0,
    use_amp: bool = True,
    freeze_bn: bool = False,
    log_interval: int = 50,
    epoch: int = 1,
    total_epochs: int = 1,
) -> float:
    set_train_mode(model, freeze_bn=freeze_bn)
    optimizer.zero_grad(set_to_none=True)

    amp_enabled = use_amp and device.type in {"cuda", "mps"}
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float16

    accum_steps = max(1, grad_accum_steps)
    num_batches = len(train_loader)

    epoch_loss = 0.0
    epoch_samples = 0
    window_loss = 0.0
    window_samples = 0
    step_count = 0
    start_time = time.perf_counter()

    for batch_idx, (inputs, targets) in enumerate(train_loader, start=1):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        is_update_step = (batch_idx % accum_steps == 0) or (batch_idx == num_batches)
        if batch_idx == num_batches and (num_batches % accum_steps != 0):
            current_accum = num_batches % accum_steps
        else:
            current_accum = accum_steps

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            logits = model(inputs)
            raw_loss = loss_fn(logits, targets, inputs=inputs)
            loss = raw_loss / current_accum

        loss.backward()

        batch_size = targets.size(0)
        loss_val = raw_loss.item() * batch_size
        epoch_loss += loss_val
        epoch_samples += batch_size
        window_loss += loss_val
        window_samples += batch_size

        if is_update_step:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step_count += 1

            if log_interval > 0 and step_count % log_interval == 0:
                elapsed = max(1e-6, time.perf_counter() - start_time)
                imgs_per_sec = window_samples / elapsed
                current_lr = optimizer.param_groups[0]["lr"]

                vram_str = ""
                if device.type == "cuda":
                    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                    vram_str = f" | vram: {peak_mb:.0f} MB"

                print(
                    f"Epoch [{epoch}/{total_epochs}] | step {step_count} | "
                    f"loss: {window_loss / window_samples:.4f} | "
                    f"lr: {current_lr:.2e} | {imgs_per_sec:.1f} img/s{vram_str}"
                )
                window_loss = 0.0
                window_samples = 0
                start_time = time.perf_counter()

    return epoch_loss / max(1, epoch_samples)


def finetune_model(
    model: nn.Module,
    output_path: str | Path | None = "efficientnet_b7_pruned_ft.pth",
    dataset_dir: str | Path = "data/imagenetv2",
    train_variant: str = "mixed",
    test_size: str = "small",
    test_variant: str = "mixed",
    test_num_classes: int | None = None,
    test_samples_per_class: int | None = None,
    val_ratio: float = 0.1,
    epochs: int = 8,
    batch_size: int = 16,
    grad_accum_steps: int = 1,
    lr: float = 1e-4,
    min_lr: float = 1e-6,
    weight_decay: float = 1e-4,
    loss_fn: Callable = default_loss_fn,
    use_amp: bool = True,
    freeze_bn: bool = False,
    num_workers: int = 8,
    log_interval: int = 50,
    seed: int = 42,
) -> tuple[nn.Module, dict]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = get_inference_device()
    model = model.to(device)
    print(f"Fine-tuning on device: {device}")

    train_samples, val_samples = split_train_val_samples(
        dataset_dir=dataset_dir,
        train_variant=train_variant,
        test_size=test_size,
        test_variant=test_variant,
        test_num_classes=test_num_classes,
        test_samples_per_class=test_samples_per_class,
        val_ratio=val_ratio,
        seed=seed,
    )

    train_transform, val_transform = get_transforms()
    train_dataset = ImageNetV2Dataset(train_samples, transform=train_transform)
    val_dataset = ImageNetV2Dataset(val_samples, transform=val_transform)

    pin_memory = device.type == "cuda"
    persistent_workers = num_workers > 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, epochs),
        eta_min=min_lr,
    )

    init_loss, init_top1 = evaluate(
        model, val_loader, loss_fn=loss_fn, device=device, use_amp=use_amp
    )
    print(f"Before fine-tuning | val_loss: {init_loss:.4f} | val_top1: {init_top1:.2f}%")

    best_val_top1 = init_top1
    best_epoch = 0
    history: list[dict] = []

    out_file = Path(output_path) if output_path is not None else None
    best_state_dict = None
    if out_file is not None:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model, out_file)
    else:
        best_state_dict = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }

    for epoch in range(1, epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        epoch_start = time.perf_counter()
        train_loss = train_one_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            grad_accum_steps=grad_accum_steps,
            use_amp=use_amp,
            freeze_bn=freeze_bn,
            log_interval=log_interval,
            epoch=epoch,
            total_epochs=epochs,
        )
        val_loss, val_top1 = evaluate(
            model=model, val_loader=val_loader, loss_fn=loss_fn, device=device, use_amp=use_amp
        )
        scheduler.step()
        elapsed = time.perf_counter() - epoch_start

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_top1": val_top1,
            "time_sec": elapsed,
        })

        print(
            f"Epoch [{epoch}/{epochs}] finished in {elapsed:.1f}s | "
            f"train_loss: {train_loss:.4f} | val_loss: {val_loss:.4f} | "
            f"val_top1: {val_top1:.2f}%"
        )

        if val_top1 > best_val_top1:
            best_val_top1 = val_top1
            best_epoch = epoch
            if out_file is not None:
                torch.save(model, out_file)
                print(f"Saved new best model to: {out_file} (val_top1: {best_val_top1:.2f}%)")
            else:
                best_state_dict = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
                print(f"Cached new best weights in RAM (val_top1: {best_val_top1:.2f}%)")

    if out_file is not None and out_file.exists():
        model = torch.load(out_file, map_location=device, weights_only=False)
    elif best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    summary = {
        "best_val_top1": best_val_top1,
        "best_epoch": best_epoch,
        "history": history,
    }
    return model, summary