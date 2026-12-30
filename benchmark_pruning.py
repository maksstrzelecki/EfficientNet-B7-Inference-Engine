import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import torch
import torch_pruning as tp
from torch.utils.data import DataLoader
from torchvision.models import EfficientNet_B7_Weights, efficientnet_b7

from finetune import ImageNetV2Dataset, get_transforms
from imagenetv2 import get_samples
from inference import get_inference_device, synchronize


def build_test_loader(
    dataset_dir: str | Path = "data/imagenetv2",
    test_size: str = "small",
    test_variant: str = "mixed",
    test_num_classes: int | None = None,
    test_samples_per_class: int | None = None,
    seed: int = 42,
    batch_size: int = 16,
    num_workers: int = 8,
    device: torch.device = torch.device("cpu"),
) -> tuple[DataLoader, int]:
    samples = get_samples(
        size=test_size,
        variant=test_variant,
        seed=seed,
        num_classes=test_num_classes,
        samples_per_class=test_samples_per_class,
        dataset_dir=dataset_dir,
    )
    if not samples:
        raise ValueError("Test sample list is empty; nothing to benchmark.")

    _, val_transform = get_transforms()
    dataset = ImageNetV2Dataset(samples, transform=val_transform)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )
    return loader, len(dataset)


@torch.inference_mode()
def evaluate_accuracy(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
) -> tuple[float, float]:
    """Evaluate Top-1 and Top-5 accuracy (%) of the model on the test loader."""
    model.eval()

    amp_enabled = use_amp and device.type in {"cuda", "mps"}
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float16

    top1_correct = 0
    top5_correct = 0
    total = 0

    for inputs, targets in test_loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            logits = model(inputs)

        _, top5_indices = logits.topk(5, dim=1)
        top1_indices = top5_indices[:, 0]

        top1_correct += int((top1_indices == targets).sum().item())
        top5_correct += int((top5_indices == targets.unsqueeze(1)).any(dim=1).sum().item())
        total += targets.size(0)

    if total == 0:
        return 0.0, 0.0

    return (top1_correct / total) * 100.0, (top5_correct / total) * 100.0


@torch.inference_mode()
def measure_inference_performance(
    model: torch.nn.Module,
    device: torch.device,
    throughput_batch_size: int = 16,
    use_amp: bool = False,
    latency_warmup: int = 30,
    latency_iters: int = 100,
    throughput_warmup: int = 20,
    throughput_iters: int = 50,
) -> dict:
    model.eval()

    amp_enabled = use_amp and device.type in {"cuda", "mps"}
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float16

    def autocast():
        return torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled)

    results: dict = {}

    # --- Latency (batch_size = 1) ---
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    single_input = torch.randn(1, 3, 600, 600, device=device)

    for _ in range(latency_warmup):
        with autocast():
            model(single_input)
    synchronize(device)

    latencies_ms: list[float] = []
    for _ in range(latency_iters):
        synchronize(device)
        start = time.perf_counter()
        with autocast():
            model(single_input)
        synchronize(device)
        latencies_ms.append((time.perf_counter() - start) * 1000.0)

    results["latency_mean_ms"] = statistics.fmean(latencies_ms)
    results["latency_std_ms"] = statistics.pstdev(latencies_ms)
    results["latency_peak_vram_mb"] = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    # --- Throughput (batch_size = throughput_batch_size) ---
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    batch_input = torch.randn(throughput_batch_size, 3, 600, 600, device=device)

    for _ in range(throughput_warmup):
        with autocast():
            model(batch_input)
    synchronize(device)

    start = time.perf_counter()
    for _ in range(throughput_iters):
        with autocast():
            model(batch_input)
    synchronize(device)
    elapsed = time.perf_counter() - start

    results["throughput_img_per_sec"] = (throughput_iters * throughput_batch_size) / elapsed
    results["throughput_peak_vram_mb"] = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    return results


def benchmark_single_model(
    model: torch.nn.Module,
    model_path: str | Path | None,
    test_loader: DataLoader,
    device: torch.device,
    throughput_batch_size: int = 16,
    use_amp: bool = False,
    latency_warmup: int = 30,
    latency_iters: int = 100,
    throughput_warmup: int = 20,
    throughput_iters: int = 50,
) -> dict:
    example_inputs = torch.randn(1, 3, 600, 600, device=device)
    macs, params = tp.utils.count_ops_and_params(model, example_inputs)

    file_size_mb = None
    if model_path is not None:
        path = Path(model_path)
        if path.exists():
            file_size_mb = path.stat().st_size / (1024 ** 2)

    top1, top5 = evaluate_accuracy(model, test_loader, device, use_amp=use_amp)
    perf = measure_inference_performance(
        model,
        device,
        throughput_batch_size=throughput_batch_size,
        use_amp=use_amp,
        latency_warmup=latency_warmup,
        latency_iters=latency_iters,
        throughput_warmup=throughput_warmup,
        throughput_iters=throughput_iters,
    )

    return {
        "params": int(params),
        "macs": int(macs),
        "file_size_mb": round(file_size_mb, 2) if file_size_mb is not None else None,
        "top1_accuracy": top1,
        "top5_accuracy": top5,
        **perf,
    }


def _release_model(model, device: torch.device) -> None:
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def run_benchmark(
    manifest_path: str | Path = "pruned_models/manifest.json",
    dataset_dir: str | Path = "data/imagenetv2",
    test_size: str = "small",
    test_variant: str = "mixed",
    test_num_classes: int | None = None,
    test_samples_per_class: int | None = None,
    seed: int = 42,
    eval_batch_size: int = 16,
    throughput_batch_size: int = 16,
    use_amp: bool = False,
    num_workers: int = 8,
    latency_warmup: int = 30,
    latency_iters: int = 100,
    throughput_warmup: int = 20,
    throughput_iters: int = 50,
    output_json: str | Path = "pruned_models/benchmark_results.json",
) -> Path:
    device = get_inference_device()
    print(f"Benchmark device: {device} | AMP: {use_amp}")

    manifest_path = Path(manifest_path)
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    models_to_test = manifest_data.get("models", [])
    if not models_to_test:
        raise ValueError(f"No models listed in manifest: {manifest_path}")

    test_loader, num_samples = build_test_loader(
        dataset_dir=dataset_dir,
        test_size=test_size,
        test_variant=test_variant,
        test_num_classes=test_num_classes,
        test_samples_per_class=test_samples_per_class,
        seed=seed,
        batch_size=eval_batch_size,
        num_workers=num_workers,
        device=device,
    )
    print(f"Test set: {num_samples} samples | eval batch size: {eval_batch_size}")

    results: dict = {
        "device": str(device),
        "use_amp": use_amp,
        "test_set": {
            "dataset_dir": str(dataset_dir),
            "size": test_size,
            "variant": test_variant,
            "num_classes": test_num_classes,
            "samples_per_class": test_samples_per_class,
            "seed": seed,
            "num_samples": num_samples,
            "eval_batch_size": eval_batch_size,
        },
        "throughput_batch_size": throughput_batch_size,
        "measurement": {
            "latency_warmup": latency_warmup,
            "latency_iters": latency_iters,
            "throughput_warmup": throughput_warmup,
            "throughput_iters": throughput_iters,
        },
        "models": [],
    }

    # --- Baseline model ---
    print("\n=== Benchmarking baseline efficientnet_b7 ===")
    base_model = efficientnet_b7(weights=EfficientNet_B7_Weights.DEFAULT).to(device).eval()
    base_metrics = benchmark_single_model(
        model=base_model,
        model_path=None,
        test_loader=test_loader,
        device=device,
        throughput_batch_size=throughput_batch_size,
        use_amp=use_amp,
        latency_warmup=latency_warmup,
        latency_iters=latency_iters,
        throughput_warmup=throughput_warmup,
        throughput_iters=throughput_iters,
    )
    base_entry = {"name": "efficientnet_b7 (baseline)", "variant": "baseline", **base_metrics}
    results["models"].append(base_entry)
    _release_model(base_model, device)

    # --- Pruned models from manifest ---
    for entry in models_to_test:
        model_id = entry.get("id", "unknown")
        variant = entry.get("variant", "unknown")
        model_file = manifest_path.parent / entry["file"]
        print(f"\n=== Benchmarking {model_id} ({variant}) from {model_file} ===")

        model = torch.load(model_file, map_location=device, weights_only=False)
        metrics = benchmark_single_model(
            model=model,
            model_path=model_file,
            test_loader=test_loader,
            device=device,
            throughput_batch_size=throughput_batch_size,
            use_amp=use_amp,
            latency_warmup=latency_warmup,
            latency_iters=latency_iters,
            throughput_warmup=throughput_warmup,
            throughput_iters=throughput_iters,
        )
        results["models"].append({"name": model_id, "variant": variant, **metrics})
        _release_model(model, device)

    # --- Deltas relative to baseline ---
    base = results["models"][0]
    for entry in results["models"][1:]:
        entry["delta_top1_pp"] = round(entry["top1_accuracy"] - base["top1_accuracy"], 2)
        entry["delta_top5_pp"] = round(entry["top5_accuracy"] - base["top5_accuracy"], 2)
        entry["params_reduction_pct"] = round((1.0 - entry["params"] / base["params"]) * 100.0, 2)
        entry["macs_reduction_pct"] = round((1.0 - entry["macs"] / base["macs"]) * 100.0, 2)
        entry["latency_speedup"] = round(base["latency_mean_ms"] / entry["latency_mean_ms"], 3)
        entry["throughput_speedup"] = round(entry["throughput_img_per_sec"] / base["throughput_img_per_sec"], 3)

    # --- Console table ---
    header = (
        f"{'Model':<28} {'Top-1 %':>8} {'Top-5 %':>8} {'Params M':>9} {'MACs G':>8} "
        f"{'Lat ms':>8} {'Thru img/s':>10} {'VRAM MB':>8} {'File MB':>8}"
    )
    print("\n" + "=" * len(header))
    print("BENCHMARK RESULTS")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for entry in results["models"]:
        vram = max(entry["latency_peak_vram_mb"], entry["throughput_peak_vram_mb"])
        file_mb = f"{entry['file_size_mb']:.1f}" if entry["file_size_mb"] is not None else "-"
        print(
            f"{entry['name']:<28} {entry['top1_accuracy']:>8.2f} {entry['top5_accuracy']:>8.2f} "
            f"{entry['params'] / 1e6:>9.2f} {entry['macs'] / 1e9:>8.2f} "
            f"{entry['latency_mean_ms']:>8.2f} {entry['throughput_img_per_sec']:>10.2f} "
            f"{vram:>8.0f} {file_mb:>8}"
        )
    print("-" * len(header))
    print(
        f"{'Deltas vs baseline':<28} {'dTop1 pp':>8} {'dTop5 pp':>8} {'dParams %':>9} "
        f"{'dMACs %':>8} {'Lat speedup':>10} {'Thru speedup':>12}"
    )
    for entry in results["models"][1:]:
        print(
            f"{entry['name']:<28} {entry['delta_top1_pp']:>+8.2f} {entry['delta_top5_pp']:>+8.2f} "
            f"{entry['params_reduction_pct']:>9.2f} {entry['macs_reduction_pct']:>8.2f} "
            f"{entry['latency_speedup']:>10.3f} {entry['throughput_speedup']:>12.3f}"
        )

    # --- Save JSON ---
    output_json = Path(output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nResults saved to: {output_json}")
    return output_json


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Benchmark baseline EfficientNet-B7 against pruned variants from manifest.json."
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=Path("pruned_models/manifest.json"),
        help="Path to the pruning manifest listing models to benchmark (default: pruned_models/manifest.json).",
    )
    parser.add_argument(
        "--dataset-dir",
        default="data/imagenetv2",
        help="Directory containing the ImageNetV2 dataset (default: data/imagenetv2).",
    )
    parser.add_argument(
        "--test-size",
        choices=["single", "small", "medium", "full", "custom"],
        default="small",
        help="Test set preset size (default: small).",
    )
    parser.add_argument(
        "--test-variant",
        choices=["matched-frequency", "threshold-0.7", "top-images", "mixed"],
        default="mixed",
        help="Test set variant (default: mixed).",
    )
    parser.add_argument(
        "--test-num-classes",
        type=int,
        default=None,
        help="Number of classes to sample (only with --test-size custom).",
    )
    parser.add_argument(
        "--test-samples-per-class",
        type=int,
        default=None,
        help="Number of images per class (only with --test-size custom).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sampling (default: 42).",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=16,
        help="Batch size for accuracy evaluation (default: 16).",
    )
    parser.add_argument(
        "--throughput-batch-size",
        type=int,
        default=16,
        help="Batch size for throughput measurement (default: 16).",
    )
    parser.add_argument(
        "--use-amp",
        action="store_true",
        help="Enable mixed precision (bfloat16 on CUDA, float16 on MPS). Default: full FP32.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="Number of DataLoader worker processes (default: 8).",
    )
    parser.add_argument(
        "--latency-warmup",
        type=int,
        default=30,
        help="Number of warmup iterations for latency measurement (default: 30).",
    )
    parser.add_argument(
        "--latency-iters",
        type=int,
        default=100,
        help="Number of measured latency iterations at batch size 1 (default: 100).",
    )
    parser.add_argument(
        "--throughput-warmup",
        type=int,
        default=20,
        help="Number of warmup iterations for throughput measurement (default: 20).",
    )
    parser.add_argument(
        "--throughput-iters",
        type=int,
        default=50,
        help="Number of measured throughput iterations (default: 50).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("pruned_models/benchmark_results.json"),
        help="Path for the JSON results file (default: pruned_models/benchmark_results.json).",
    )
    args = parser.parse_args()

    run_benchmark(
        manifest_path=args.manifest_path,
        dataset_dir=args.dataset_dir,
        test_size=args.test_size,
        test_variant=args.test_variant,
        test_num_classes=args.test_num_classes,
        test_samples_per_class=args.test_samples_per_class,
        seed=args.seed,
        eval_batch_size=args.eval_batch_size,
        throughput_batch_size=args.throughput_batch_size,
        use_amp=args.use_amp,
        num_workers=args.num_workers,
        latency_warmup=args.latency_warmup,
        latency_iters=args.latency_iters,
        throughput_warmup=args.throughput_warmup,
        throughput_iters=args.throughput_iters,
        output_json=args.output_json,
    )