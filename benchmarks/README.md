# EfficientNet-B7 — Benchmarking

## 1. Overview

This directory contains benchmarking procedures and performance results for the EfficientNet-B7 Inference Engine.

The objective is to evaluate inference performance, server scalability, and resource utilization before and after implementing optimizations.

Benchmarking focuses on:

- Inference latency
- End-to-end HTTP latency
- Throughput (requests per second)
- Request queueing time
- CPU and GPU memory utilization
- Performance under different concurrency levels

The collected results will serve as a baseline for evaluating future optimizations, including knowledge distillation, quantization, and infrastructure improvements.

## 2. Test Environment

| Component | Specification |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 |
| GPU memory | 8 GB |
| Operating system | Windows |
| Framework | PyTorch with CUDA |
| Model | EfficientNet-B7 |
| Model weights | TorchVision pretrained ImageNet-1K |
| API | FastAPI |
| Server | Uvicorn |
| Client | Python HTTPX |
| Git branch | `model/knowledge-distillation` |
| Commit SHA | To be recorded |
| Benchmark date | 2026-11-17 |

The exact PyTorch version, CUDA runtime, NVIDIA driver version, and commit SHA should be recorded for reproducibility.

## 3. Benchmark Methodology

All benchmark configurations use the same pretrained model and test image.

The benchmark client sends HTTP POST requests to the `/predict` endpoint and measures the time required to receive the response.

### Test parameters

| Parameter | Value |
|---|---|
| Total requests per run | 100 |
| Tested concurrency | 1, 2, 3, 4, 5, 10 |
| API endpoint | `http://127.0.0.1:8000/predict` |
| Input | Single image reused across requests |
| Execution device | NVIDIA GPU |
| Server processes | 1 |
| Maximum active inference pipelines | 5 |

A warm-up phase of 10 requests is recommended before collecting measurements.

The current results represent one benchmark run per concurrency configuration.

### Performance metrics

**Inference time:** Time spent executing the model forward pass, including CUDA synchronization.

**Preprocessing time:** Time required to prepare the input image tensor and transfer it to the selected device.

**Queue time:** Time spent waiting for the server's inference semaphore. This does not include all possible framework-level waiting.

**Client latency:** Total HTTP request duration measured by the client, including server processing and response transfer.

**Throughput:** Number of completed requests divided by total benchmark execution time, expressed in requests per second.

**P50 / P95 / P99 latency:** The 50th, 95th and 99th percentiles of observed request latency.

## 4. Running Benchmarks

### Start the server

From the project root:

```powershell
python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

Verify that the model initializes on CUDA.

### Run the benchmark

Open a second terminal and activate the Python virtual environment.

Replace the image path with the location of your test image.

```powershell
$imagePath = "C:\path\to\image.jpg"

# Warm-up
python client.py --image-path $imagePath --total-requests 10 --concurrency 1

# Benchmark
python client.py --image-path $imagePath --total-requests 100 --concurrency 1 > baseline_gpu_c1.txt
```

### Test different concurrency levels

```powershell
foreach ($c in 1,2,3,4,5,10) {
    python client.py --image-path $imagePath --total-requests 10 --concurrency $c | Out-Null

    python client.py --image-path $imagePath --total-requests 100 --concurrency $c > "baseline_gpu_c$c.txt"
}
```

### Analyze results

```powershell
python parse_results.py baseline_gpu_c1.txt
```

The parser currently calculates the mean, median and P95 latency for selected metrics.

## 5. Benchmark Results

### GPU baseline — EfficientNet-B7

Hardware: NVIDIA GeForce RTX 5070

| Concurrency | Mean inference (ms) | Mean client latency (ms) | P95 client latency (ms) | Throughput (req/s) |
|---|---:|---:|---:|---:|
| 1 | 50.35 | 90.15 | 99.64 | 11.08 |
| 2 | 80.93 | 131.84 | 137.08 | 14.96 |
| 3 | 124.88 | 184.02 | 190.21 | 16.05 |
| 4 | 165.33 | 228.05 | 236.87 | 17.19 |
| 5 | 201.06 | 266.80 | 289.22 | 18.49 |
| 10 | 217.45 | 518.07 | 590.04 | 18.54 |

### CPU vs GPU comparison

An earlier CPU benchmark reported:

- Mean inference latency (CPU): 375.12 ms
- Mean inference latency (GPU): 50.35 ms
- Observed inference speedup: approximately 7.45×

The historical CPU measurement was collected at commit `32fa8a5`. A controlled CPU-versus-GPU comparison on the same commit and environment configuration is still required.

## 6. Performance Analysis

### GPU acceleration

Moving inference from the previous CPU environment to the RTX 5070 reduced average model inference latency substantially.

The measured GPU inference latency was 50.35 ms for concurrency 1.

### Concurrency scaling

Increasing concurrency from 1 to 5 improved throughput from 11.08 to 18.49 requests per second, representing approximately a 66.9% improvement.

Increasing concurrency from 5 to 10 produced almost no additional throughput.

At concurrency 10, average client latency increased to 518.07 ms due in part to request queueing.

### Preliminary optimal concurrency

Concurrency 4 provides a promising balance between throughput and latency:

- Throughput: 17.19 requests/s
- Mean client latency: 228.05 ms
- P95 client latency: 236.87 ms

Concurrency 5 provides higher throughput but also higher request latency.

The optimal configuration depends on the required latency target and should be validated using repeated benchmark runs.

## 7. Limitations

The current results have several limitations:

- Each concurrency configuration has been measured only once.
- The same image is reused for every request.
- Results may vary with GPU load, temperature and background processes.
- The current parser does not report P99 or standard deviation.
- GPU utilization and peak VRAM allocation have not yet been recorded.
- Model-only GPU kernel execution time has not been isolated from concurrent execution and synchronization overhead.
- The current API benchmarks EfficientNet-B7, not the distilled student model.

Therefore, the conclusions should be treated as preliminary.

## 8. Future Work

The next benchmarking tasks are:

1. Repeat all concurrency configurations to evaluate measurement stability.
2. Extend result parsing with P99 and standard deviation.
3. Record GPU utilization, VRAM consumption and experiment metadata.
4. Measure performance of the EfficientNet-B0 student model when a valid trained checkpoint becomes available.
5. Compare B7 and B0 using identical hardware and evaluation conditions.
6. Evaluate model accuracy alongside inference latency and throughput.
7. Investigate performance improvements through batching and infrastructure optimizations.

## 9. Reproducibility

Each benchmark result should include:

- Git commit SHA
- Model architecture and checkpoint
- Hardware specifications
- PyTorch and CUDA versions
- Input image identification
- Number of requests and concurrency
- Warm-up procedure
- Raw measurement output
- Benchmark execution date

All future optimization results should be compared against a baseline measured under equivalent conditions.
