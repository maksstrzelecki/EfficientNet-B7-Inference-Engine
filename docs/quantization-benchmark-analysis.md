# Quantization Benchmark Analysis (EfficientNet-B7)

This document describes possible causes of the results produced by `benchmark_quantization.py` (the *Quantization Benchmarks* section of `README.md`) on three platforms: CPU (x86/x64), CUDA and MPS. The conclusions come from analysing the code of the `inference*.py` modules. No additional measurements were run, so some points are hypotheses to be verified (see section 6).

All tests: `--test-size custom --num-classes 200 --samples-per-class 5`, i.e. 1000 images, batch size = 1, input 600×600.

---

## 1. General remarks (apply to all platforms)

### 1.1. Model characteristics
- EfficientNet-B7 has about 66M parameters but consists of a very large number of **small operations**: MBConv blocks with *depthwise* convolutions, Squeeze-and-Excitation blocks (Sigmoid + Mul), SiLU activations and BatchNorm. With batch size 1 this means hundreds of kernel calls per forward pass.
- *Depthwise* convolutions are **memory-bound**, not compute-bound. Quantization mainly speeds up computation (GEMM/conv in INT8/FP16), so for this model at batch size 1 the gain is smaller than theory suggests.
- On a GPU at batch size 1, **kernel launch overhead** and PyTorch eager-mode dispatch dominate. Any technique that **adds** operations (e.g. on-the-fly dequantization) immediately slows inference down.

### 1.2. How accuracy is measured
- 1000 images, so 0.1 pp = 1 image. Differences between 82.2% and 82.5% are ±2 images, i.e. **statistical noise**. FP16, BF16, Weight-Only INT8 and Dynamic INT8 all preserve accuracy.
- The only real drop is **Static ONNX (~78.5%)**, about 38 fewer correct images (see 2.5).

### 1.3. How size is measured
| Variant | What the file contains | Why it has this size |
|---|---|---|
| FP32 | all weights in FP32 | 66M × 4 B ≈ 254 MB |
| FP16 / BF16 | all weights in 16 bits | ≈ 50% |
| FP16-ONNX | ONNX graph with FP16 initializers | ≈ 50% (+ graph metadata) |
| Weight-Only INT8 | Conv/Linear weights in INT8, per-channel FP16 scales, biases and BN in FP32 | ≈ 26% |
| Dynamic INT8 | **only** the classifier `Linear` in INT8 (2560×1000 ≈ 2.56M parameters) | 254.7 − ~7.3 MB = 247.4 MB, hence 1.03x compression |
| Static ONNX | Conv/Gemm weights in UINT8 (per tensor) | ≈ 25% |

### 1.4. Limitations of the benchmark itself (affect interpretation)
1. **`load_saved_model()` ignores `--device`.** In `inference_int8.py`, `inference_dynamic.py`, `inference_fp16_onnx.py` and `inference_static_onnx.py` the device is chosen by `get_inference_device()` (CUDA, then MPS, then CPU), not by the benchmark argument. If the `.pth` file already exists, running with `--device cpu` on a machine with a GPU will execute variants 2–5 on the GPU. Baseline and FP16 have no `load_saved_model`, so they always respect `--device`. The CPU result for INT8 (833 ms) suggests the CPU was actually used in this case, but this should be ruled out.
2. **`inference_dynamic.predict()` does not call `synchronize()`** before and after `loaded.model(batch)`. On CUDA/MPS this measures the time to *enqueue* kernels, not to execute them. The 45 ms result on CUDA is close to baseline, probably because torchao operations in the last layer force a synchronization. There is no guarantee the measurement is correct, though.
3. **Warmup is only 2 calls on a single image.** For ONNX Runtime on GPU (cuDNN algorithm search, memory arena allocation) and for CoreML (model compilation) this may not be enough. With `--test-size single`, initialization costs dominate the mean.
4. **`torch.backends.cudnn.benchmark` is not enabled** and `channels_last` is not used, which matters for FP16 on CUDA (see 3.1).

---

## 2. CPU (x86 / x64)

| Variant | Speedup | Main cause |
|---|---|---|
| FP16 | 1.36x | actually **BF16** with native CPU support |
| FP16-ONNX | 1.75x | gain comes from **ONNX Runtime** (fusions, MLAS kernels), not from FP16 |
| Weight-Only INT8 | 0.95x | all weights are dequantized on **every** call |
| Dynamic INT8 | 1.01x | only one layer (the classifier) is quantized |
| Static ONNX | 1.19x | QOperator + U8U8 + per-tensor, many Q/DQ transitions |

### 2.1. FP16 (1.36x): actually BF16
`inference_fp16.py:43`:
```python
dtype = torch.bfloat16 if device == "cpu" else torch.float16
```
On CPU the model runs in **bfloat16**, not FP16. A 1.36x speedup means the test CPU has hardware BF16 support (AVX512-BF16 / AMX on 4th-gen Intel Xeon and newer, AVX512-BF16 on AMD Zen 4 and newer), and oneDNN selects BF16 kernels. Memory traffic (weights and activations) is also halved. On a CPU without BF16, this variant would be **slower** than FP32 (emulation and conversions). The "FP16" label in the table is misleading on CPU.

### 2.2. FP16-ONNX (1.75x): the runtime, not the precision
- `CPUExecutionProvider` on x86 has few FP16 kernels. ORT automatically inserts `Cast` nodes to FP32 before unsupported operations (InsertCastTransformer). Computation is therefore effectively done in **FP32**, which is consistent with the 82.4% accuracy.
- The speedup comes from `ORT_ENABLE_ALL`: Conv+activation fusion, layout transformation to NCHWc (MLAS), optimized depthwise kernels and **much lower per-op overhead** than eager PyTorch. With EfficientNet's hundreds of small operations, this matters a lot.
- Conclusion: plain FP32 ONNX Runtime would probably give a similar (or better, without casts) result. It is a good reference point for the Static ONNX variant.

### 2.3. Weight-Only INT8 (0.95x)
`WeightOnlyInt8Conv2d.forward()`:
```python
w_fp = self.weight_int8.to(x.dtype) * self.scale.to(x.dtype)
return F.conv2d(x, w_fp, ...)
```
- On **every** inference, all ~66M weights are converted INT8→FP32 and multiplied by the scale, allocating new tensors. The convolution itself is still computed in **FP32**, with the same kernel as the baseline.
- There is no INT8 computation at all, only extra work, hence 5% slower. The technique saves RAM/disk, not time.
- The `torch.compile` line (which could fuse dequantization with the convolution) is commented out.

### 2.4. Dynamic INT8 (1.01x)
- torchao's `Int8DynamicActivationInt8WeightConfig` (like `torch.ao` dynamic quantization) only quantizes `Linear` layers. EfficientNet-B7 has one such layer (the classifier), while about 99% of the time is spent in convolutions.
- A ≈1.00x speedup and 1.03x compression are exactly what should be expected (the module docstring says so too).

### 2.5. Static ONNX (1.19x, 78.5% accuracy)
The speedup is far below the theoretical 2–4x, and compared to FP32 ONNX Runtime (~452 ms, see 2.2) the INT8 variant is actually **slower** (664 ms). Causes in the `quantize_static` configuration:

- **`weight_type=QuantType.QUInt8` (U8U8).** MLAS kernels on x86 (VNNI / AVX2) are optimized for **U8S8** (uint8 activations, int8 weights). The U8U8 combination takes a slower path. ORT documentation recommends `QInt8` weights on x86 (or S8S8 in QDQ format).
- **`quant_format=QuantFormat.QOperator`** with `op_types_to_quantize=["Conv", "MatMul", "Gemm"]`. SiLU, Sigmoid and Mul (SE blocks), Add (skip connections) and GlobalAveragePool stay in FP32. In every MBConv block, data repeatedly goes through `DequantizeLinear → FP32 op → QuantizeLinear`. The overhead of these conversions eats up the INT8 gain.
- **INT8 depthwise convolutions** have low arithmetic intensity, so the INT8 gain for them is small, and depthwise QLinearConv kernels are less polished than the FP32 ones.

Accuracy drop (~4 pp):
- **`per_channel=False`.** One scale for the whole weight tensor. After BatchNorm is folded into Conv (constant folding, `quant_pre_process`), the weight ranges of individual channels, especially in depthwise convolutions, differ by orders of magnitude. Channels with small weights lose almost all precision. This is the main, well-known cause of EfficientNet/MobileNet degradation under per-tensor quantization.
- **`CalibrationMethod.MinMax`** is sensitive to activation outliers (SiLU has a long tail), which stretches the scale and reduces resolution for typical values. `Entropy` or `Percentile` would be better.
- Calibration on 500 images (100 classes × 5) is reasonable in size, so it is unlikely to be the main cause.

---

## 3. CUDA (NVIDIA GPU)

| Variant | Speedup | Main cause |
|---|---|---|
| FP16 | 0.94x | batch 1 is *launch-bound*, baseline already uses TF32, no `channels_last` |
| FP16-ONNX | (0.02–0.10x, skipped) | the ORT session most likely ran **on the CPU** |
| Weight-Only INT8 | 0.72x | on-the-fly dequantization doubles the kernel count |
| Dynamic INT8 | 0.97x | only the classifier, plus activation quantization overhead |
| Static ONNX | (0.02–0.10x, skipped) | no QLinear* ops in CUDA EP, CPU fallback, CPU↔GPU copies |

### 3.1. FP16 (0.94x)
- **Batch size 1 and hundreds of small kernels.** The GPU is underutilized, and the time is set by kernel launch overhead and PyTorch dispatch, which are identical for FP32 and FP16. Lower precision shortens nothing here.
- **The FP32 baseline already uses Tensor Cores.** `torch.backends.cudnn.allow_tf32` defaults to `True` for convolutions, so on Ampere and newer the baseline runs in TF32. FP16's advantage is much smaller than "2x vs FP32".
- **NCHW layout.** cuDNN's FP16 Tensor Core kernels prefer NHWC (`channels_last`). With NCHW, cuDNN may add transposes or choose worse algorithms. `cudnn.benchmark` is not enabled, so the algorithm is not selected empirically.
- FP16 depthwise convolutions do not use Tensor Cores; they are *memory-bound*, and with small tensors the bandwidth difference is negligible.

### 3.2. Weight-Only INT8 (0.72x)
- Same mechanism as on CPU (2.3), but it hurts more on a GPU. Each Conv/Linear layer gets **two extra kernels** (`.to(dtype)` and the scale multiplication) plus an allocation. In a *launch-bound* regime this nearly doubles the number of kernels per pass.
- The comment in the module header ("ON CUDA IT SHOULD BE FASTER") does not apply to this implementation. Only fused kernels (e.g. torchao `Int8WeightOnlyConfig` + `torch.compile`) would be faster. In the uncommitted diff, the torchao path for CUDA was removed and `torch.compile` is commented out.

### 3.3. Dynamic INT8 (0.97x)
- Only the classifier is quantized. On a GPU, dynamic activation quantization (min/max, quantize, int8 matmul, dequantize) adds several kernels for a layer that takes a fraction of a millisecond in FP32, hence the slight slowdown.
- See also 1.4 point 2 (no synchronization in the measurement).

### 3.4. FP16-ONNX and Static ONNX (0.02–0.10x): why so bad
**Hypothesis 1 (most likely): ONNX Runtime did not use the GPU at all.**
- `requirements.txt` installs **both** `onnxruntime==1.32.0` (with no platform marker) and `onnxruntime-gpu==1.32.0`. Both packages provide the same `onnxruntime` module and overwrite each other. The CPU-only build often "wins"; then `CUDAExecutionProvider` is unavailable and ORT **silently** (with only a log warning) falls back to `CPUExecutionProvider`.
- A mismatch between the CUDA/cuDNN versions required by `onnxruntime-gpu` and those on the system has the same effect (the libraries fail to load and ORT falls back to CPU).
- **The numbers fit this hypothesis.** The CPU times from the CPU table are 452 ms (FP16-ONNX) and 664 ms (Static). Relative to the 43.87 ms CUDA baseline, that gives 0.097x and 0.066x, exactly the 0.02–0.10x range observed. Values closer to 0.02x are explained by the cost of the first calls in the `single` test with a short warmup.

**Hypothesis 2 (applies to Static ONNX even with a correct installation):**
- The model is in **QOperator** format (`QLinearConv`, `QLinearAdd`, `QLinearMul`...). `CUDAExecutionProvider` has no implementation of these operators, so they are assigned to `CPUExecutionProvider`. The graph is split into many alternating GPU/CPU fragments with `MemcpyToHost/FromHost` nodes at every boundary. This is slower than CPU alone.
- INT8 on NVIDIA GPUs in ORT practically requires the **QDQ** format + **TensorRT EP**. `TensorRTExecutionProvider` was removed from the provider list (uncommitted diff).

**Additional factors (smaller impact):**
- `ONNXRuntimeWrapper.forward()` does `batch.detach().cpu().numpy()` and `torch.from_numpy(...)`, and `session.run` with numpy copies data CPU→GPU and back. Without **IO Binding** there are two unnecessary PCIe copies per inference (~4.3 MB of FP32 input).
- The CUDA EP default `cudnn_conv_algo_search=EXHAUSTIVE` makes the first calls very expensive, and 2 warmup iterations may not cover it.

---

## 4. MPS (Apple Silicon)

| Variant | Speedup | Main cause |
|---|---|---|
| FP16 | 1.28x | native FP16 on Apple GPUs, half the memory bandwidth |
| FP16-ONNX | 0.58x | runs on the **CPU** (no CoreML in the providers) |
| Weight-Only INT8 | 0.91x | on-the-fly dequantization |
| Dynamic INT8 | 1.00x | only the classifier |
| Static ONNX | 0.03x | CoreML EP does not support QOperator, graph fragmented into CoreML↔CPU |

### 4.1. FP16 (1.28x)
- Apple GPUs have native FP16 arithmetic with higher throughput than FP32, and unified memory is the bottleneck. Tensors half the size give a real gain.
- MPS/MPSGraph handles FP16 convolutions well, including depthwise. This is the only platform where "classic" FP16 behaves as expected.

### 4.2. FP16-ONNX (0.58x)
- The `ONNXRuntimeWrapper` in `inference_fp16_onnx.py` only selects `CUDAExecutionProvider` or `CPUExecutionProvider`; **`CoreMLExecutionProvider` is missing**. On a Mac the model therefore runs on the **CPU** (ARM).
- 422 ms on the Apple CPU is a good result (comparable to x86 at 452 ms). ARM64 MLAS has some FP16 NEON kernels, and the rest is handled by casts to FP32. It still loses to the GPU (MPS, 244 ms), hence 0.58x.

### 4.3. Weight-Only INT8 (0.91x) and Dynamic INT8 (1.00x)
- Same mechanism as on CPU/CUDA: all weights are dequantized on every call (extra Metal kernels and allocations), and only one `Linear` layer is quantized. The drop is smaller than on CUDA because the MPS baseline is slower (244 ms), so the fixed overhead is a smaller percentage.

### 4.4. Static ONNX (0.03x, 7.7 s per image)
- Provider list: `CoreMLExecutionProvider`, then `CPUExecutionProvider`.
- **CoreML EP does not support QOperator operators** (`QLinearConv` etc.) and generally supports only a subset of ONNX operators. ORT splits the graph into **many small partitions**: some go to CoreML (e.g. Sigmoid, Mul, Add, pooling), others (INT8 convolutions) to the CPU. Data is copied and converted at every boundary, and each CoreML partition call has a fixed overhead (preparing an `MLMultiArray`, dispatch to ANE/GPU/CPU, often an FP32↔FP16 conversion).
- With hundreds of boundaries in EfficientNet-B7, this overhead grows to seconds. The time is about **18x worse than plain CPU ONNX on the same Mac** (422 ms for FP16-ONNX), so the partitioning and communication are to blame, not the INT8 computation itself.
- CoreML model compilation on the first calls (short warmup) may add to this.
- The 78.4% accuracy matches the CPU result because of the same quantization errors (per tensor, MinMax) described in 2.5.

---

## 5. Summary of causes

1. **A technique ≠ a speedup.** Weight-Only INT8 and Dynamic INT8 (in this implementation) only save memory, or almost nothing. They do not compute in lower precision, and Weight-Only even adds work.
2. **Batch size 1 + the EfficientNet architecture** (hundreds of small, memory-bound operations) means that on a GPU the kernel count matters, not the precision.
3. **The "FP16-ONNX" gains on CPU come from ONNX Runtime**, not from FP16. FP16 in PyTorch on CPU is actually BF16.
4. **The Static ONNX configuration** (QOperator, U8U8, per tensor, MinMax) is suboptimal for both speed and accuracy and does not fit the accelerators (CUDA EP, CoreML EP).
5. **The disastrous ONNX results on CUDA/MPS** come from where the graph actually executes: CPU fallback (the `onnxruntime` / `onnxruntime-gpu` conflict, unsupported operators) and partitioning with copies between devices.

---

## 6. How to verify the hypotheses and what to fix

**Verification:**
- After creating the session, print `ort.get_available_providers()` and `session.get_providers()`. If `CUDAExecutionProvider` is missing on the CUDA machine, hypothesis 3.4/1 is confirmed.
- Set `sess_options.log_severity_level = 1` (or 0) so ORT prints node-to-provider assignments and the number of partitions (CUDA, CoreML).
- Run `pip list | grep onnxruntime` on the CUDA machine. **Only** `onnxruntime-gpu` should be installed.
- Measure FP32 ORT without quantization as a separate reference point for the CPU.

**Benchmark fixes:**
- Pass `device` to `load_saved_model()` instead of calling `get_inference_device()`.
- Add `synchronize()` in `inference_dynamic.predict()`.
- Increase warmup (e.g. to 10) and consider reporting the median next to the mean (it is already computed as `inf_median_ms` but not displayed).
- On CPU, label the FP16 variant as "BF16".

**Technique fixes:**
- `requirements.txt`: remove the unconditional `onnxruntime==1.32.0`, keep the CPU-only build only for macOS and `onnxruntime-gpu` for other platforms.
- Static ONNX: `QuantFormat.QDQ`, `weight_type=QInt8`, `activation_type=QUInt8` (x86) or S8S8, `per_channel=True`, `CalibrationMethod.Entropy`/`Percentile`. On CUDA use TensorRT EP. On a Mac stay on the CPU EP or use native Core ML (coremltools) instead of CoreML EP.
- FP16-ONNX: add `CoreMLExecutionProvider` for MPS, and use IO Binding on CUDA (data stays on the GPU).
- FP16 on CUDA: `model.to(memory_format=torch.channels_last)`, `torch.backends.cudnn.benchmark = True`, and possibly `torch.compile` / CUDA Graphs to reduce kernel overhead.
- Weight-Only INT8: enable `torch.compile` (dequantization fusion) or use torchao `Int8WeightOnlyConfig`. Without that, the technique only saves memory.
- Dynamic INT8: pointless for this architecture. Quantizing convolutions requires static quantization (PT2E / ONNX QDQ).
