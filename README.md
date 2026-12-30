# EfficientNet-B7 inference API

Image classification using pretrained TorchVision weights and FastAPI.

## Model

Links: [official TorchVision model documentation](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.efficientnet_b7.html) · [EfficientNet paper](https://arxiv.org/abs/1905.11946).

| Property | Value |
| --- | --- |
| Weights | `EfficientNet_B7_Weights.DEFAULT` (`IMAGENET1K_V1`) |
| Parameters | 66,347,960 |
| Model input | Float tensor `(N, 3, 600, 600)` after preprocessing; one image: `(1, 3, 600, 600)` |
| Model output | Logits `(N, 1000)` for ImageNet-1K classes |
| API output | Top-k class IDs, names, and softmax probabilities |
| Example class names | `tench`, `goldfish`, `great white shark` |

The weights' preprocessing accepts PIL images or image tensors, resizes the
shorter edge to 600 using bicubic interpolation, and center-crops to 600 × 600.
Pixels are scaled to `[0, 1]`, then normalized with mean
`[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`.
This project converts uploaded images to RGB and uses `weights.transforms()`.
Softmax is applied across all 1,000 logits before selecting top-k results.

## Install and start the server

Install Python and run the commands below from the project directory.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

### Windows (PowerShell)

Install 64-bit Python with the Python launcher (`py`), then run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

If PowerShell blocks activation, use the virtual environment's Python directly
(activation is optional):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000
```

For Command Prompt (`cmd.exe`), activate the environment with
`.venv\Scripts\activate.bat`, then use the same `python -m` commands above.

The requirements skip `uvloop` on Windows, where Uvicorn uses Python's built-in
`asyncio` event loop (see [Uvicorn event loop documentation](https://uvicorn.dev/concepts/event-loop/)).

### Server startup

Startup loads the model once per server process. The device is selected
automatically: CUDA if available, otherwise Apple MPS if available, otherwise CPU.
Up to five requests per process can run the inference pipeline concurrently;
additional requests wait for a slot.

Interactive API documentation: <http://127.0.0.1:8000/docs>.

### Where the model is stored

TorchVision downloads the pretrained weights (approximately 255 MB) on first use
and reuses the cached download on subsequent starts. The default cache file is
`~/.cache/torch/hub/checkpoints/efficientnet_b7_lukemelas-c5b4e57e.pth`.
The cache location can change through PyTorch configuration, such as `TORCH_HOME`
(see [PyTorch Hub cache documentation](https://docs.pytorch.org/docs/stable/hub.html#where-are-my-downloaded-models-saved)).
Internet access is needed if the weights are not already cached.

In addition, `load_model()` saves the loaded model's state dictionary to
`efficientnet_b7.pth` in the **current working directory** on every load. Starting
the server from this project directory therefore creates `./efficientnet_b7.pth`.
This local copy is an export; the current implementation loads pretrained weights
through TorchVision rather than reading this file. A failed export is logged and
does not prevent the model from loading.

### Distillation checkpoints

The comparison reports use three trained EfficientNet-B0 checkpoints. Download
the files from [the distillation weights release](https://github.com/maksstrzelecki/EfficientNet-B7-Inference-Engine/releases/tag/distillation-weights-v1)
and save them at the following paths relative to the repository root.

| Download | Local path | Experiment |
| --- | --- | --- |
| `baseline_b0_imagenetv2_1000c.pth` | `baseline_b0_imagenetv2_1000c.pth` | ImageNetV2, 1,000 classes, trained without distillation |
| `student_b0_imagenetv2_1000c.pth` | `student_b0_imagenetv2_1000c.pth` | ImageNetV2, 1,000 classes, distilled from B7 |
| `student_b0.pth` | `distillation/student_b0.pth` | Imagenette, trained by distillation on 10 classes |

The FastAPI server uses the TorchVision B7 weights described above. See the
[ImageNetV2 report](distillation/RESULTS_IMAGENETV2.md) and the
[Imagenette comparison](distillation/RESULTS_10_VS_1000_CLASSES.md) for the
experiment setup and results.

## API

### Health check

```bash
curl http://127.0.0.1:8000/health
```

Returns `{"status": "ok", "model": "efficientnet_b7"}`.

### Prediction request

`POST /predict` accepts `multipart/form-data` with one required field, `file`,
containing an image readable by Pillow, such as JPEG or PNG. The uploaded file
must be at most 10 MiB (10,485,760 bytes). The image is converted to RGB.

The optional query parameter `top_k` controls how many predictions are returned:
an integer from 1 to 1000, defaulting to 5.

```bash
curl -X POST 'http://127.0.0.1:8000/predict?top_k=3' \
  -F 'file=@image.jpg'
```

Invalid or unsupported images return HTTP 400; files over 10 MiB return 413.
Missing files or invalid `top_k` values return 422.

### Prediction response

A successful request returns HTTP 200 with JSON. Example with `top_k=1`
(values are illustrative):

```json
{
  "predictions": [
    {"class_id": 281, "class_name": "tabby", "probability": 0.87}
  ],
  "timings": {
    "upload_read_time": 0.05,
    "image_decode_time": 3.2,
    "queue_time": 0.01,
    "preprocessing_time": 12.5,
    "inference_time": 150.0,
    "postprocessing_time": 0.8
  }
}
```

Predictions are sorted by decreasing probability. `class_id` is the zero-based
ImageNet-1K class index, `class_name` is its label, and `probability` is its softmax
probability between 0 and 1. Softmax uses all 1,000 classes, so the returned top-k
probabilities need not sum to 1.

All timing values are in **milliseconds**, measured per request:

| Field | Measures |
| --- | --- |
| `upload_read_time` | Checking the uploaded file's size and reading its bytes from the server-side upload file. Excludes network upload and multipart parsing. |
| `image_decode_time` | Opening the image bytes with Pillow and converting the image to RGB. |
| `queue_time` | Waiting to acquire one of the five inference slots. Excludes earlier framework/thread-pool waiting. |
| `preprocessing_time` | RGB conversion inside `predict()`, resizing, cropping, normalization, adding the batch dimension, and moving the tensor to the selected device. Includes device synchronization. |
| `inference_time` | The model forward pass, with device synchronization so GPU execution completes before the timer stops. |
| `postprocessing_time` | Softmax, selecting top-k classes, transferring results to Python values, and building the prediction list. |

The sum of these stages is not the full HTTP request duration: it excludes
framework overhead, multipart parsing, response serialization, and network time.
The server also logs a separate `server latency` measured by HTTP middleware,
from entering the middleware until the response is produced by the downstream
handler. It is logged only, not included in the JSON, and does not measure delivery
of the response body to the client.

## Benchmark client

With the server running, use a second terminal with the virtual environment
activated:

```bash
python client.py --url http://127.0.0.1:8000/predict \
  --image-path /path/to/image.jpg \
  --total-requests 100 --concurrency 10
```

| Argument | Meaning | Default |
| --- | --- | --- |
| `--url` | Prediction endpoint URL; may include a query such as `?top_k=3`. | `http://127.0.0.1:8000/predict` |
| `--image-path` | Path to the image sent with every request. | Required |
| `--total-requests` | Total number of requests; must be positive. | `100` |
| `--concurrency` | Maximum simultaneous client requests; must be positive. | `100` |

The client reads the image once, sends it repeatedly, and prints every response's
`timings` fields plus `client_latency`, all in milliseconds. Lines appear in
completion order; the request number identifies the scheduled request.

`client_latency` measures the HTTP POST from immediately before sending until the
full response is received. It includes HTTP/network overhead and server waiting
and processing, but excludes reading the image from disk, waiting for the client's
concurrency slot, and parsing the response JSON.

The final line reports total requests, elapsed benchmark time in seconds, and
throughput in requests per second. Benchmark time includes client-side waiting
for concurrency slots. Requests use a 60-second HTTPX timeout; HTTP errors or
request failures raise an exception and stop the benchmark.

Show available arguments with `python client.py --help`.


## Quantization Benchmarks

The project includes an evaluation suite (`benchmark_quantization.py`) to measure the performance impact, file size reduction, and accuracy preservation of various model quantization techniques. You can run the benchmark targeting different backends using the `--device` flag.

Below are the benchmark results collected across different hardware architectures.

Benchmarks were run on 1000 different classes with 10 samples per class. Images come from ImageNetV2.

### CPU (x86 / x64)

Run with: `python benchmark_quantization.py --device cpu --test-size custom --num-classes 200 --samples-per-class 5`

| Variant (Module) | Size | Compression | Inference (avg) | Speedup | Top-1 Acc | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| 0\. Baseline (FP32) | 254.69 MB | 1.00x | 790.14 ms | 1.00x | 82.3% | 
| 1\. Half-Precision (FP16) | 127.55 MB | 2.00x | 581.44 ms | 1.36x | 82.5% | 
| 2\. Half-Precision (FP16-ONNX) | 126.57 MB | 2.01x | 452.00 ms | 1.75x | 82.4% | 
| 3\. Weight-Only (INT8) | 66.50 MB | 3.83x | 833.76 ms | 0.95x | 82.3% | 
| 4\. Dynamic (INT8) | 247.38 MB | 1.03x | 784.52 ms | 1.01x | 82.4% | 
| 5\. Static ONNX | 64.54 MB | 3.95x | 664.07 ms | 1.19x | 78.5% | 

### CUDA (NVIDIA GPU)

Run with: `python benchmark_quantization.py --device cuda --test-size custom --num-classes 200 --samples-per-class 5`

| Variant (Module) | Size | Compression | Inference (avg) | Speedup | Top-1 Acc | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| 0\. Baseline (FP32) | 254.71 MB | 1.00x | 43.87 ms | 1.00x | 82.3% | 
| 1\. Half-Precision (FP16) | 127.57 MB | 2.00x | 46.64 ms | 0.94x | 82.2% | 
| 2\. Half-Precision (FP16-ONNX) | - | - | - | - | - | 
| 3\. Weight-Only (INT8) | 66.52 MB | 3.83x | 60.78 ms | 0.72x | 82.3% | 
| 4\. Dynamic (INT8) | 247.40 MB | 1.03x | 45.03 ms | 0.97x | 82.4% | 
| 5\. Static ONNX | - | - | - | - | - | 

### MPS (Apple Silicon)

Run with: `python benchmark_quantization.py --device mps --test-size custom --num-classes 200 --samples-per-class 5`

| Variant (Module) | Size | Compression | Inference (avg) | Speedup | Top-1 Acc |
| ----- | ----- | ----- | ----- | ----- | ----- |
| 0. Baseline (FP32) | 254.69 MB | 1.00x | 244.10 ms | 1.00x | 82.3% |
| 1. Half-Precision (FP16) | 127.55 MB | 2.00x | 190.40 ms | 1.28x | 82.2% |
| 2. Half-Precision (FP16-ONNX) | 126.57 MB | 2.01x | 422.51 ms | 0.58x | 82.4% |
| 3. Weight-Only (INT8) | 66.50 MB | 3.83x | 267.43 ms | 0.91x | 82.3% |
| 4. Dynamic (INT8) | 247.38 MB | 1.03x | 244.42 ms | 1.00x | 82.4% |
| 5. Static ONNX | 64.54 MB | 3.95x | 7748.34 ms | 0.03x | 78.4% |

### Conclusions from quantization tests

- **Accuracy is preserved** by FP16/BF16, Weight-Only INT8 and Dynamic INT8 (differences of ±0.2 pp are just ±2 images out of 1000). Only **Static ONNX loses ~4 pp**, because weights are quantized per tensor (`per_channel=False`) with MinMax calibration. EfficientNet's depthwise convolutions are very sensitive to that.
- **Half-Precision is the only technique that gives a speedup without trade-offs**: 1.36x on CPU and 1.28x on MPS. On CPU it actually runs in **BF16**, so the gain depends on hardware BF16 support. On CUDA (0.94x) there is no gain: with batch size 1 the GPU is limited by kernel launch overhead, and the FP32 baseline already uses TF32 Tensor Cores.
- **FP16-ONNX gets its CPU speedup (1.75x) from ONNX Runtime itself** (operator fusion, faster kernels, lower per-op overhead), not from FP16. The CPU execution provider mostly computes in FP32. On MPS it is slower (0.58x) because the session runs on the CPU (CoreML is not in its provider list).
- **Weight-Only INT8 reduces size by 3.8x but is slower everywhere** (0.72–0.95x). Weights are dequantized to float on every forward pass and the convolution still runs in FP32.
- **Dynamic INT8 has no effect** (1.00x, 1.03x compression). It quantizes only `Linear` layers, and EfficientNet-B7 has a single one (the classifier).
- **Static ONNX gives the best compression (3.95x) but only 1.19x on CPU**, which is slower than plain ONNX Runtime. Causes: U8U8 kernels, the QOperator format, and many INT8↔FP32 conversions around SiLU/Sigmoid/Mul. On MPS (0.03x), CoreML does not support the quantized operators, so the graph is split into hundreds of CoreML/CPU fragments.
- **The ONNX variants were skipped on CUDA** (0.02–0.10x). The most likely cause is that ONNX Runtime ran on the CPU: `onnxruntime` and `onnxruntime-gpu` are both installed and conflict with each other. In addition, the CUDA provider does not support QOperator INT8 ops.

**Recommendation:** use FP16 on MPS and BF16/FP16-ONNX on CPU. On CUDA, keep FP32 for now. Static INT8 needs to be reworked (QDQ format, `QInt8` per-channel weights, TensorRT on CUDA) before it is useful.

See [docs/quantization-benchmark-analysis.md](docs/quantization-benchmark-analysis.md) for the detailed analysis.


## Python usage

```python
from inference import load_model, predict

loaded = load_model()  # CPU by default for direct Python usage
predictions, timings = predict("image.jpg", loaded, top_k=3)
print(predictions)
print(timings)  # preprocessing, inference, and postprocessing times in ms
```
