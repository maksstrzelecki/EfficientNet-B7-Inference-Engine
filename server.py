import asyncio
import io
import logging
import time
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError

from inference import (
    LoadedModel,
    Preprocess,
    get_inference_device,
    load_model,
    predict_batch,
)

logger = logging.getLogger(__name__)
logging.getLogger("uvicorn.access").disabled = True
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S"
)

MAX_BATCH_SIZE = 8
BATCH_TIMEOUT = 0.015
MAX_QUEUE_SIZE = 128
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024
MAX_FILES_PER_REQUEST = 16


class InvalidImageError(Exception):
    """PIL can't decode an image"""


def decode_and_prep(image_data: bytes, preprocess: Preprocess) -> tuple[torch.Tensor, float]:
    start = time.perf_counter()
    try:
        with Image.open(io.BytesIO(image_data)) as image:
            rgb = image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as e:
        raise InvalidImageError() from e
    tensor = preprocess(rgb)
    decode_ms = (time.perf_counter() - start) * 1000
    return tensor, decode_ms


async def read_upload(upload: UploadFile) -> bytes:
    too_large = HTTPException(
        status_code=413,
        detail=f"Image '{upload.filename}' exceeds 10 MiB",
    )
    if upload.size is not None and upload.size > MAX_FILE_SIZE_BYTES:
        raise too_large

    image_data = await upload.read(MAX_FILE_SIZE_BYTES + 1)
    if len(image_data) > MAX_FILE_SIZE_BYTES:
        raise too_large
    return image_data


async def read_and_prep(
    preprocess: Preprocess,
    upload: UploadFile,
    loop: asyncio.AbstractEventLoop,
) -> tuple[torch.Tensor, dict[str, float]]:
    timings: dict[str, float] = {}

    start = time.perf_counter()
    image_data = await read_upload(upload)
    timings["upload_read_time_ms"] = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    try:
        tensor, decode_ms = await loop.run_in_executor(
            None,
            decode_and_prep,
            image_data,
            preprocess,
        )
    except InvalidImageError:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid or unsupported image: '{upload.filename}'",
        )
    except Exception:
        logger.exception("Preprocessing failed for %s", upload.filename)
        raise HTTPException(
            status_code=500,
            detail="Failed to preprocess image"
        )
    total_ms = (time.perf_counter() - start) * 1000
    timings["decode_and_prep_time_ms"] = decode_ms
    timings["executor_wait_time_ms"] = total_ms - decode_ms

    return tensor, timings


class BatchRequest:
    __slots__ = ("enqueue_time", "future", "image_tensor", "timings", "top_k")

    def __init__(self, image_tensor: torch.Tensor, top_k: int, timings: dict):
        self.image_tensor = image_tensor
        self.top_k = top_k
        self.timings = timings
        self.enqueue_time = time.perf_counter()
        self.future = asyncio.get_running_loop().create_future()


async def submit_and_await(
    queue: asyncio.Queue,
    prepared: list[tuple[torch.Tensor, dict[str, float]]],
    top_k: int,
) -> list[list[dict]]:
    if queue.maxsize - queue.qsize() < len(prepared):
        raise HTTPException(status_code=503, detail="Server busy, not enough queue capacity")

    requests = []
    for tensor, timings in prepared:
        req = BatchRequest(image_tensor=tensor, top_k=top_k, timings=timings)
        queue.put_nowait(req)
        requests.append(req)

    try:
        return await asyncio.gather(*(req.future for req in requests))
    except BaseException as e:
        for req in requests:
            if not req.future.done():
                req.future.cancel()
        if isinstance(e, Exception):
            logger.error(f"Inference failed: {e}")
            raise HTTPException(status_code=500, detail="Internal inference error")
        raise


async def collect_batch(queue: asyncio.Queue) -> list[BatchRequest]:
    batch: list[BatchRequest] = []

    while not batch:
        req = await queue.get()
        if not req.future.cancelled():
            batch.append(req)

    deadline = time.perf_counter() + BATCH_TIMEOUT

    while len(batch) < MAX_BATCH_SIZE:
        while not queue.empty() and len(batch) < MAX_BATCH_SIZE:
            req = queue.get_nowait()
            if not req.future.cancelled():
                batch.append(req)

        if len(batch) >= MAX_BATCH_SIZE:
            break

        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            break

        try:
            req = await asyncio.wait_for(queue.get(), timeout=remaining)
            if not req.future.cancelled():
                batch.append(req)
        except TimeoutError:
            break

    return batch


async def batch_processor(app: FastAPI):
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = app.state.batch_queue
    loaded: LoadedModel = app.state.loaded

    while True:
        batch = []
        try:
            batch = await collect_batch(queue)

            dequeue_time = time.perf_counter()
            for req in batch:
                req.timings["queue_wait_time_ms"] = (dequeue_time - req.enqueue_time) * 1000

            items_to_predict = [(req.image_tensor, req.top_k) for req in batch]

            batch_results = await loop.run_in_executor(
                None,
                predict_batch,
                items_to_predict,
                loaded,
            )

            for req, (predictions, batch_timings) in zip(batch, batch_results):
                if not req.future.done():
                    req.timings.update(batch_timings)
                    req.future.set_result(predictions)

        except asyncio.CancelledError:
            while not queue.empty():
                req = queue.get_nowait()
                if not req.future.done():
                    req.future.cancel()
            break
        except Exception as e:
            logger.exception("Batch inference failed")
            for req in batch:
                if not req.future.done():
                    req.future.set_exception(e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    device = get_inference_device()
    app.state.loaded = load_model(device=str(device))

    app.state.batch_queue = asyncio.Queue(maxsize=MAX_QUEUE_SIZE)
    worker_task = asyncio.create_task(batch_processor(app))

    yield

    worker_task.cancel()
    await asyncio.gather(worker_task, return_exceptions=True)
    del app.state.loaded


app = FastAPI(title="EfficientNet-B7 Image Classification", lifespan=lifespan)


@app.middleware("http")
async def measure_request_latency(request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    server_latency = (time.perf_counter() - start) * 1000

    logger.info(
        "HTTP %s %s | status=%d | server latency=%.2f ms",
        request.method,
        request.url.path,
        response.status_code,
        server_latency
    )
    return response


@app.get("/health")
def health():
    return {"status": "ok", "model": "efficientnet_b7"}


@app.post("/predict")
async def classify(file: UploadFile = File(), top_k: int = Query(5, ge=1, le=1000)):
    if app.state.batch_queue.full():
        raise HTTPException(status_code=503, detail="Server busy, queue is full")

    loop = asyncio.get_running_loop()
    loaded: LoadedModel = app.state.loaded
    tensor, timings = await read_and_prep(loaded.preprocess, file, loop)
    predictions_list = await submit_and_await(
        app.state.batch_queue, [(tensor, timings)], top_k
    )

    return {
        "predictions": predictions_list[0],
        "timings": timings,
    }


@app.post("/predict-bulk")
async def classify_batch(
    files: list[UploadFile] = File(...),
    top_k: int = Query(5, ge=1, le=1000),
):
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    if len(files) > MAX_FILES_PER_REQUEST:
        raise HTTPException(
            status_code=413,
            detail=f"Too many files in one request (max {MAX_FILES_PER_REQUEST})",
        )

    if app.state.batch_queue.maxsize - app.state.batch_queue.qsize() < len(files):
        raise HTTPException(status_code=503, detail="Server busy, not enough queue capacity")

    loaded: LoadedModel = app.state.loaded
    loop = asyncio.get_running_loop()
    prepared = await asyncio.gather(
        *(read_and_prep(loaded.preprocess, upload, loop) for upload in files)
    )

    predictions_list = await submit_and_await(
        app.state.batch_queue, prepared, top_k
    )

    results = [
        {
            "filename": upload.filename,
            "predictions": predictions,
            "timings": timings,
        }
        for upload, (_, timings), predictions in zip(files, prepared, predictions_list)
    ]

    return {
        "count": len(results),
        "results": results,
    }
