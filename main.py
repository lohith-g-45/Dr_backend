import io
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from fastapi import FastAPI, Header, HTTPException, UploadFile, File
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from PIL import Image

from sync_store import StorageRejected, StorageUnavailable, create_store

app = FastAPI()

# uvicorn configures this logger at INFO, so these lines reach the host's logs.
_log = logging.getLogger("uvicorn.error")

API_KEY = os.environ.get("DR_BACKEND_API_KEY")

# Absolute paths anchored to this file, so the server works no matter
# which directory uvicorn is launched from.
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "sync_data.db"
MODEL_PATH = BASE_DIR / "model" / "dr_5class_v1_qwk0.80_f32.tflite"
# /model-info keeps reporting the original model name so its output is unchanged
# for existing clients; the file actually served is MODEL_PATH above.
MODEL_INFO_FILE = "model/dr_5class_v1_qwk0.80.keras"
MODEL_VERSION = "v1-qwk0.80"
CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]

# Upload limits for /predict, checked before the image is decoded. Decoding a
# large photo needs several times its pixel count in RAM, and the target host
# has 512 MB.
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 13_000_000
# Allowance for multipart framing when judging the Content-Length header.
MULTIPART_OVERHEAD_BYTES = 64 * 1024

# Record types the phone is allowed to sync (matches the app's 4 tables).
ALLOWED_RECORD_TYPES = ("patient", "visit", "image", "diagnosis")

# ---------- Memory logging (Linux only; silent where /proc is missing) ----------
def read_proc_memory_mb(status_path: str = "/proc/self/status"):
    """Return (current_rss_mb, peak_rss_mb) from VmRSS / VmHWM, or None when
    the file is missing (Windows) or does not contain both fields."""
    try:
        with open(status_path, encoding="ascii", errors="replace") as f:
            text = f.read()
    except OSError:
        return None
    kib = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        if key in ("VmRSS", "VmHWM"):
            parts = rest.split()
            if len(parts) >= 1 and parts[0].isdigit():
                kib[key] = int(parts[0])
    if "VmRSS" not in kib or "VmHWM" not in kib:
        return None
    return kib["VmRSS"] / 1024.0, kib["VmHWM"] / 1024.0


def log_startup_memory(status_path: str = "/proc/self/status") -> None:
    """One log line after the model has loaded. Never raises."""
    try:
        mem = read_proc_memory_mb(status_path)
        if mem is None:
            return
        rss_mb, peak_mb = mem
        _log.info("startup_mem rss_mb=%.1f peak_mb=%.1f", rss_mb, peak_mb)
    except Exception:
        pass


def log_predict_memory(pixels: int, status_path: str = "/proc/self/status") -> None:
    """One log line per successful /predict: image size in megapixels and the
    process's current and peak resident memory. Carries no filename, image
    content, key or patient data. Never raises."""
    try:
        mem = read_proc_memory_mb(status_path)
        if mem is None:
            return
        rss_mb, peak_mb = mem
        _log.info("predict_mem mp=%.2f rss_mb=%.1f peak_mb=%.1f", pixels / 1e6, rss_mb, peak_mb)
    except Exception:
        pass


# ---------- Startup: load model once ----------
interpreter = Interpreter(model_path=str(MODEL_PATH))
interpreter.allocate_tensors()
_input_index = interpreter.get_input_details()[0]["index"]
_output_index = interpreter.get_output_details()[0]["index"]
log_startup_memory()

# A TFLite interpreter is not safe to share between threads, and each request
# holds a decoded image in memory, so one prediction runs at a time.
_inference_lock = threading.Lock()


# ---------- API key check ----------
def check_api_key(x_api_key: Optional[str] = Header(None)):
    if not API_KEY:
        raise HTTPException(status_code=500, detail="Server has no API key configured")
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


# ---------- Sync storage ----------
# SQLite file by default. When DATABASE_URL is set (a Postgres connection string, kept in
# the host's environment settings and never written down anywhere else) the records go to
# Postgres instead so they survive restarts. Postgres is only contacted when /sync or
# /sync/status is used, so an unreachable database cannot stop the server from starting
# and never affects /predict. The URL is never logged or returned.
store = create_store(os.environ.get("DATABASE_URL"), DB_PATH)
_log.info("sync_storage=%s", store.name)

SYNC_UNAVAILABLE_DETAIL = "Sync storage is temporarily unavailable. Please try again later."
# The phone stores 52-bit random ids; the database column is a signed 64-bit integer.
MAX_RECORD_ID = 2**63 - 1
MIN_RECORD_ID = -(2**63)


# ---------- Health ----------
@app.get("/health")
def health():
    return {"status": "ok"}


# ---------- Model info ----------
@app.get("/model-info")
def model_info(x_api_key: Optional[str] = Header(None)):
    check_api_key(x_api_key)
    return {
        "model_file": MODEL_INFO_FILE,
        "version": MODEL_VERSION,
    }


# ---------- Sync ----------
def validate_sync_records(records: list[dict]) -> None:
    """Reject the whole batch with a 422 if any record is malformed, before
    anything is written (so a bad batch never leaves partial data behind)."""
    errors = []
    for i, rec in enumerate(records):
        if not isinstance(rec, dict):
            errors.append({"index": i, "field": "(record)", "error": "must be a JSON object"})
            continue
        if rec.get("record_type") not in ALLOWED_RECORD_TYPES:
            errors.append({
                "index": i,
                "field": "record_type",
                "error": f"must be one of {list(ALLOWED_RECORD_TYPES)}",
                "received": str(rec.get("record_type"))[:50],
            })
        rid = rec.get("record_id")
        if not isinstance(rid, int) or isinstance(rid, bool):
            errors.append({"index": i, "field": "record_id", "error": "must be an integer"})
        elif not MIN_RECORD_ID <= rid <= MAX_RECORD_ID:
            errors.append({"index": i, "field": "record_id", "error": "must fit in a signed 64-bit integer"})
        if not isinstance(rec.get("payload"), dict):
            errors.append({"index": i, "field": "payload", "error": "must be a JSON object"})
    if errors:
        raise HTTPException(status_code=422, detail=errors)


@app.post("/sync")
def sync_records(records: list[dict], x_api_key: Optional[str] = Header(None)):
    check_api_key(x_api_key)
    validate_sync_records(records)
    now = datetime.now(timezone.utc)
    try:
        inserted, updated = store.upsert_records(records, now)
    except StorageRejected:
        raise HTTPException(status_code=422, detail=[{
            "field": "payload",
            "error": "contains data the database cannot store",
        }])
    except StorageUnavailable:
        raise HTTPException(status_code=503, detail=SYNC_UNAVAILABLE_DETAIL, headers={"Retry-After": "60"})
    return {"inserted": inserted, "updated": updated, "total_received": len(records)}


@app.get("/sync/status")
def sync_status(x_api_key: Optional[str] = Header(None)):
    check_api_key(x_api_key)
    try:
        counts = store.counts()
    except StorageUnavailable:
        raise HTTPException(status_code=503, detail=SYNC_UNAVAILABLE_DETAIL, headers={"Retry-After": "60"})
    # "storage" says where records go; no connection details are ever included.
    return {"storage": store.name, **counts}


# ---------- Preprocessing (must match training exactly) ----------
def preprocess_image(image_bytes, target_size=224):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    del gray
    # Same box as findNonZero + boundingRect, without building a point list of
    # every non-black pixel (that list was the largest allocation). The mask
    # gives (0, 0, 0, 0) when it is empty, where findNonZero gave None.
    x, y, w, h = cv2.boundingRect(thresh)
    del thresh
    if w > 0 and h > 0:
        img = img[y:y+h, x:x+w]

    img = cv2.resize(img, (target_size, target_size))

    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    img = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)

    img = img.astype(np.float32)  # NO /255 — EfficientNetB3 expects raw 0-255
    return np.expand_dims(img, axis=0)


# ---------- Predict ----------
@app.middleware("http")
async def reject_oversized_predict(request, call_next):
    """Refuse an obviously oversized /predict body from its Content-Length
    header, before the multipart body is read. (Uploads sent without a
    Content-Length are still caught by validate_upload.)"""
    if request.method == "POST" and request.url.path == "/predict":
        length = request.headers.get("content-length", "")
        if length.isdigit() and int(length) > MAX_UPLOAD_BYTES + MULTIPART_OVERHEAD_BYTES:
            return JSONResponse(
                status_code=413,
                content={"detail": f"File too large (limit {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)"},
            )
    return await call_next(request)


def validate_upload(image_bytes: bytes) -> int:
    """Cheap checks that run before any decoding or preprocessing: size in
    bytes, then the pixel count read from the image header only. Returns the
    pixel count."""
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File too large (limit {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)",
        )
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Could not process image: empty file")
    try:
        with Image.open(io.BytesIO(image_bytes)) as im:  # reads the header, not the pixels
            width, height = im.size
    except Image.DecompressionBombError:
        raise HTTPException(status_code=413, detail="Image too large (limit 13 megapixels)")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not process image: not a valid image file")
    if width * height > MAX_PIXELS:
        raise HTTPException(
            status_code=413,
            detail=f"Image too large: {width}x{height} (limit 13 megapixels)",
        )
    return width * height


def predict_from_bytes(image_bytes: bytes):
    """Decode + preprocess + run the model, one request at a time."""
    with _inference_lock:
        try:
            input_tensor = preprocess_image(image_bytes)
        except Exception:
            # A header that parses but pixel data that does not (e.g. a
            # truncated file). The library's own message is not shown to clients.
            raise HTTPException(status_code=400, detail="Could not process image: not a valid image file")
        interpreter.set_tensor(_input_index, input_tensor)
        interpreter.invoke()
        return interpreter.get_tensor(_output_index)[0].copy()


@app.post("/predict")
async def predict(file: UploadFile = File(...), x_api_key: Optional[str] = Header(None)):
    check_api_key(x_api_key)
    # Read at most one byte past the limit so an oversized upload is never
    # held in memory in full.
    image_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    pixels = validate_upload(image_bytes)
    preds = await run_in_threadpool(predict_from_bytes, image_bytes)
    probs = {CLASS_NAMES[i]: float(preds[i]) for i in range(len(CLASS_NAMES))}
    top_class = CLASS_NAMES[int(np.argmax(preds))]
    log_predict_memory(pixels)

    return JSONResponse({
        "predictions": probs,
        "top_class": top_class,
        "model_version": MODEL_VERSION
    })