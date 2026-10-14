import os
import sqlite3
import json
from datetime import datetime, timezone
from typing import Optional

import cv2
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, Header, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse

app = FastAPI()

API_KEY = os.environ.get("DR_BACKEND_API_KEY")
DB_PATH = "sync_data.db"
MODEL_PATH = "model/dr_5class_v1_qwk0.80.keras"
MODEL_VERSION = "v1-qwk0.80"
CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]

# ---------- Startup: load model once ----------
model = tf.keras.models.load_model(MODEL_PATH)


# ---------- API key check ----------
def check_api_key(x_api_key: Optional[str] = Header(None)):
    if not API_KEY:
        raise HTTPException(status_code=500, detail="Server has no API key configured")
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


# ---------- DB setup ----------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS synced_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            record_type TEXT NOT NULL,
            record_id INTEGER NOT NULL,
            payload TEXT NOT NULL,
            synced_at TEXT NOT NULL,
            UNIQUE(record_type, record_id)
        )
    """)
    conn.commit()
    conn.close()

init_db()


# ---------- Health ----------
@app.get("/health")
def health():
    return {"status": "ok"}


# ---------- Model info ----------
@app.get("/model-info")
def model_info(x_api_key: Optional[str] = Header(None)):
    check_api_key(x_api_key)
    return {"model_file": MODEL_PATH, "version": MODEL_VERSION}


# ---------- Sync ----------
@app.post("/sync")
def sync_records(records: list[dict], x_api_key: Optional[str] = Header(None)):
    check_api_key(x_api_key)
    conn = sqlite3.connect(DB_PATH)
    inserted, updated = 0, 0
    now = datetime.now(timezone.utc).isoformat()
    for rec in records:
        rtype = rec["record_type"]
        rid = rec["record_id"]
        payload = json.dumps(rec["payload"])
        existing = conn.execute(
            "SELECT id FROM synced_records WHERE record_type=? AND record_id=?",
            (rtype, rid)
        ).fetchone()
        if existing:
            conn.execute(
                "UPDATE synced_records SET payload=?, synced_at=? WHERE record_type=? AND record_id=?",
                (payload, now, rtype, rid)
            )
            updated += 1
        else:
            conn.execute(
                "INSERT INTO synced_records (record_type, record_id, payload, synced_at) VALUES (?, ?, ?, ?)",
                (rtype, rid, payload, now)
            )
            inserted += 1
    conn.commit()
    conn.close()
    return {"inserted": inserted, "updated": updated, "total_received": len(records)}


@app.get("/sync/status")
def sync_status(x_api_key: Optional[str] = Header(None)):
    check_api_key(x_api_key)
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT record_type, COUNT(*) FROM synced_records GROUP BY record_type"
    ).fetchall()
    conn.close()
    return {r[0]: r[1] for r in rows}


# ---------- Preprocessing (must match training exactly) ----------
def preprocess_image(image_bytes, target_size=224):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    coords = cv2.findNonZero(thresh)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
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
@app.post("/predict")
async def predict(file: UploadFile = File(...), x_api_key: Optional[str] = Header(None)):
    check_api_key(x_api_key)
    image_bytes = await file.read()
    try:
        input_tensor = preprocess_image(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not process image: {e}")

    preds = model.predict(input_tensor)[0]
    probs = {CLASS_NAMES[i]: float(preds[i]) for i in range(len(CLASS_NAMES))}
    top_class = CLASS_NAMES[int(np.argmax(preds))]

    return JSONResponse({
        "predictions": probs,
        "top_class": top_class,
        "model_version": MODEL_VERSION
    })