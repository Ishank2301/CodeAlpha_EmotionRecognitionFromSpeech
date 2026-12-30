"""One private classifier. Inputs exist in memory only during the request."""
from contextlib import closing
from hashlib import sha256
from hmac import compare_digest
from pathlib import Path
import sqlite3
import threading

from ai_edge_litert.interpreter import Interpreter
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

ROOT = Path(__file__).resolve().parent
DB = (ROOT / "report.sqlite").as_uri() + "?mode=ro&immutable=1"
app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
lock = threading.Lock()
model = Interpreter(model_path=str(ROOT / "classifier.tflite"), num_threads=1)
model.allocate_tensors()
source = model.get_input_details()[0]
target = model.get_output_details()[0]


def query(sql):
    with closing(sqlite3.connect(DB, uri=True)) as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute(sql)]


def infer(x):
    with lock:
        try:
            model.set_tensor(source["index"], x)
            model.invoke()
            scores = model.get_tensor(target["index"])[0]
        finally:
            model.set_tensor(source["index"], np.zeros(source["shape"], dtype="float32"))
    labels = query("SELECT label FROM classes ORDER BY idx")
    if len(labels) != len(scores) or not np.isfinite(scores).all() or abs(float(scores.sum())-1) > .01:
        raise HTTPException(503, "Classifier unavailable")
    return {row["label"]: float(value) for row, value in zip(labels, scores)}


@app.middleware("http")
async def privacy(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "private, no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = (
        "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
        "connect-src 'self'; img-src blob: data:; frame-ancestors 'none'; base-uri 'none'"
    )
    return response


@app.get("/")
def index():
    return FileResponse(ROOT / "index.html")


@app.get("/api/health")
def health():
    scores = infer(np.zeros(source["shape"], dtype="float32"))
    return {"status": "ok", "database": "sqlite", "runtime": "LiteRT",
            "classes": len(scores), "input_shape": source["shape"].tolist()}


@app.get("/api/metrics")
def metrics():
    return query("SELECT * FROM metrics ORDER BY id")


def authorize(request):
    header = request.headers.get("authorization", "")
    expected = query("SELECT digest FROM owner")[0]["digest"]
    if (request.headers.get("sec-fetch-site", "same-origin") != "same-origin"
            or not header.startswith("Bearer ")
            or not compare_digest(sha256(header[7:].encode()).hexdigest(), expected)):
        raise HTTPException(401, "Owner key required")


@app.post("/api/access")
def access(request: Request):
    authorize(request)
    return {"authorized": True}


@app.post("/api/predict")
async def predict(request: Request):
    authorize(request)
    if (request.headers.get("content-type") != "application/octet-stream"
            or request.headers.get("content-length") != str(SIZE)):
        raise HTTPException(422, "Invalid input")
    payload = await request.body()
    if len(payload) != SIZE:
        raise HTTPException(422, "Invalid size")
    x = await run_in_threadpool(preprocess, payload)
    return await run_in_threadpool(infer, x)


SIZE = 66150 * 4


def preprocess(payload):
    import os
    os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    import librosa

    y = np.frombuffer(payload, dtype="<f4")
    if not np.isfinite(y).all() or np.max(np.abs(y)) > 4:
        raise HTTPException(422, "Invalid waveform")
    kwargs = dict(y=y, sr=22050, hop_length=512)
    mfcc = librosa.feature.mfcc(**kwargs, n_mfcc=40, n_fft=2048)
    mel = librosa.feature.melspectrogram(**kwargs, n_mels=128)
    features = np.vstack([
        mfcc, librosa.feature.delta(mfcc), librosa.feature.delta(mfcc, order=2),
        librosa.power_to_db(mel, ref=np.max), librosa.feature.chroma_stft(**kwargs),
        librosa.feature.zero_crossing_rate(y, hop_length=512),
        librosa.feature.rms(y=y, hop_length=512),
    ]).T
    stats = query("SELECT mean, scale FROM scaler ORDER BY idx")
    means = np.array([s["mean"] for s in stats])
    scales = np.array([s["scale"] for s in stats])
    return ((features - means) / scales).astype("float32")[None, :, :]
