"""Tez API: Hindi + Hinglish sentiment from the distilled, INT8-quantised ONNX student.

Runtime: ONNX Runtime + the Rust `tokenizers` library. No PyTorch in the image.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field, field_validator

from .. import __version__
from ..config import LABELS, RESULTS_DIR, ROOT, SERVING_DIR
from ..runtime import OnnxPredictor
from ..text import clean, script
from .batcher import MicroBatcher

WEB_DIST = Path(os.environ.get("TEZ_WEB_DIST", ROOT / "web" / "dist"))
MODEL_FILE = os.environ.get("TEZ_MODEL_FILE", "model.int8.onnx")
EXAMPLES = [
    {"text": "Yaar ye movie toh ekdum mast thi, must watch!", "note": "Hinglish, positive"},
    {"text": "Bhai service itni ghatiya thi, kabhi nahi jaunga wapas", "note": "Hinglish, negative"},
    {"text": "Kal office jaana hai, meeting 10 baje hai", "note": "Hinglish, neutral"},
    {"text": "यह फ़ोन बहुत अच्छा है, बैटरी पूरे दिन चलती है।", "note": "Hindi, positive"},
    {"text": "डिलीवरी बहुत देर से आई और पैकेट भी टूटा हुआ था।", "note": "Hindi, negative"},
    {"text": "Movie was okay types, songs acche the but story boring thi", "note": "Code-mixed, mixed feelings"},
    {"text": "Itna wait karwaya, phir bhi order cancel. Great service 🙄", "note": "Sarcasm"},
    {"text": "Happy birthday bhai! Bhagwan tumhe khush rakhe 🎉", "note": "Hinglish with emoji"},
]


class ClassifyIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000, description="Hindi, Hinglish or English text")

    @field_validator("text")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text is empty")
        return v


class BatchIn(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=64)

    @field_validator("texts")
    @classmethod
    def _each(cls, v: list[str]) -> list[str]:
        if any((not t.strip()) or len(t) > 1000 for t in v):
            raise ValueError("every text must be 1-1000 non-blank characters")
        return v


def _result(probs: np.ndarray, extra: dict | None = None) -> dict:
    i = int(np.argmax(probs))
    return {"label": LABELS[i], "confidence": round(float(probs[i]), 4), "scores": {l: round(float(p), 4) for l, p in zip(LABELS, probs, strict=True)}, **(extra or {})}


def _load_json(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def _score(pred, texts: list[str]):
    fn = getattr(pred, "predict_bucketed", None)
    return fn(texts) if fn else pred.predict(texts)


def create_app(model_dir: Path | None = None, max_batch: int | None = None, max_wait_ms: float | None = None) -> FastAPI:
    model_dir = Path(model_dir or os.environ.get("TEZ_MODEL_DIR", SERVING_DIR))
    max_batch = max_batch if max_batch is not None else int(os.environ.get("TEZ_MAX_BATCH", "32"))
    max_wait_ms = max_wait_ms if max_wait_ms is not None else float(os.environ.get("TEZ_MAX_WAIT_MS", "4"))
    threads = int(os.environ.get("TEZ_THREADS", str(min(4, os.cpu_count() or 1))))
    st: dict = {}
    reg = CollectorRegistry()
    m_req = Counter("tez_requests_total", "Classification requests", ["endpoint", "label"], registry=reg)
    m_lat = Histogram("tez_request_seconds", "End-to-end request latency", ["endpoint"], registry=reg, buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
    m_batch = Histogram("tez_batch_size", "Sentences per model call", registry=reg, buckets=(1, 2, 4, 8, 16, 32, 64))
    m_model = Histogram("tez_model_seconds", "Time inside ONNX Runtime per call", registry=reg, buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25))
    recent = deque(maxlen=2000)
    batch_sizes = deque(maxlen=2000)

    def on_batch(n: int, ms: float) -> None:
        m_batch.observe(n)
        m_model.observe(ms / 1000)
        batch_sizes.append(n)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        pred = OnnxPredictor(model_dir / MODEL_FILE, threads=threads, tokenizer_dir=model_dir)
        st["pred"] = pred
        st["card"] = _load_json(model_dir / "model_card.json") or {}
        st["summary"] = _load_json(RESULTS_DIR / "summary.json")
        st["loadtest"] = _load_json(RESULTS_DIR / "loadtest.json")
        st["started"] = time.time()
        pred.predict(["warm up", "गर्म"])  # first call allocates; keep it off the request path
        st["batcher"] = MicroBatcher(lambda texts: _score(pred, [clean(t) or t for t in texts]), max_batch, max_wait_ms, on_batch)
        st["batcher"].start()
        yield
        await st["batcher"].stop()

    app = FastAPI(
        title="Tez",
        version=__version__,
        lifespan=lifespan,
        description="Fast Hindi + Hinglish sentiment. A MuRIL teacher distilled into a small student, exported to ONNX and quantised to INT8.",
    )
    app.add_middleware(GZipMiddleware, minimum_size=1024)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, exc: RequestValidationError):
        return JSONResponse(
            {"error": "invalid request", "details": [{"field": ".".join(str(x) for x in e["loc"][1:]), "problem": e["msg"]} for e in exc.errors()][:10]}, status_code=422
        )

    @app.get("/healthz", tags=["ops"])
    def healthz():
        return {"status": "ok"}

    @app.get("/readyz", tags=["ops"])
    def readyz():
        if "pred" not in st:
            return JSONResponse({"status": "loading"}, status_code=503)
        return {"status": "ready", "model": st["card"].get("variant", MODEL_FILE), "max_batch": max_batch, "max_wait_ms": max_wait_ms, "threads": threads}

    @app.get("/metrics", tags=["ops"])
    def metrics():
        return Response(generate_latest(reg), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/classify", tags=["sentiment"])
    async def classify(body: ClassifyIn):
        t0 = time.perf_counter()
        probs, info = await st["batcher"].submit(body.text)
        ms = (time.perf_counter() - t0) * 1000
        res = _result(probs, {"latency_ms": round(ms, 3), **info, "script": script(body.text)})
        m_req.labels("classify", res["label"]).inc()
        m_lat.labels("classify").observe(ms / 1000)
        recent.append(ms)
        return res

    @app.post("/v1/classify/batch", tags=["sentiment"])
    async def classify_batch(body: BatchIn):
        t0 = time.perf_counter()
        probs = _score(st["pred"], [clean(t) or t for t in body.texts])
        ms = (time.perf_counter() - t0) * 1000
        m_lat.labels("batch").observe(ms / 1000)
        for p in probs:
            m_req.labels("batch", LABELS[int(np.argmax(p))]).inc()
        return {"results": [_result(p) for p in probs], "latency_ms": round(ms, 3), "batch_size": len(body.texts)}

    @app.post("/v1/explain", tags=["sentiment"])
    def explain(body: ClassifyIn):
        """Which words drove the prediction? Leave each word out once and see how the score moves."""
        text = clean(body.text) or body.text
        words = re.findall(r"\S+", text)[:40]
        t0 = time.perf_counter()
        variants = [text] + [" ".join(words[:i] + words[i + 1 :]) or "." for i in range(len(words))]
        probs = st["pred"].predict(variants)
        base = probs[0]
        k = int(np.argmax(base))
        imp = [{"word": w, "importance": round(float(base[k] - probs[i + 1][k]), 4), "pushes": LABELS[int(np.argmax(base - probs[i + 1]))]} for i, w in enumerate(words)]
        return {
            **_result(base),
            "words": imp,
            "tokens": st["pred"].tok.tokens(text)[:80],
            "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
            "model_calls": 1,
            "sentences_scored": len(variants),
        }

    @app.get("/api/examples", tags=["site"])
    def examples():
        return EXAMPLES

    @app.get("/api/summary", tags=["site"])
    def summary():
        if not st.get("summary"):
            raise HTTPException(404, "no results yet")
        return {**st["summary"], "loadtest": st.get("loadtest")}

    @app.get("/api/stats", tags=["site"])
    def stats():
        lat = np.array(recent) if recent else None
        return {
            "uptime_s": round(time.time() - st["started"], 1),
            "requests": len(recent),
            "p50_ms": round(float(np.percentile(lat, 50)), 3) if lat is not None else None,
            "p99_ms": round(float(np.percentile(lat, 99)), 3) if lat is not None else None,
            "avg_batch": round(float(np.mean(batch_sizes)), 2) if batch_sizes else None,
            "model": st["card"].get("variant"),
            "max_batch": max_batch,
            "threads": threads,
        }

    if (WEB_DIST / "index.html").exists():
        app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            files = {p.name: p for p in WEB_DIST.iterdir() if p.is_file()}
            return FileResponse(files[path]) if path in files else FileResponse(WEB_DIST / "index.html")

    return app


app = create_app()
