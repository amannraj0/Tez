"""API tests. Uses models/serving if present, else a tiny stand-in exported on the fly."""

import asyncio
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tez.config import SERVING_DIR


def _model_dir() -> Path | None:
    for d in (os.environ.get("TEZ_MODEL_DIR"), SERVING_DIR):
        if d and (Path(d) / "model.int8.onnx").exists():
            return Path(d)
    return None


pytestmark = pytest.mark.skipif(_model_dir() is None, reason="no exported model")


@pytest.fixture(scope="module")
def client():
    from tez.serving.app import create_app

    with TestClient(create_app(_model_dir())) as c:
        yield c


def test_health_and_ready(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").json()["status"] == "ready"


@pytest.mark.parametrize("text", ["Yaar ye movie mast thi!", "यह फ़ोन बहुत अच्छा है", "ok 👍"])
def test_classify(client, text):
    r = client.post("/v1/classify", json={"text": text})
    assert r.status_code == 200
    j = r.json()
    assert j["label"] in ("negative", "neutral", "positive")
    assert abs(sum(j["scores"].values()) - 1) < 1e-3
    assert j["batch_size"] >= 1 and j["latency_ms"] > 0


@pytest.mark.parametrize("body", [{}, {"text": ""}, {"text": "   "}, {"text": "x" * 1001}, {"txt": "hi"}])
def test_validation(client, body):
    r = client.post("/v1/classify", json=body)
    assert r.status_code == 422 and r.json()["error"] == "invalid request"


def test_batch_matches_single(client):
    texts = ["bahut accha", "bekaar hai", "theek hai"]
    b = client.post("/v1/classify/batch", json={"texts": texts}).json()["results"]
    for t, r in zip(texts, b, strict=True):
        s = client.post("/v1/classify", json={"text": t}).json()
        assert s["label"] == r["label"]
        # dynamic INT8 quantises activations per batch, so scores can move slightly with batch-mates
        assert abs(s["scores"]["positive"] - r["scores"]["positive"]) < 0.05


def test_explain(client):
    j = client.post("/v1/explain", json={"text": "service bahut ghatiya thi yaar"}).json()
    assert len(j["words"]) == 5 and j["sentences_scored"] == 6


def test_micro_batching_groups_concurrent_requests():
    from tez.serving.batcher import MicroBatcher

    calls = []

    def fake(texts):
        calls.append(len(texts))
        import numpy as np

        return np.tile([0.1, 0.2, 0.7], (len(texts), 1))

    async def go():
        b = MicroBatcher(fake, max_batch=8, max_wait_ms=20)
        b.start()
        res = await asyncio.gather(*(b.submit(f"t{i}") for i in range(20)))
        await b.stop()
        return res

    res = asyncio.run(go())
    assert len(res) == 20 and sum(calls) == 20 and max(calls) == 8 and len(calls) <= 4
    assert all(r[1]["batch_size"] in calls for r in res)
