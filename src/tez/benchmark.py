"""Reproducible CPU benchmark of every variant, on the same machine, in one process.

For each variant:
  quality   macro-F1 / accuracy on the full test set
  size      bytes on disk of the weights
  latency   one request at a time (batch 1) over real test sentences, after a warm-up:
            p50 / p95 / p99 / mean, with 1 thread and with all cores
  throughput  sentences per second at batch 32
The machine, library versions and settings are recorded next to the numbers.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np

from . import data
from .config import LABELS, RESULTS_DIR, SEED
from .modeling import dir_size_mb, labels_of, metrics, save_json
from .runtime import OnnxPredictor, TorchPredictor


def machine() -> dict:
    cpu = "unknown"
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    import onnxruntime
    import torch
    import transformers

    return {
        "cpu": cpu,
        "logical_cores": os.cpu_count(),
        "python": platform.python_version(),
        "os": platform.platform(),
        "torch": torch.__version__,
        "onnxruntime": onnxruntime.__version__,
        "transformers": transformers.__version__,
    }


def torch_size_mb(model) -> float:
    """Serialised size of an in-memory (e.g. dynamically quantised) PyTorch model."""
    import io

    import torch

    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return round(buf.tell() / 1e6, 2)


def make(spec: dict, threads: int):
    if spec["kind"] == "onnx":
        return OnnxPredictor(Path(spec["path"]), threads=threads)
    return TorchPredictor(Path(spec["path"]), threads=threads, int8=spec.get("int8", False))


def quality(pred, rows: list[dict], batch: int = 64) -> tuple[dict, np.ndarray]:
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["text"]))
    probs = np.zeros((len(rows), len(LABELS)), dtype=np.float32)
    for i in range(0, len(order), batch):
        idx = order[i : i + batch]
        probs[idx] = pred.predict([rows[j]["text"] for j in idx])
    return metrics(labels_of(rows), probs.argmax(-1).tolist()), probs


def latency(pred, texts: list[str], warmup: int, n: int, singles: dict | None = None) -> dict:
    for t in texts[:warmup]:
        pred.predict([t])
    times = []
    for t in texts[warmup : warmup + n]:
        s = time.perf_counter()
        p = pred.predict([t])
        times.append((time.perf_counter() - s) * 1000)
        if singles is not None:
            singles[t] = p[0]
    a = np.array(times)
    return {
        "p50_ms": round(float(np.percentile(a, 50)), 3),
        "p95_ms": round(float(np.percentile(a, 95)), 3),
        "p99_ms": round(float(np.percentile(a, 99)), 3),
        "mean_ms": round(float(a.mean()), 3),
        "n": len(a),
    }


def throughput(pred, texts: list[str], batch: int = 32, rounds: int = 8) -> float:
    pred.predict(texts[:batch])
    s = time.perf_counter()
    k = 0
    for r in range(rounds):
        chunk = texts[r * batch : (r + 1) * batch]
        pred.predict(chunk)
        k += len(chunk)
    return round(k / (time.perf_counter() - s), 1)


def run(variants: list[dict], out: Path, warmup: int = 30, n: int = 300, threads_all: int | None = None, limit: int | None = None) -> dict:
    rows = data.load("test")
    if limit:
        rows = rows[:limit]
    texts = [r["text"] for r in rows]
    rng = random.Random(SEED)
    sample = rng.sample(texts, min(len(texts), warmup + n))
    tp_texts = rng.sample(texts, min(len(texts), 32 * 8))
    threads_all = threads_all or os.cpu_count() or 1
    report = {"machine": machine(), "settings": {"warmup": warmup, "requests": n, "threads": [1, threads_all], "throughput_batch": 32, "test_rows": len(rows)}, "variants": []}
    for spec in variants:
        print(f"== {spec['name']}", flush=True)
        entry = {k: v for k, v in spec.items() if k != "path"}
        pred = make(spec, threads_all)
        entry["size_mb"] = torch_size_mb(pred.model) if spec.get("int8") else dir_size_mb(Path(spec.get("size_path", spec["path"])))
        q, probs = quality(pred, rows)
        entry["quality"] = q
        singles: dict = {}
        entry["latency_all_cores"] = latency(pred, sample, warmup, n, singles)
        # dynamic INT8 computes activation scales per batch, so a sentence's score can shift a little
        # with its batch-mates: measure how often the LABEL changes (alone vs. inside a batch of 64)
        idx = {r["text"]: i for i, r in enumerate(rows)}
        common = [t for t in singles if t in idx]
        if common:
            same = [int(np.argmax(singles[t])) == int(np.argmax(probs[idx[t]])) for t in common]
            diff = [float(np.abs(singles[t] - probs[idx[t]]).max()) for t in common]
            entry["batch_consistency"] = {"label_agreement": round(float(np.mean(same)), 4), "max_abs_prob_diff": round(float(np.max(diff)), 4), "n": len(common)}
        entry["throughput_all_cores"] = throughput(pred, tp_texts)
        del pred
        gc.collect()
        pred = make(spec, 1)
        entry["latency_1_thread"] = latency(pred, sample, warmup, n)
        entry["throughput_1_thread"] = throughput(pred, tp_texts)
        del pred
        gc.collect()
        if spec.get("save_probs"):
            np.save(out.parent / f"probs-{spec['name']}.npy", probs)
        print(json.dumps({k: entry[k] for k in ("size_mb", "latency_1_thread", "throughput_all_cores")}), q["macro_f1"], flush=True)
        report["variants"].append(entry)
    base = report["variants"][0]
    for v in report["variants"]:
        v["speedup_vs_first_1_thread"] = round(base["latency_1_thread"]["p50_ms"] / v["latency_1_thread"]["p50_ms"], 2)
        v["speedup_vs_first_all_cores"] = round(base["latency_all_cores"]["p50_ms"] / v["latency_all_cores"]["p50_ms"], 2)
        v["size_vs_first"] = round(base["size_mb"] / v["size_mb"], 2) if v["size_mb"] else None
    save_json(out, report)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("spec", help="JSON list of variants: name, kind (torch|onnx), path, [int8], [size_path]")
    ap.add_argument("--out", default=str(RESULTS_DIR / "benchmark.json"))
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    run(json.loads(Path(a.spec).read_text()), Path(a.out), a.warmup, a.n, limit=a.limit)
