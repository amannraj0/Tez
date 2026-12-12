"""Stretch goal: can a small open LLM do better? LoRA-tune Qwen2.5-0.5B for the same task.

Qwen2.5-0.5B (Apache-2.0, 494M parameters) gets a 3-way classification head and LoRA adapters
(r=16) on its attention projections. Same data, same test set, same metrics, plus the cost:
training time, latency and CPU-hours per million predictions.
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from . import data
from .config import ARTIFACTS, LABEL2ID, LABELS, LLM_BASE, SEED
from .modeling import Encoded, batches, count_params, labels_of, linear_schedule, metrics, save_json, set_seed


def stratified(rows: list[dict], n: int) -> list[dict]:
    rng = random.Random(SEED)
    out = []
    for lab in LABELS:
        g = [r for r in rows if r["label"] == lab]
        rng.shuffle(g)
        out += g[: n // len(LABELS)]
    rng.shuffle(out)
    return out


@torch.no_grad()
def predict(model, tok, texts: list[str], max_len: int, batch_size: int = 32) -> np.ndarray:
    model.eval()
    enc = Encoded(tok(texts, truncation=True, max_length=max_len)["input_ids"], [0] * len(texts))
    out = np.zeros((len(texts), len(LABELS)), dtype=np.float32)
    for b in batches(enc, batch_size, False, tok.pad_token_id):
        out[b["index"]] = F.softmax(model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits.float(), -1).numpy()
    return out


def run(
    base: str = LLM_BASE,
    n_train: int = 6000,
    epochs: float = 1.0,
    lr: float = 2e-4,
    batch_size: int = 16,
    max_len: int = 96,
    out: Path | None = None,
    limit_test: int | None = None,
) -> dict:
    from peft import LoraConfig, TaskType, get_peft_model

    set_seed()
    out = Path(out or ARTIFACTS / "llm-lora")
    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL2ID, dtype=torch.float32)
    model.config.pad_token_id = tok.pad_token_id
    total_params = sum(p.numel() for p in model.parameters())
    lcfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(model, lcfg)
    train_rows = stratified(data.load("train"), n_train)
    test_rows = data.load("test")[:limit_test] if limit_test else data.load("test")
    enc = Encoded(tok([r["text"] for r in train_rows], truncation=True, max_length=max_len)["input_ids"], labels_of(train_rows))
    total = int(-(-len(train_rows) // batch_size) * epochs)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = linear_schedule(opt, int(0.05 * total), total)
    step, t0 = 0, time.perf_counter()
    model.train()
    for ep in range(int(-(-epochs // 1))):
        for b in batches(enc, batch_size, True, tok.pad_token_id, seed=200 + ep):
            if step >= total:
                break
            loss = F.cross_entropy(model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits.float(), b["labels"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 25 == 0:
                print(f"[llm] step {step}/{total} loss {loss.item():.4f} {time.perf_counter() - t0:.0f}s", flush=True)
    train_seconds = time.perf_counter() - t0
    s = time.perf_counter()
    probs = predict(model, tok, [r["text"] for r in test_rows], max_len)
    eval_seconds = time.perf_counter() - s
    m = metrics(labels_of(test_rows), probs.argmax(-1).tolist())
    # latency, one request at a time, all cores
    texts = [r["text"] for r in test_rows[:60]]
    for t in texts[:10]:
        predict(model, tok, [t], max_len)
    lat = []
    for t in texts[10:60]:
        s = time.perf_counter()
        predict(model, tok, [t], max_len)
        lat.append((time.perf_counter() - s) * 1000)
    lat = np.array(lat)
    tput = len(test_rows) / eval_seconds
    result = {
        "name": "qwen2.5-0.5b-lora",
        "base": base,
        "train_rows": len(train_rows),
        "epochs": epochs,
        "lr": lr,
        "max_len": max_len,
        "train_seconds": round(train_seconds, 1),
        "steps": step,
        "params": {"total": total_params, "trainable": count_params(model)["trainable"]},
        "size_mb_fp32": round(total_params * 4 / 1e6, 1),
        "test": m,
        "latency_all_cores": {
            "p50_ms": round(float(np.percentile(lat, 50)), 1),
            "p95_ms": round(float(np.percentile(lat, 95)), 1),
            "p99_ms": round(float(np.percentile(lat, 99)), 1),
            "n": len(lat),
        },
        "throughput_all_cores_batch32": round(tput, 1),
        "threads": torch.get_num_threads(),
        "cpu_hours_per_million": round(1e6 / tput / 3600 * torch.get_num_threads(), 2),
    }
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "probs-test.npy", probs)
    save_json(out / "metrics.json", result)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=LLM_BASE)
    ap.add_argument("--n-train", type=int, default=6000)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit-test", type=int)
    ap.add_argument("--out")
    a = ap.parse_args()
    r = run(a.base, a.n_train, a.epochs, batch_size=a.batch_size, out=a.out, limit_test=a.limit_test)
    print({k: r[k] for k in ("train_seconds", "latency_all_cores", "cpu_hours_per_million")}, r["test"]["macro_f1"])
