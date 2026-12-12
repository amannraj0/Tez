"""Shared training / evaluation helpers (PyTorch side)."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .config import LABEL2ID, LABELS, MAX_LEN, SEED


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def metrics(y_true: list[int], y_pred: list[int]) -> dict:
    return {
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1_per_class": {l: round(float(v), 4) for l, v in zip(LABELS, f1_score(y_true, y_pred, average=None, labels=[0, 1, 2]))},
        "confusion": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
        "n": len(y_true),
    }


def labels_of(rows: list[dict]) -> list[int]:
    return [LABEL2ID[r["label"]] for r in rows]


@dataclass
class Encoded:
    input_ids: list[list[int]]
    labels: list[int]
    extra: np.ndarray | None = None  # e.g. teacher logits for distillation


def encode(tokenizer, texts: list[str], max_len: int = MAX_LEN) -> list[list[int]]:
    return tokenizer(texts, truncation=True, max_length=max_len, add_special_tokens=True)["input_ids"]


def batches(enc: Encoded, batch_size: int, shuffle: bool, pad_id: int, seed: int = SEED):
    """Length-bucketed batches: sort by length inside chunks so padding stays small (big CPU win)."""
    idx = list(range(len(enc.input_ids)))
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(idx)
        chunk = batch_size * 50
        idx = [i for c in range(0, len(idx), chunk) for i in sorted(idx[c : c + chunk], key=lambda j: len(enc.input_ids[j]))]
        groups = [idx[i : i + batch_size] for i in range(0, len(idx), batch_size)]
        rng.shuffle(groups)
    else:
        idx.sort(key=lambda j: len(enc.input_ids[j]))
        groups = [idx[i : i + batch_size] for i in range(0, len(idx), batch_size)]
    for g in groups:
        L = max(len(enc.input_ids[i]) for i in g)
        ids = torch.full((len(g), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(g), L), dtype=torch.long)
        for r, i in enumerate(g):
            seq = enc.input_ids[i]
            ids[r, : len(seq)] = torch.tensor(seq)
            mask[r, : len(seq)] = 1
        b = {"input_ids": ids, "attention_mask": mask, "labels": torch.tensor([enc.labels[i] for i in g]), "index": g}
        if enc.extra is not None:
            b["extra"] = torch.tensor(enc.extra[g], dtype=torch.float32)
        yield b


@torch.no_grad()
def predict_logits(model, tokenizer, texts: list[str], batch_size: int = 64, max_len: int = MAX_LEN) -> np.ndarray:
    model.eval()
    enc = Encoded(encode(tokenizer, texts, max_len), [0] * len(texts))
    out = np.zeros((len(texts), len(LABELS)), dtype=np.float32)
    for b in batches(enc, batch_size, False, tokenizer.pad_token_id):
        logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
        out[b["index"]] = logits.float().numpy()
    return out


def evaluate(model, tokenizer, rows: list[dict], batch_size: int = 64) -> tuple[dict, np.ndarray]:
    logits = predict_logits(model, tokenizer, [r["text"] for r in rows], batch_size)
    return metrics(labels_of(rows), logits.argmax(-1).tolist()), logits


def linear_schedule(opt, warmup: int, total: int):
    def f(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        return max(0.0, (total - step) / max(1, total - warmup))

    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def count_params(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def dir_size_mb(path: Path, patterns=("*.safetensors", "*.bin", "*.onnx", "*.pt")) -> float:
    path = Path(path)
    files = [path] if path.is_file() else [f for p in patterns for f in path.glob(p)]
    return round(sum(f.stat().st_size for f in files) / 1e6, 2)


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.seconds = time.perf_counter() - self.t


def save_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float) + "\n")


def epochs_for(steps_per_epoch: int, budget_steps: int | None, epochs: float) -> int:
    total = math.ceil(steps_per_epoch * epochs)
    return min(total, budget_steps) if budget_steps else total
