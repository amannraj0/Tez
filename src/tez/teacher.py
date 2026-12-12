"""Fine-tune the teacher: MuRIL (BERT-base trained on 17 Indian languages, incl. transliterated text).

Two modes, both measured:
  full : every weight except the 197k-token word-embedding table is trained
  lora : PEFT LoRA adapters (r=16) on the attention projections, everything else frozen
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from . import data
from .config import ARTIFACTS, LABEL2ID, LABELS, MAX_LEN, TEACHER_BASE
from .modeling import Encoded, Timer, batches, count_params, encode, evaluate, labels_of, linear_schedule, save_json, set_seed


def build(base: str, mode: str):
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL2ID)
    if mode == "full":
        # The word-embedding table is 151M of MuRIL's 237M weights. Freezing it makes CPU training
        # ~1.5x faster and barely moves accuracy: the transformer layers do the task adaptation.
        model.base_model.embeddings.word_embeddings.weight.requires_grad_(False)
    else:
        from peft import LoraConfig, TaskType, get_peft_model

        cfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32, lora_dropout=0.1, target_modules=["query", "value"])
        model = get_peft_model(model, cfg)
    return tok, model


def train(
    mode: str = "full",
    base: str = TEACHER_BASE,
    epochs: float = 3.0,
    lr: float | None = None,
    batch_size: int = 32,
    max_len: int = MAX_LEN,
    out: Path | None = None,
    limit: int | None = None,
    threads: int | None = None,
) -> dict:
    set_seed()
    if threads:
        torch.set_num_threads(threads)
    out = Path(out or ARTIFACTS / f"teacher-{mode}")
    lr = lr or (3e-5 if mode == "full" else 5e-4)
    tok, model = build(base, mode)
    train_rows, val_rows, test_rows = data.load("train"), data.load("val"), data.load("test")
    if limit:
        train_rows, val_rows, test_rows = train_rows[:limit], val_rows[: limit // 4], test_rows[: limit // 4]
    enc = Encoded(encode(tok, [r["text"] for r in train_rows], max_len), labels_of(train_rows))
    steps_per_epoch = -(-len(train_rows) // batch_size)
    total = int(steps_per_epoch * epochs)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = linear_schedule(opt, int(0.06 * total), total)
    log, best, step, t0 = [], -1.0, 0, time.perf_counter()
    for ep in range(int(-(-epochs // 1))):
        model.train()
        for b in batches(enc, batch_size, True, tok.pad_token_id, seed=ep):
            if step >= total:
                break
            loss = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], labels=b["labels"]).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 50 == 0:
                print(f"[{mode}] step {step}/{total} loss {loss.item():.4f} {time.perf_counter() - t0:.0f}s", flush=True)
        m, _ = evaluate(model, tok, val_rows)
        log.append({"epoch": ep + 1, "step": step, "val_macro_f1": m["macro_f1"], "seconds": round(time.perf_counter() - t0, 1)})
        print(f"[{mode}] epoch {ep + 1}: val macro-F1 {m['macro_f1']}", flush=True)
        if m["macro_f1"] > best:
            best = m["macro_f1"]
            save_model(model, tok, out, mode)
    train_seconds = time.perf_counter() - t0
    # reload the best checkpoint and evaluate on test
    best_model = AutoModelForSequenceClassification.from_pretrained(out)
    with Timer() as t:
        test_m, logits = evaluate(best_model, tok, test_rows)
    result = {
        "mode": mode,
        "base": base,
        "epochs": epochs,
        "lr": lr,
        "batch_size": batch_size,
        "max_len": max_len,
        "train_rows": len(train_rows),
        "train_seconds": round(train_seconds, 1),
        "steps": step,
        "threads": torch.get_num_threads(),
        "params": count_params(model),
        "best_val_macro_f1": best,
        "history": log,
        "test": test_m,
        "test_eval_seconds": round(t.seconds, 1),
    }
    save_json(out / "metrics.json", result)
    return result


def save_model(model, tok, out: Path, mode: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if mode == "lora":
        import copy

        model = copy.deepcopy(model).merge_and_unload()  # a plain model; the copy keeps training intact
    model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "lora"], default="full")
    ap.add_argument("--base", default=TEACHER_BASE)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out")
    a = ap.parse_args()
    r = train(a.mode, a.base, a.epochs, a.lr, a.batch_size, out=a.out, limit=a.limit)
    print({k: r[k] for k in ("mode", "train_seconds", "best_val_macro_f1")}, r["test"]["macro_f1"])
