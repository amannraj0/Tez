"""Make the student: trim the vocabulary, keep a few of the teacher's layers, distil.

1. Vocabulary trimming. MuRIL's 197k-token vocabulary covers 17 languages; its embedding
   table is 64% of the model. We keep the tokens our data actually uses plus every
   single-character piece (so any unseen word can still be spelled out instead of
   becoming [UNK]). The tokenizer keeps its exact normaliser and pre-tokeniser.
2. Layer selection. The student copies k evenly spaced layers of the fine-tuned teacher
   (k=4: layers 0, 4, 7, 11), so it starts from a good place instead of from scratch.
3. Knowledge distillation (Hinton et al. 2015). The student learns from the teacher's
   softened probabilities as well as the gold labels:
       loss = a * CE(student, gold) + (1 - a) * T^2 * KL(teacher_T || student_T)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast

from . import data
from .config import ARTIFACTS, MAX_LEN
from .modeling import Encoded, Timer, batches, count_params, encode, evaluate, labels_of, linear_schedule, predict_logits, save_json, set_seed

# ------------------------------------------------------------------ vocabulary trimming


def trim_vocab(teacher_tok, texts: list[str], out_dir: Path) -> tuple[PreTrainedTokenizerFast, list[int], dict]:
    vocab = teacher_tok.get_vocab()  # token -> id
    used = set(teacher_tok.all_special_ids)
    for ids in teacher_tok(texts, add_special_tokens=False)["input_ids"]:
        used.update(ids)
    singles = {i for t, i in vocab.items() if len(t) == 1 or (t.startswith("##") and len(t) == 3)}
    keep = sorted(used | singles)  # old ids, original order preserved
    new_vocab = {}
    id2tok = {i: t for t, i in vocab.items()}
    for new_id, old_id in enumerate(keep):
        new_vocab[id2tok[old_id]] = new_id
    spec = json.loads(teacher_tok.backend_tokenizer.to_str())
    spec["model"]["vocab"] = new_vocab
    # special-token ids inside the post-processor and added_tokens must follow the new numbering
    for at in spec.get("added_tokens", []):
        at["id"] = new_vocab[at["content"]]
    pp = spec.get("post_processor") or {}
    for st in (pp.get("special_tokens") or {}).values():
        st["ids"] = [new_vocab[t] for t in st["tokens"]]
    for k in ("sep", "cls"):
        if isinstance(pp.get(k), list):
            pp[k][1] = new_vocab[pp[k][0]]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tokenizer.json").write_text(json.dumps(spec, ensure_ascii=False))
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(out_dir / "tokenizer.json"),
        unk_token=teacher_tok.unk_token,
        pad_token=teacher_tok.pad_token,
        cls_token=teacher_tok.cls_token,
        sep_token=teacher_tok.sep_token,
        mask_token=teacher_tok.mask_token,
        model_max_length=MAX_LEN,
    )
    tok.save_pretrained(out_dir)
    stats = {"teacher_vocab": len(vocab), "student_vocab": len(keep), "from_data": len(used), "single_chars": len(singles), "kept_share": round(len(keep) / len(vocab), 4)}
    return tok, keep, stats


def tokenization_agreement(teacher_tok, student_tok, texts: list[str]) -> float:
    """Share of texts that tokenize to exactly the same pieces with both vocabularies."""
    a = teacher_tok(texts, add_special_tokens=False)["input_ids"]
    b = student_tok(texts, add_special_tokens=False)["input_ids"]
    same = sum(teacher_tok.convert_ids_to_tokens(x) == student_tok.convert_ids_to_tokens(y) for x, y in zip(a, b))
    return round(same / max(1, len(texts)), 4)


# ------------------------------------------------------------------ student construction


def layer_plan(n_teacher: int, k: int) -> list[int]:
    return sorted({int(round(x)) for x in np.linspace(0, n_teacher - 1, k)})


def build_student(teacher, keep_ids: list[int], layers: list[int]) -> BertForSequenceClassification:
    tcfg = teacher.config
    cfg = BertConfig(**{**tcfg.to_dict(), "num_hidden_layers": len(layers), "vocab_size": len(keep_ids)})
    cfg.architectures = ["BertForSequenceClassification"]
    student = BertForSequenceClassification(cfg)
    tb, sb = teacher.bert, student.bert
    with torch.no_grad():
        sb.embeddings.word_embeddings.weight.copy_(tb.embeddings.word_embeddings.weight[torch.tensor(keep_ids)])
        sb.embeddings.position_embeddings.load_state_dict(tb.embeddings.position_embeddings.state_dict())
        sb.embeddings.token_type_embeddings.load_state_dict(tb.embeddings.token_type_embeddings.state_dict())
        sb.embeddings.LayerNorm.load_state_dict(tb.embeddings.LayerNorm.state_dict())
        for i, l in enumerate(layers):
            sb.encoder.layer[i].load_state_dict(tb.encoder.layer[l].state_dict())
        if tb.pooler is not None and sb.pooler is not None:
            sb.pooler.load_state_dict(tb.pooler.state_dict())
        student.classifier.load_state_dict(teacher.classifier.state_dict())
    return student


# ------------------------------------------------------------------ distillation


def distill(
    teacher_dir: Path,
    n_layers: int = 4,
    epochs: float = 5.0,
    lr: float = 6e-5,
    alpha: float = 0.3,
    temperature: float = 2.0,
    batch_size: int = 32,
    out: Path | None = None,
    limit: int | None = None,
    teacher_logits: Path | None = None,
) -> dict:
    """alpha=1.0 turns distillation off (labels only): the ablation that shows what the teacher adds."""
    set_seed()
    teacher_dir = Path(teacher_dir)
    tag = f"student-l{n_layers}" + ("-nokd" if alpha >= 1.0 else "")
    out = Path(out or ARTIFACTS / tag)
    t_tok = AutoTokenizer.from_pretrained(teacher_dir)
    teacher = AutoModelForSequenceClassification.from_pretrained(teacher_dir)
    train_rows, val_rows, test_rows = data.load("train"), data.load("val"), data.load("test")
    if limit:
        train_rows, val_rows, test_rows = train_rows[:limit], val_rows[: limit // 4], test_rows[: limit // 4]

    # teacher soft labels for the training set (cached: shared by every student)
    t_logits = None
    if teacher_logits and Path(teacher_logits).exists():
        t_logits = np.load(teacher_logits)
        if len(t_logits) != len(train_rows):
            t_logits = None
    if t_logits is None:
        t_logits = predict_logits(teacher, t_tok, [r["text"] for r in train_rows])
        if teacher_logits:
            np.save(teacher_logits, t_logits)

    s_tok, keep, vstats = trim_vocab(t_tok, [r["text"] for r in train_rows + val_rows], out)
    vstats["test_tokenization_identical"] = tokenization_agreement(t_tok, s_tok, [r["text"] for r in test_rows])
    layers = layer_plan(teacher.config.num_hidden_layers, n_layers)
    student = build_student(teacher, keep, layers)
    del teacher

    enc = Encoded(encode(s_tok, [r["text"] for r in train_rows]), labels_of(train_rows), extra=t_logits)
    steps_per_epoch = -(-len(train_rows) // batch_size)
    total = int(steps_per_epoch * epochs)
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.01)
    sched = linear_schedule(opt, int(0.06 * total), total)
    best, step, log, t0 = -1.0, 0, [], time.perf_counter()
    T = temperature
    for ep in range(int(-(-epochs // 1))):
        student.train()
        for b in batches(enc, batch_size, True, s_tok.pad_token_id, seed=100 + ep):
            if step >= total:
                break
            logits = student(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
            ce = F.cross_entropy(logits, b["labels"])
            if alpha < 1.0:
                kd = F.kl_div(F.log_softmax(logits / T, -1), F.softmax(b["extra"] / T, -1), reduction="batchmean") * T * T
                loss = alpha * ce + (1 - alpha) * kd
            else:
                loss = ce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 50 == 0:
                print(f"[{tag}] step {step}/{total} loss {loss.item():.4f} {time.perf_counter() - t0:.0f}s", flush=True)
        m, _ = evaluate(student, s_tok, val_rows)
        log.append({"epoch": ep + 1, "val_macro_f1": m["macro_f1"], "seconds": round(time.perf_counter() - t0, 1)})
        print(f"[{tag}] epoch {ep + 1}: val macro-F1 {m['macro_f1']}", flush=True)
        if m["macro_f1"] > best:
            best = m["macro_f1"]
            student.save_pretrained(out, safe_serialization=True)
            s_tok.save_pretrained(out)
    train_seconds = time.perf_counter() - t0
    best_student = AutoModelForSequenceClassification.from_pretrained(out)
    with Timer() as t:
        test_m, _ = evaluate(best_student, s_tok, test_rows)
    result = {
        "name": tag,
        "layers": layers,
        "n_layers": n_layers,
        "alpha": alpha,
        "temperature": T,
        "epochs": epochs,
        "lr": lr,
        "train_seconds": round(train_seconds, 1),
        "params": count_params(best_student),
        "vocab": vstats,
        "best_val_macro_f1": best,
        "history": log,
        "test": test_m,
        "test_eval_seconds": round(t.seconds, 1),
    }
    save_json(out / "metrics.json", result)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--epochs", type=float, default=5.0)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--teacher-logits")
    ap.add_argument("--out")
    a = ap.parse_args()
    r = distill(Path(a.teacher), a.layers, a.epochs, a.lr, a.alpha, a.temperature, out=a.out, limit=a.limit, teacher_logits=a.teacher_logits)
    print(r["name"], r["vocab"], r["test"]["macro_f1"])
