"""Vocabulary trimming and student construction on a tiny model (no downloads)."""

import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from tests.make_tiny import make
from tez.distill import build_student, layer_plan, tokenization_agreement, trim_vocab

TEXTS = ["yaar ye movie mast thi", "service bahut ghatiya thi", "यह फ़ोन बहुत अच्छा है", "kal office jaana hai 😊"] * 20


def test_layer_plan():
    assert layer_plan(12, 4) == [0, 4, 7, 11]
    assert layer_plan(12, 2) == [0, 11]


def test_trim_keeps_tokenization_and_build_student(tmp_path: Path):
    make(str(tmp_path / "t"), TEXTS, vocab=400, layers=4, hidden=32)
    tok = AutoTokenizer.from_pretrained(tmp_path / "t")
    teacher = AutoModelForSequenceClassification.from_pretrained(tmp_path / "t").eval()
    s_tok, keep, stats = trim_vocab(tok, TEXTS[:4], tmp_path / "s")
    assert stats["student_vocab"] < stats["teacher_vocab"] or stats["kept_share"] == 1.0
    assert tokenization_agreement(tok, s_tok, TEXTS[:4]) == 1.0
    student = build_student(teacher, keep, [0, 3]).eval()
    # with layers copied, a student containing ALL teacher layers must reproduce the teacher exactly
    full = build_student(teacher, keep, [0, 1, 2, 3]).eval()
    enc_t = tok(TEXTS[:4], padding=True, return_tensors="pt")
    enc_s = s_tok(TEXTS[:4], padding=True, return_tensors="pt")
    with torch.no_grad():
        assert torch.allclose(teacher(**enc_t).logits, full(**enc_s).logits, atol=1e-5)
        assert student(**enc_s).logits.shape == (4, 3)
    assert json.loads((tmp_path / "s" / "tokenizer.json").read_text())["model"]["vocab"]["[CLS]"] == s_tok.cls_token_id
