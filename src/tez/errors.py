"""Where does the model fail? Slice the test set the ways that matter for Indian text.

  script        romanised Hinglish tweets vs Devanagari Hindi reviews
  code-mixing   CMI buckets: how evenly Hindi and English words are mixed
  length        short / medium / long
  emoji         with / without emoji
plus teacher-vs-student agreement and the most confident mistakes (profanity filtered out for display).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from . import data
from .config import LABEL2ID, LABELS
from .modeling import metrics, save_json

EMOJI = re.compile("[\U0001f300-\U0001faff☀-➿]")
# words never shown on the website, even inside an error example
_BLOCK = {
    "allah",
    "ram",
    "modi",
    "modiji",
    "pm",
    "bjp",
    "congress",
    "rahul",
    "guru",
    "satguru",
    "god",
    "jesus",
    "bhagwan",
    "mandir",
    "masjid",
    "imaan",
    "hindu",
    "muslim",
    "bc",
    "mc",
    "bsdk",
    "bhosdike",
    "bhosdi",
    "chutiya",
    "chutiye",
    "madarchod",
    "behenchod",
    "bhenchod",
    "randi",
    "gaand",
    "gandu",
    "harami",
    "kutta",
    "kutte",
    "kamina",
    "kamine",
    "saala",
    "sala",
    "lund",
    "lauda",
    "fuck",
    "fucking",
    "shit",
    "bitch",
    "bastard",
    "asshole",
    "slut",
    "whore",
    "porn",
    "sex",
    "nude",
    "rape",
    "terrorist",
    "jihadi",
    "pakistani",
    "kejriwal",
    "pappu",
    "chowkidar",
    "andhbhakt",
    "bhakt",
    "librandu",
    "sickular",
}


def displayable(text: str) -> bool:
    words = set(re.findall(r"[a-z]+", text.lower()))
    return not (words & _BLOCK) and len(text) < 220 and text.count("@user") <= 2 and not re.search(r"\d{7,}", text)


def bucket_cmi(c: float) -> str:
    return "low mixing (CMI < 20)" if c < 20 else ("medium mixing (20-40)" if c < 40 else "heavy mixing (40+)")


def bucket_len(n: int) -> str:
    return "short (< 12 words)" if n < 12 else ("medium (12-25)" if n <= 25 else "long (> 25)")


def slices(rows: list[dict]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    add = lambda k, i: out.setdefault(k, []).append(i)
    for i, r in enumerate(rows):
        add("script: " + ("romanised Hinglish" if r["source"] == "sentimix" else "Devanagari Hindi"), i)
        if r["source"] == "sentimix":
            add("code-mixing: " + bucket_cmi(r["cmi"]), i)
        add("length: " + bucket_len(len(r["text"].split())), i)
        add("emoji: " + ("yes" if EMOJI.search(r["text"]) else "no"), i)
    return out


def analyse(probs: np.ndarray, rows: list[dict], teacher_probs: np.ndarray | None = None, name: str = "model") -> dict:
    y = np.array([LABEL2ID[r["label"]] for r in rows])
    p = probs.argmax(-1)
    report = {"model": name, "overall": metrics(y.tolist(), p.tolist()), "slices": []}
    for key, idx in sorted(slices(rows).items()):
        idx = np.array(idx)
        entry = {
            "slice": key,
            "n": int(len(idx)),
            "macro_f1": round(float(f1_score(y[idx], p[idx], average="macro", labels=[0, 1, 2])), 4),
            "accuracy": round(float((y[idx] == p[idx]).mean()), 4),
        }
        if teacher_probs is not None:
            tp = teacher_probs.argmax(-1)
            entry["teacher_macro_f1"] = round(float(f1_score(y[idx], tp[idx], average="macro", labels=[0, 1, 2])), 4)
        report["slices"].append(entry)
    # the most common confusion pairs
    pairs = {}
    for a, b in zip(y, p):
        if a != b:
            k = f"{LABELS[a]} → {LABELS[b]}"
            pairs[k] = pairs.get(k, 0) + 1
    report["confusions"] = sorted(({"pair": k, "count": v} for k, v in pairs.items()), key=lambda d: -d["count"])
    if teacher_probs is not None:
        tp = teacher_probs.argmax(-1)
        agree = tp == p
        report["teacher_agreement"] = round(float(agree.mean()), 4)
        dis = ~agree
        report["when_they_disagree"] = {
            "n": int(dis.sum()),
            "student_right": int(((p == y) & dis).sum()),
            "teacher_right": int(((tp == y) & dis).sum()),
            "both_wrong": int(((p != y) & (tp != y) & dis).sum()),
        }
    # confident mistakes, a few per slice type, safe to display
    conf = probs.max(-1)
    wrong = [i for i in np.argsort(-conf) if p[i] != y[i] and displayable(rows[i]["text"])]
    examples, seen = [], {}
    for i in wrong:
        tag = "Devanagari Hindi" if rows[i]["source"] != "sentimix" else ("heavy mixing" if rows[i]["cmi"] >= 40 else "Hinglish")
        if seen.get(tag, 0) >= 5:
            continue
        seen[tag] = seen.get(tag, 0) + 1
        examples.append({"text": rows[i]["text"], "gold": rows[i]["label"], "predicted": LABELS[p[i]], "confidence": round(float(conf[i]), 3), "kind": tag, "cmi": rows[i]["cmi"]})
        if len(examples) >= 15:
            break
    report["examples"] = examples
    return report


def run(probs_path: Path, out: Path, teacher_probs_path: Path | None = None, name: str = "model") -> dict:
    probs = np.load(probs_path)
    rows = data.load("test")[: len(probs)]  # the benchmark may have used a prefix of the test set
    tp = np.load(teacher_probs_path) if teacher_probs_path and Path(teacher_probs_path).exists() else None
    rep = analyse(probs, rows, tp, name)
    save_json(out, rep)
    return rep
