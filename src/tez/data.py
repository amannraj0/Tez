"""Download, verify, clean and split the datasets.

SentiMix (SemEval-2020 Task 9, Hinglish tweets, CC BY 4.0): official train / dev / test.
IndicSentiment (AI4Bharat, Hindi product reviews in Devanagari, CC0): 1,156 rows, split 70/15/15.
Output: data/processed/{train,val,test}.jsonl with text, label and slice descriptors.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

from .config import LABELS, PROCESSED_DIR, RAW_DIR, SEED
from .text import clean, code_mixing_index, script

SOURCES = {
    "sentimix": {
        "url": "https://zenodo.org/records/3974927/files/Semeval_2020_task9_data.zip?download=1",
        "md5": "4d93553c213b3a966b6d55b7a7c03be7",
        "file": "Semeval_2020_task9_data.zip",
        "licence": "CC BY 4.0",
        "citation": "Patwa et al., SemEval-2020 Task 9: Overview of Sentiment Analysis of Code-Mixed Tweets, SemEval 2020",
    },
    "indicsentiment": {
        "url": "https://huggingface.co/datasets/ai4bharat/IndicSentiment/resolve/main/data/{split}/hi.json",
        "licence": "CC0 1.0",
        "citation": "Doddapaneni et al., Towards Leaving No Indic Language Behind (IndicXTREME), ACL 2023",
    },
}


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "tez-data/1.0"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def _cached(name: str, url: str) -> bytes:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    p = RAW_DIR / name
    if not p.exists():
        p.write_bytes(_get(url))
    return p.read_bytes()


def parse_conll(text: str, labels: dict[str, str] | None = None) -> list[dict]:
    """SentiMix CoNLL: 'meta<TAB>id<TAB>label' then one 'token<TAB>lang' per line."""
    rows, cur = [], None
    for line in text.splitlines():
        parts = line.rstrip("\n").split("\t")
        if parts[0] == "meta" and len(parts) >= 2:
            if cur:
                rows.append(cur)
            cur = {"id": parts[1].strip(), "label": (parts[2].strip().lower() if len(parts) > 2 else None), "tokens": [], "langs": []}
        elif cur is not None and len(parts) >= 2 and parts[0] != "":
            cur["tokens"].append(parts[0])
            cur["langs"].append(parts[1].strip())
    if cur:
        rows.append(cur)
    if labels is not None:
        for r in rows:
            r["label"] = labels.get(r["id"])
    return rows


def _detok(tokens: list[str]) -> str:
    s = " ".join(tokens)
    for a, b in ((" @ ", " @"), ("@ ", "@"), (" # ", " #"), (" ,", ","), (" .", "."), (" !", "!"), (" ?", "?"), (" ' ", "'"), (" :", ":")):
        s = s.replace(a, b)
    return s


def load_sentimix() -> dict[str, list[dict]]:
    blob = _cached(SOURCES["sentimix"]["file"], SOURCES["sentimix"]["url"])
    md5 = hashlib.md5(blob).hexdigest()
    if md5 != SOURCES["sentimix"]["md5"]:
        raise ValueError(f"SentiMix checksum mismatch: {md5}")
    z = zipfile.ZipFile(io.BytesIO(blob))
    names = {Path(n).name: n for n in z.namelist()}
    read = lambda n: z.read(names[n]).decode("utf-8", "replace")
    test_labels = {}
    for line in read("Hinglish_test_labels.txt").splitlines()[1:]:
        if "," in line:
            i, l = line.split(",", 1)
            test_labels[i.strip()] = l.strip().lower()
    out = {
        "train": parse_conll(read("Hinglish_train_14k_split_conll.txt")),
        "val": parse_conll(read("Hinglish_dev_3k_split_conll.txt")),
        "test": parse_conll(read("Hinglish_test_unalbelled_conll_updated.txt"), test_labels),
    }
    result = {}
    for split, rows in out.items():
        clean_rows = []
        for r in rows:
            if r["label"] not in LABELS:
                continue
            text = clean(_detok(r["tokens"]))
            if not text:
                continue
            clean_rows.append(
                {
                    "id": f"sm-{r['id']}",
                    "text": text,
                    "label": r["label"],
                    "source": "sentimix",
                    "script": script(text),
                    "cmi": code_mixing_index(r["langs"]),
                    "hin_share": round(r["langs"].count("Hin") / max(1, sum(x in ("Hin", "Eng") for x in r["langs"])), 3),
                }
            )
        result[split] = clean_rows
    return result


def load_indicsentiment() -> dict[str, list[dict]]:
    rows = []
    for split in ("validation", "test"):
        blob = _cached(f"indicsentiment-hi-{split}.json", SOURCES["indicsentiment"]["url"].format(split=split))
        for i, line in enumerate(blob.decode("utf-8").splitlines()):
            if not line.strip():
                continue
            j = json.loads(line)
            label = str(j.get("LABEL", "")).strip().lower()
            text = clean(str(j.get("INDIC REVIEW") or ""))
            if label in LABELS and text:
                rows.append({"id": f"is-{split[:3]}-{i}", "text": text, "label": label, "source": "indicsentiment", "script": script(text), "cmi": 0.0, "hin_share": 1.0})
    # stratified 70 / 15 / 15
    rng = random.Random(SEED)
    out = {"train": [], "val": [], "test": []}
    for lab in LABELS:
        group = [r for r in rows if r["label"] == lab]
        rng.shuffle(group)
        a, b = int(len(group) * 0.70), int(len(group) * 0.85)
        out["train"] += group[:a]
        out["val"] += group[a:b]
        out["test"] += group[b:]
    return out


def prepare() -> dict:
    sm, ind = load_sentimix(), load_indicsentiment()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    stats = {"sources": SOURCES, "splits": {}}
    seen = set()
    for split in ("train", "val", "test"):
        rows = sm[split] + ind[split]
        # drop exact duplicate texts across splits (keep the first occurrence; train comes first)
        kept = []
        for r in rows:
            key = r["text"].lower()
            if key in seen:
                continue
            seen.add(key)
            kept.append(r)
        random.Random(SEED).shuffle(kept)
        with open(PROCESSED_DIR / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats["splits"][split] = {
            "rows": len(kept),
            "labels": dict(Counter(r["label"] for r in kept)),
            "sources": dict(Counter(r["source"] for r in kept)),
            "scripts": dict(Counter(r["script"] for r in kept)),
        }
    (PROCESSED_DIR / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")
    return stats


def load(split: str) -> list[dict]:
    with open(PROCESSED_DIR / f"{split}.jsonl", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


if __name__ == "__main__":
    print(json.dumps(prepare()["splits"], indent=2))
