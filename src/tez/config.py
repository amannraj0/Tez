"""Paths and constants shared by every stage."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("TEZ_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS = Path(os.environ.get("TEZ_ARTIFACTS", ROOT / "artifacts"))  # large files, not committed
RESULTS_DIR = ROOT / "results"  # small JSON results, committed
SERVING_DIR = ROOT / "models" / "serving"  # the production model, committed (small)

LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}

TEACHER_BASE = os.environ.get("TEZ_TEACHER_BASE", "google/muril-base-cased")
LLM_BASE = os.environ.get("TEZ_LLM_BASE", "Qwen/Qwen2.5-0.5B-Instruct")
MAX_LEN = int(os.environ.get("TEZ_MAX_LEN", "128"))
SEED = 42
