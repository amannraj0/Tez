"""Stage entry points used by the GitHub Actions pipeline (and `make` locally).

python -m tez.pipeline teacher  --mode full|lora
python -m tez.pipeline student  --layers 4 [--no-kd]
python -m tez.pipeline optimize   # ONNX + INT8 for teacher and students, benchmark, error analysis, summary
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from . import data, distill, errors, export, teacher
from .benchmark import run as run_benchmark
from .config import ARTIFACTS, PROCESSED_DIR, RESULTS_DIR, SERVING_DIR, TEACHER_BASE
from .modeling import predict_logits, save_json

# The production model is the fastest student whose INT8 macro-F1 is within this of the teacher's.
MAX_F1_DROP = 0.02


def stage_teacher(mode: str, epochs: float, limit: int | None, base: str) -> None:
    r = teacher.train(mode, base=base, epochs=epochs, limit=limit)
    out = ARTIFACTS / f"teacher-{mode}"
    if mode == "full":
        # soft labels for distillation, computed once and shared by every student job
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(out)
        model = AutoModelForSequenceClassification.from_pretrained(out)
        rows = data.load("train")[:limit] if limit else data.load("train")
        np.save(out / "train_logits.npy", predict_logits(model, tok, [x["text"] for x in rows]))
    print(json.dumps({"mode": mode, "test_macro_f1": r["test"]["macro_f1"], "train_seconds": r["train_seconds"]}))


def stage_student(layers: int, no_kd: bool, epochs: float, limit: int | None) -> None:
    t = ARTIFACTS / "teacher-full"
    r = distill.distill(t, layers, epochs=epochs, alpha=1.0 if no_kd else 0.3, limit=limit, teacher_logits=t / "train_logits.npy")
    print(json.dumps({"name": r["name"], "test_macro_f1": r["test"]["macro_f1"], "vocab": r["vocab"]}))


def _metrics(p: Path) -> dict | None:
    return json.loads(p.read_text()) if p.exists() else None


def stage_optimize(limit: int | None, n: int, warmup: int) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    teacher_dir = ARTIFACTS / "teacher-full"
    students = sorted(p for p in ARTIFACTS.glob("student-l*") if (p / "metrics.json").exists())
    onnx_dirs = {}
    for d in [teacher_dir] + [s for s in students if not s.name.endswith("nokd")]:
        if d.name in ("student-l2",):
            continue  # too inaccurate to be a production candidate; benchmarked in PyTorch only
        onnx_dirs[d.name] = export.build_all(d, ARTIFACTS / f"{d.name}-onnx")
    variants = [
        {"name": "teacher", "label": "MuRIL teacher, PyTorch FP32", "stage": "fine-tune", "model": "teacher-full", "kind": "torch", "path": str(teacher_dir), "save_probs": True},
        {
            "name": "teacher-onnx",
            "label": "Teacher, ONNX Runtime FP32 (fused)",
            "stage": "onnx",
            "model": "teacher-full",
            "kind": "onnx",
            "path": str(onnx_dirs["teacher-full"]["onnx_opt"]),
        },
        {
            "name": "teacher-onnx-int8-all",
            "label": "Teacher, ONNX INT8 (every layer)",
            "stage": "int8",
            "model": "teacher-full",
            "kind": "onnx",
            "path": str(onnx_dirs["teacher-full"]["onnx_int8_all"]),
        },
        {
            "name": "teacher-onnx-int8",
            "label": "Teacher, ONNX INT8 (FFN outputs FP32)",
            "stage": "int8",
            "model": "teacher-full",
            "kind": "onnx",
            "path": str(onnx_dirs["teacher-full"]["onnx_int8"]),
        },
    ]
    for s in students:
        k = s.name.replace("student-", "")
        variants.append(
            {
                "name": s.name,
                "label": f"Student {k.upper().replace('-NOKD', ' (labels only, no distillation)')}, PyTorch FP32",
                "stage": "distil",
                "model": s.name,
                "kind": "torch",
                "path": str(s),
            }
        )
    for name, files in onnx_dirs.items():
        if name == "teacher-full":
            continue
        k = name.replace("student-", "").upper()
        variants += [
            {
                "name": f"{name}-torch-int8",
                "label": f"Student {k}, PyTorch dynamic INT8",
                "stage": "int8",
                "model": name,
                "kind": "torch",
                "int8": True,
                "path": str(ARTIFACTS / name),
            },
            {"name": f"{name}-onnx", "label": f"Student {k}, ONNX Runtime FP32 (fused)", "stage": "onnx", "model": name, "kind": "onnx", "path": str(files["onnx_opt"])},
            {
                "name": f"{name}-onnx-int8-all",
                "label": f"Student {k}, ONNX INT8 (every layer)",
                "stage": "int8",
                "model": name,
                "kind": "onnx",
                "path": str(files["onnx_int8_all"]),
            },
            {
                "name": f"{name}-onnx-int8",
                "label": f"Student {k}, ONNX INT8 (FFN outputs FP32)",
                "stage": "int8",
                "model": name,
                "kind": "onnx",
                "path": str(files["onnx_int8"]),
                "save_probs": True,
            },
        ]
    bench = run_benchmark(variants, RESULTS_DIR / "benchmark.json", warmup=warmup, n=n, limit=limit)

    # pick the production model
    by = {v["name"]: v for v in bench["variants"]}
    t_f1 = by["teacher"]["quality"]["macro_f1"]
    candidates = [v for v in bench["variants"] if v["name"].startswith("student") and v["name"].endswith("onnx-int8")]  # mixed-precision INT8
    ok = [v for v in candidates if v["quality"]["macro_f1"] >= t_f1 - MAX_F1_DROP] or sorted(candidates, key=lambda v: -v["quality"]["macro_f1"])[:1]
    prod = min(ok, key=lambda v: v["latency_1_thread"]["p50_ms"])
    prod_model = prod["model"]
    print("production:", prod["name"], prod["quality"]["macro_f1"], "teacher", t_f1)

    # error analysis of the production model vs the teacher
    err = errors.run(RESULTS_DIR / f"probs-{prod['name']}.npy", RESULTS_DIR / "errors.json", RESULTS_DIR / "probs-teacher.npy", prod["name"])

    # ship it: INT8 ONNX + tokenizer, small enough to live in the repo and the image
    if SERVING_DIR.exists():
        shutil.rmtree(SERVING_DIR)
    SERVING_DIR.mkdir(parents=True)
    src = ARTIFACTS / f"{prod_model}-onnx"
    for f in ("model.int8.onnx", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "config.json"):
        if (src / f).exists():
            shutil.copy(src / f, SERVING_DIR / f)

    summary = {
        "data": json.loads((PROCESSED_DIR / "stats.json").read_text()),
        "teacher": _metrics(teacher_dir / "metrics.json"),
        "teacher_lora": _metrics(ARTIFACTS / "teacher-lora" / "metrics.json"),
        "students": [_metrics(s / "metrics.json") for s in students],
        "llm": _metrics(ARTIFACTS / "llm-lora" / "metrics.json"),
        "benchmark": bench,
        "errors": err,
        "production": {
            "variant": prod["name"],
            "model": prod_model,
            "rule": f"fastest student whose INT8 macro-F1 is within {MAX_F1_DROP} of the teacher",
            "macro_f1": prod["quality"]["macro_f1"],
            "teacher_macro_f1": t_f1,
            "size_mb": prod["size_mb"],
            "speedup_1_thread": prod["speedup_vs_first_1_thread"],
            "speedup_all_cores": prod["speedup_vs_first_all_cores"],
            "size_reduction": prod["size_vs_first"],
            "teacher_base": TEACHER_BASE,
        },
        "quant_study": _metrics(RESULTS_DIR / "quant_study.json"),
        "onnx_ops": {name: {k: export.op_counts(p) for k, p in files.items()} for name, files in onnx_dirs.items() if name == prod_model},
    }
    save_json(RESULTS_DIR / "summary.json", summary)
    save_json(SERVING_DIR / "model_card.json", {**summary["production"], "labels": ["negative", "neutral", "positive"], "benchmark_machine": bench["machine"]})
    for p in RESULTS_DIR.glob("probs-*.npy"):
        p.unlink()  # keep the repo small


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("teacher")
    t.add_argument("--mode", default="full")
    t.add_argument("--epochs", type=float, default=3.0)
    t.add_argument("--limit", type=int)
    t.add_argument("--base", default=TEACHER_BASE)
    s = sub.add_parser("student")
    s.add_argument("--layers", type=int, default=4)
    s.add_argument("--no-kd", action="store_true")
    s.add_argument("--epochs", type=float, default=5.0)
    s.add_argument("--limit", type=int)
    o = sub.add_parser("optimize")
    o.add_argument("--limit", type=int)
    o.add_argument("--n", type=int, default=300)
    o.add_argument("--warmup", type=int, default=30)
    a = ap.parse_args()
    if a.cmd == "teacher":
        stage_teacher(a.mode, a.epochs, a.limit, a.base)
    elif a.cmd == "student":
        stage_student(a.layers, a.no_kd, a.epochs, a.limit)
    else:
        stage_optimize(a.limit, a.n, a.warmup)
