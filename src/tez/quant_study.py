"""Why does INT8 lose accuracy, and which setting fixes it? Decided on the VALIDATION set only.

Each configuration quantises the fused FP32 graph of a model differently:
  op types        which kinds of node become 8-bit (embeddings? attention? plain MatMuls?)
  reduce_range    7-bit weights: avoids int16 overflow in u8*s8 dot products on x86 without VNNI
  weight type     signed vs unsigned 8-bit weights
  per_channel     one scale per output channel vs one per tensor
  exclude         keep the most sensitive MatMuls (found by quantising one layer type at a time) in FP32
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import data
from .config import RESULTS_DIR
from .modeling import labels_of, metrics, save_json
from .runtime import OnnxPredictor


def quantize(src: Path, out: Path, op_types: list[str], per_channel: bool, reduce_range: bool, weight: str, exclude: list[str] | None = None) -> Path:
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        str(src),
        str(out),
        weight_type=QuantType.QInt8 if weight == "s8" else QuantType.QUInt8,
        per_channel=per_channel,
        reduce_range=reduce_range,
        op_types_to_quantize=op_types,
        nodes_to_exclude=exclude or [],
        extra_options={"DefaultTensorType": onnx.TensorProto.FLOAT},
    )
    return out


def evaluate(path: Path, rows: list[dict], tok_dir: Path) -> dict:
    pred = OnnxPredictor(path, threads=4, tokenizer_dir=tok_dir)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["text"]))
    probs = np.zeros((len(rows), 3), dtype=np.float32)
    for i in range(0, len(order), 64):
        idx = order[i : i + 64]
        probs[idx] = pred.predict([rows[j]["text"] for j in idx])
    m = metrics(labels_of(rows), probs.argmax(-1).tolist())
    one = OnnxPredictor(path, threads=1, tokenizer_dir=tok_dir)
    texts = [r["text"] for r in rows[:130]]
    for t in texts[:20]:
        one.predict([t])
    lat = []
    for t in texts[20:]:
        s = time.perf_counter()
        one.predict([t])
        lat.append((time.perf_counter() - s) * 1000)
    return {"macro_f1": m["macro_f1"], "p50_ms_1_thread": round(float(np.percentile(lat, 50)), 3), "size_mb": round(path.stat().st_size / 1e6, 1)}


def sensitive_nodes(opt: Path) -> dict[str, list[str]]:
    """Group the fused graph's MatMuls by role, so whole groups can be kept in FP32."""
    import onnx

    g = onnx.load(str(opt), load_external_data=False).graph
    groups: dict[str, list[str]] = {"ffn_out": [], "ffn_in": [], "attn_out": [], "attention": []}
    for n in g.node:
        name = n.name
        if n.op_type == "Attention":
            groups["attention"].append(name)
        elif n.op_type == "MatMul":
            if "attention/output/dense" in name:
                groups["attn_out"].append(name)
            elif "intermediate" in name:
                groups["ffn_in"].append(name)
            elif "output/dense" in name:
                groups["ffn_out"].append(name)
    return groups


def run(model_dirs: list[Path], out: Path, limit: int | None = None) -> dict:
    rows = data.load("val")[:limit] if limit else data.load("val")
    report = {"split": "val", "rows": len(rows), "models": {}}
    for d in model_dirs:
        opt = d / "model.opt.onnx"
        res = {"fp32_fused": evaluate(opt, rows, d)}
        groups = sensitive_nodes(opt)
        res["node_groups"] = {k: len(v) for k, v in groups.items()}
        configs = {
            "all_s8_perchannel (current)": dict(op_types=["MatMul", "Attention", "Gather", "EmbedLayerNormalization"], per_channel=True, reduce_range=False, weight="s8"),
            "no_embeddings": dict(op_types=["MatMul", "Attention"], per_channel=True, reduce_range=False, weight="s8"),
            "no_embeddings_reduce_range": dict(op_types=["MatMul", "Attention"], per_channel=True, reduce_range=True, weight="s8"),
            "all_reduce_range": dict(op_types=["MatMul", "Attention", "Gather", "EmbedLayerNormalization"], per_channel=True, reduce_range=True, weight="s8"),
            "u8_weights": dict(op_types=["MatMul", "Attention", "Gather", "EmbedLayerNormalization"], per_channel=False, reduce_range=False, weight="u8"),
            "matmul_only_reduce_range": dict(op_types=["MatMul"], per_channel=True, reduce_range=True, weight="s8"),
            "reduce_range_keep_ffn_out_fp32": dict(
                op_types=["MatMul", "Attention", "Gather", "EmbedLayerNormalization"], per_channel=True, reduce_range=True, weight="s8", exclude=groups["ffn_out"]
            ),
        }
        for name, cfg in configs.items():
            q = quantize(opt, d / f"study-{name.split(' ')[0]}.onnx", **cfg)
            res[name] = {**evaluate(q, rows, d), "config": {k: (v if k != "exclude" else len(v)) for k, v in cfg.items()}}
            q.unlink()
            print(d.name, name, res[name], flush=True)
        report["models"][d.name] = res
    save_json(out, report)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default=str(RESULTS_DIR / "quant_study.json"))
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    print(json.dumps(run([Path(x) for x in a.dirs], Path(a.out), a.limit), indent=1)[:3000])
