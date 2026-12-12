"""Turn a fine-tuned model into fast CPU artefacts.

model dir --torch.onnx.export--> model.onnx          (fp32, same maths, portable)
          --ORT transformer optimiser--> model.opt.onnx (fused attention / LayerNorm / GELU kernels)
          --dynamic INT8 quantisation--> model.int8.onnx (weights stored as 8-bit, activations quantised on the fly)
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class _Wrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).logits


def to_onnx(model_dir: Path, out: Path, opset: int = 17) -> Path:
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    tok = AutoTokenizer.from_pretrained(model_dir)
    enc = tok(["yeh ek example hai", "दूसरा उदाहरण"], padding=True, return_tensors="pt")
    tti = enc.get("token_type_ids", torch.zeros_like(enc["input_ids"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        _Wrapper(model),
        (enc["input_ids"], enc["attention_mask"], tti),
        str(out),
        input_names=["input_ids", "attention_mask", "token_type_ids"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "token_type_ids": {0: "batch", 1: "seq"}, "logits": {0: "batch"}},
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )
    # keep the tokenizer next to the model so the serving image needs nothing else
    for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "config.json"):
        if (Path(model_dir) / f).exists():
            shutil.copy(Path(model_dir) / f, out.parent / f)
    if not (out.parent / "tokenizer.json").exists():
        tok.save_pretrained(out.parent)
    return out


def optimize(onnx_in: Path, out: Path, num_heads: int, hidden: int) -> Path:
    from onnxruntime.transformers import optimizer

    m = optimizer.optimize_model(str(onnx_in), model_type="bert", num_heads=num_heads, hidden_size=hidden, opt_level=1, use_gpu=False)
    m.save_model_to_file(str(out))
    return out


def op_counts(path: Path) -> dict[str, int]:
    from collections import Counter

    import onnx

    return dict(Counter(n.op_type for n in onnx.load(str(path), load_external_data=False).graph.node).most_common())


def quantize(onnx_in: Path, out: Path) -> Path:
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    # fused ops live in the com.microsoft domain, where ONNX shape inference can't infer types
    quantize_dynamic(
        str(onnx_in),
        str(out),
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["MatMul", "Attention", "Gather", "EmbedLayerNormalization"],
        extra_options={"DefaultTensorType": onnx.TensorProto.FLOAT},
    )
    return out


def build_all(model_dir: Path, out_dir: Path) -> dict[str, Path]:
    model_dir, out_dir = Path(model_dir), Path(out_dir)
    cfg = AutoModelForSequenceClassification.from_pretrained(model_dir).config
    fp32 = to_onnx(model_dir, out_dir / "model.onnx")
    opt = optimize(fp32, out_dir / "model.opt.onnx", cfg.num_attention_heads, cfg.hidden_size)
    int8 = quantize(opt, out_dir / "model.int8.onnx")
    return {"onnx_fp32": fp32, "onnx_opt": opt, "onnx_int8": int8}


def torch_dynamic_int8(model):
    """PyTorch's own dynamic quantisation (nn.Linear -> int8), for comparison with ONNX Runtime."""
    return torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out_dir")
    a = ap.parse_args()
    print(build_all(Path(a.model_dir), Path(a.out_dir)))
