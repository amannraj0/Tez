"""One interface, many back-ends. Every variant in the benchmark is wrapped the same way.

Predictor.predict(texts) -> probabilities (n, 3)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import MAX_LEN


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


class FastTokenizer:
    """The HF `tokenizers` Rust tokenizer, no transformers/torch needed (used by the API)."""

    def __init__(self, model_dir: Path, max_len: int = MAX_LEN):
        from tokenizers import Tokenizer

        self.tk = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
        self.tk.enable_truncation(max_len)
        cfg = json.loads((Path(model_dir) / "special_tokens_map.json").read_text()) if (Path(model_dir) / "special_tokens_map.json").exists() else {}
        pad = cfg.get("pad_token", "[PAD]")
        pad = pad["content"] if isinstance(pad, dict) else pad
        self.pad_id = self.tk.token_to_id(pad) or 0
        self.tk.enable_padding(pad_id=self.pad_id, pad_token=pad)

    def __call__(self, texts: list[str]) -> dict[str, np.ndarray]:
        enc = self.tk.encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        return {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}

    def tokens(self, text: str) -> list[str]:
        return self.tk.encode(text).tokens


class OnnxPredictor:
    def __init__(self, onnx_path: Path, threads: int = 1, tokenizer_dir: Path | None = None):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}
        self.tok = FastTokenizer(tokenizer_dir or Path(onnx_path).parent)

    def logits(self, texts: list[str]) -> np.ndarray:
        feed = {k: v for k, v in self.tok(texts).items() if k in self.inputs}
        return self.sess.run(["logits"], feed)[0]

    def predict(self, texts: list[str]) -> np.ndarray:
        return softmax(self.logits(texts))

    def predict_bucketed(self, texts: list[str], chunk: int = 8) -> np.ndarray:
        """Score a mixed batch without paying for padding.

        A batch is padded to its longest sentence, and attention cost grows with length, so one long
        sentence makes 31 short ones expensive. Sorting by token length and running small chunks of
        similar length keeps the padding small. (Measured on 2 CPUs: plain batch-32 93/s, singles 124/s,
        sorted chunks of 8: 143/s.)
        """
        if len(texts) <= chunk:
            return self.predict(texts)
        lengths = [sum(e.attention_mask) for e in self.tok.tk.encode_batch(texts)]  # padding is on, so count real tokens
        order = np.argsort(lengths, kind="stable")
        out = np.empty((len(texts), 3), dtype=np.float32)
        for k in range(0, len(order), chunk):
            idx = order[k : k + chunk]
            out[idx] = self.predict([texts[i] for i in idx])
        return out


class TorchPredictor:
    def __init__(self, model_dir: Path, threads: int = 1, int8: bool = False):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(threads)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
        if int8:
            from .export import torch_dynamic_int8

            model = torch_dynamic_int8(model)
        self.model = model

    def logits(self, texts: list[str]) -> np.ndarray:
        enc = self.tok(texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        with self.torch.inference_mode():
            return self.model(**enc).logits.float().numpy()

    def predict(self, texts: list[str]) -> np.ndarray:
        return softmax(self.logits(texts))
