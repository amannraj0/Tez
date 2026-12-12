"""Build a tiny BERT that behaves like MuRIL (cased WordPiece, BERT architecture) for fast tests."""

import json
import sys
from pathlib import Path

from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors, trainers
from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast


def make(out: str, texts: list[str], vocab: int = 3000, layers: int = 4, hidden: int = 64) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tk = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tk.normalizer = normalizers.BertNormalizer(lowercase=False, strip_accents=False, clean_text=True)
    tk.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tk.train_from_iterator(texts, trainers.WordPieceTrainer(vocab_size=vocab, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]))
    tk.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]", special_tokens=[("[CLS]", tk.token_to_id("[CLS]")), ("[SEP]", tk.token_to_id("[SEP]"))]
    )
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]", model_max_length=128)
    tok.save_pretrained(out)
    cfg = BertConfig(
        vocab_size=tk.get_vocab_size(), hidden_size=hidden, num_hidden_layers=layers, num_attention_heads=4, intermediate_size=hidden * 2, max_position_embeddings=256, num_labels=3
    )
    BertForSequenceClassification(cfg).save_pretrained(out)


if __name__ == "__main__":
    texts = [json.loads(l)["text"] for l in open(sys.argv[2], encoding="utf-8")]
    make(sys.argv[1], texts)
