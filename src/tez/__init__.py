"""Tez: fast Hindi + Hinglish sentiment classification."""

import os as _os

__version__ = "1.0.0"
_os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
_os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
