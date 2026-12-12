"""Text cleaning and the descriptors used for error analysis."""

from __future__ import annotations

import re
import unicodedata

import ftfy

# SentiMix tokenises links, e.g. "https // t . co / hBg7zS0viy"
URL = re.compile(r"https?\s*:?\s*/\s*/\s*[\w.-]+(?:\s*\.\s*\w+)*(?:\s*/\s*[\w-]+)*|www\.\S+", re.I)
LEFTOVER_LINK = re.compile(r"\b(?:https?\s*:?\s*/\s*/\s*)?t?\s*\.?\s*co\s*/\s*(?:[\w-]{4,}|[\w-]*\s*$)", re.I)
LONE_UNDERSCORE = re.compile(r"(?<!\w)_(?!\w)")
MENTION = re.compile(r"@\s*\w+")
SPACES = re.compile(r"\s+")
DEVANAGARI = re.compile(r"[ऀ-ॿ]")
LATIN = re.compile(r"[A-Za-z]")


def clean(text: str) -> str:
    """Repair mojibake, mask user handles and links, collapse whitespace.

    SentiMix tweets were saved with UTF-8 decoded as cp1252 ("ðŸ˜…" for 😅); ftfy reverses that.
    Handles and links carry no sentiment and would leak user identities into the vocabulary.
    """
    t = ftfy.fix_text(text)
    t = unicodedata.normalize("NFC", t)
    t = URL.sub(" ", t)
    t = LEFTOVER_LINK.sub(" ", t)
    t = MENTION.sub(" @user ", t)
    t = LONE_UNDERSCORE.sub(" ", t)
    t = t.replace("…", " ").replace("#", " #")
    t = SPACES.sub(" ", t).strip()
    t = re.sub(r"(@user\s*)+", "@user ", t).strip()
    return t


def script(text: str) -> str:
    """Which writing system dominates: 'latin' (romanised Hinglish), 'devanagari' or 'mixed'."""
    d, l = len(DEVANAGARI.findall(text)), len(LATIN.findall(text))
    if d == 0 and l == 0:
        return "other"
    share = d / (d + l)
    return "devanagari" if share > 0.8 else ("latin" if share < 0.2 else "mixed")


def code_mixing_index(langs: list[str]) -> float:
    """CMI (Das & Gambäck 2014): 0 = one language, higher = more mixing.

    CMI = 100 * (1 - max_lang / (n - u)), where u counts language-independent tokens.
    """
    tagged = [x for x in langs if x in ("Eng", "Hin")]
    if not tagged:
        return 0.0
    top = max(tagged.count("Eng"), tagged.count("Hin"))
    return round(100.0 * (1 - top / len(tagged)), 2)
