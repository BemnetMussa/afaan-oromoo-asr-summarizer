"""Qubee (Afaan Oromoo) text normalization utilities.

Provides two normalization modes:
- ``normalize_qubee_text``: Preserves casing and sentence punctuation (for summarization / display).
- ``normalize_qubee_asr``: Lowercases and strips punctuation while preserving internal
  *hudhaa* glottal stops (') and phonemic vowel/consonant length (for ASR & WER/CER).
"""

from __future__ import annotations

import re
import unicodedata

# Various apostrophe/glottal-stop characters seen in web/news Qubee text
_HUDHAA_VARIANTS = re.compile(r"[’‘`ʼʻ′＇]")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_BROADCAST_TAG_RE = re.compile(
    r"[\[(](?:music|muuziqaa|applause|laughter|inaudible|noise|silence)[\])]",
    re.IGNORECASE,
)
_DOUBLE_APOSTROPHE_RE = re.compile(r"'{2,}")
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\ufeff\u00ad]")
_MULTI_SPACE_RE = re.compile(r"\s+")

# Keep letters, digits, whitespace, and internal hudhaa apostrophe (')
_ASR_STRIP_RE = re.compile(r"[^\w\s']", re.UNICODE)
# Remove apostrophes that are NOT between word characters (e.g. standalone quotes)
_EDGE_APOSTROPHE_RE = re.compile(r"(?<!\w)'|'(?!\w)")


def _base_clean(text: str) -> str:
    """Apply shared Unicode, hudhaa, and noise-stripping rules."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = _ZERO_WIDTH_RE.sub("", text)
    text = _URL_RE.sub(" ", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _BROADCAST_TAG_RE.sub(" ", text)
    text = _HUDHAA_VARIANTS.sub("'", text)
    # Convert double apostrophes ('') used as quote marks in Sagalee before hudhaa handling
    text = _DOUBLE_APOSTROPHE_RE.sub('"', text)
    # Keep words inside inline [brackets] (e.g., [tsinaatsila], [Weels]), just drop the brackets
    text = text.replace("[", "").replace("]", "")
    # Normalize curly double quotes and dashes to clean ASCII equivalents
    text = text.replace("“", '"').replace("”", '"').replace("–", "-").replace("—", "-")
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def normalize_qubee_text(text: str) -> str:
    """Normalize Afaan Oromoo Qubee text while preserving casing and punctuation.

    Suitable for summarization inputs/targets and human-readable transcripts.
    Phonemic long vowels (aa, ee, ii, oo, uu) and geminated consonants are preserved.
    """
    return _base_clean(text)


def normalize_qubee_asr(text: str) -> str:
    """Normalize Afaan Oromoo Qubee text for ASR training and WER/CER scoring.

    Lowercases text and removes punctuation while preserving internal *hudhaa*
    glottal stops (e.g., ``ka'uun``, ``danda'an``) and phonemic character repetitions.
    """
    text = _base_clean(text).lower()
    text = _ASR_STRIP_RE.sub(" ", text)
    text = _EDGE_APOSTROPHE_RE.sub(" ", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text
