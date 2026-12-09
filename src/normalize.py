"""Qubee (Afaan Oromoo) text normalization utilities.

Provides two normalization modes:
- ``normalize_qubee_text``: Preserves casing and sentence punctuation (for summarization / display).
- ``normalize_qubee_asr``: Lowercases and strips punctuation while preserving internal
  *hudhaa* glottal stops (') and phonemic vowel/consonant length (for ASR & WER/CER).

Code-switching policy (both modes):
- Ethiopic punctuation (``፡ ። ፣ ፤ ፥ ፦ ፧``) is mapped to its Latin equivalent.
- Amharic words written in Ge'ez (Ethiopic) script are transliterated into Qubee
  (e.g. ``ተስፋዬ -> tasfaayee``) so downstream models only see Latin-script Oromo text.
- Latin-script English loanwords (``Facebook``, ``COVID``) are kept unchanged: they carry
  meaning in broadcasts and cannot be separated from Qubee words without a lexicon.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

# Ethiopic punctuation -> Latin equivalents
_ETHIOPIC_PUNCT = {
    "\u1361": " ",   # ፡ word separator
    "\u1362": ". ",  # ። full stop
    "\u1363": ", ",  # ፣ comma
    "\u1364": "; ",  # ፤ semicolon
    "\u1365": ": ",  # ፥ colon
    "\u1366": ": ",  # ፦ preface colon
    "\u1367": "? ",  # ፧ question mark
    "\u1368": " ",   # ፨ paragraph separator
}
_ETHIOPIC_PUNCT_RE = re.compile(r"\s*([\u1361-\u1368])")
_DUP_FULL_STOP_RE = re.compile(r"([.!?])\s*\u1362")
_ETHIOPIC_DIGITS = {chr(0x1369 + i): str(i + 1) for i in range(9)}  # ፩..፱

# Ge'ez syllable rows (8 code points each) -> Qubee consonant. Ejectives follow Qubee
# spelling (ጠ=x, ጨ=c, ጰ=ph, ጸ/ፀ=ts, ዸ=dh). Glottal carriers (አ, ዐ) have no consonant.
_GEEZ_ROWS = {
    0x1200: "h", 0x1208: "l", 0x1210: "h", 0x1218: "m", 0x1220: "s", 0x1228: "r",
    0x1230: "s", 0x1238: "sh", 0x1240: "q", 0x1248: "qw", 0x1250: "q", 0x1260: "b",
    0x1268: "v", 0x1270: "t", 0x1278: "ch", 0x1280: "h", 0x1288: "hw", 0x1290: "n",
    0x1298: "ny", 0x12A0: "", 0x12A8: "k", 0x12B0: "kw", 0x12B8: "h", 0x12C8: "w",
    0x12D0: "", 0x12D8: "z", 0x12E0: "zh", 0x12E8: "y", 0x12F0: "d", 0x12F8: "dh",
    0x1300: "j", 0x1308: "g", 0x1310: "gw", 0x1320: "x", 0x1328: "c", 0x1330: "ph",
    0x1338: "ts", 0x1340: "ts", 0x1348: "f", 0x1350: "p",
}
# Vowel orders 1-8: ä, u, i, a, e, ə (none), o, wa — written the way Qubee spells
# Amharic names (ተስፋዬ -> Tasfaayee: 4th order = aa, 5th order = ee).
_GEEZ_VOWELS = ("a", "u", "i", "aa", "ee", "", "o", "waa")
_GEEZ_RE = re.compile(r"[\u1200-\u137F]+")


def _transliterate_geez_word(word: str) -> str:
    out: list[str] = []
    for i, ch in enumerate(word):
        if ch in _ETHIOPIC_DIGITS:
            out.append(_ETHIOPIC_DIGITS[ch])
            continue
        cp = ord(ch)
        row = cp - (cp - 0x1200) % 8
        if row not in _GEEZ_ROWS:
            continue
        consonant = _GEEZ_ROWS[row]
        vowel = _GEEZ_VOWELS[(cp - 0x1200) % 8]
        if consonant == "" and i > 0:
            consonant = "'"
        if consonant == "" and vowel == "":
            vowel = "i"
        out.append(consonant + vowel)
    return "".join(out)


def transliterate_ethiopic(text: str) -> str:
    """Map Ethiopic punctuation to Latin and transliterate Ge'ez-script words into Qubee."""
    if not text:
        return ""
    text = _DUP_FULL_STOP_RE.sub(r"\1 ", text)
    text = _ETHIOPIC_PUNCT_RE.sub(lambda m: _ETHIOPIC_PUNCT[m.group(1)], text)
    return _GEEZ_RE.sub(lambda m: _transliterate_geez_word(m.group(0)), text)


_SCRIPT_RANGES = (
    ("ethiopic", re.compile(r"[\u1200-\u139F\u2D80-\u2DDF\uAB00-\uAB2F]")),
    ("arabic", re.compile(r"[\u0600-\u06FF\u0750-\u077F]")),
    ("latin", re.compile(r"[A-Za-z\u00C0-\u024F]")),
)


def script_profile(text: str) -> dict:
    """Count tokens per writing system and list non-Latin tokens (code-switch / hallucination check)."""
    counts: Counter = Counter()
    non_latin: list[str] = []
    for tok in (text or "").split():
        script = next((name for name, rx in _SCRIPT_RANGES if rx.search(tok)), "other")
        counts[script] += 1
        if script not in ("latin", "other"):
            non_latin.append(tok)
    return {"token_counts": dict(counts), "non_latin_tokens": non_latin}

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
    text = transliterate_ethiopic(text)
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
