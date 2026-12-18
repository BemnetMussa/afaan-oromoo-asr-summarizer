"""Lightweight post-ASR correction for Afaan Oromoo meaning-critical errors.

Two modes:

1. **Lexicon mode** (deployment): prefer phonemic-length / gemination / hudhaa
   variants and ``hin-`` restorations attested in a unigram lexicon built from
   *training* text only (never Sagalee test).

2. **Oracle mode** (analysis upper bound): given a reference, rewrite 1-to-1
   substitutions that are vowel-length / gemination / hudhaa / ``hin-``-prefix
   deletions to the reference form. Labels the recoverable ceiling of this
   error class without claiming a deployable system.

Neither mode retrains Whisper. Pipeline integration is opt-in
(``meaning_postcorrect=True``).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from jiwer import process_words

from .asr_error_metrics import (
    is_gemination_only,
    is_hin_prefix_deletion,
    is_hudhaa_only,
    is_vowel_length_only,
    phonemic_skeleton,
)
from .normalize import normalize_qubee_asr

_SINGLE_VOWEL_RE = re.compile(r"(?<![aeiou])([aeiou])(?![aeiou])")
_GEM_PAIR_RE = re.compile(r"([bcdfghjklmnpqrstvwxyz])\1")
_GEM_CANDIDATE_RE = re.compile(r"(?<=[aeiou])([bdgklmnprst])(?=[aeiou])")


def _vowel_length_variants(word: str) -> set[str]:
    """Generate local vowel-length edit neighbors (collapse any double / lengthen any short)."""
    out: set[str] = {word}
    for match in re.finditer(r"([aeiou])\1", word):
        i = match.start()
        out.add(word[:i] + word[i] + word[i + 2 :])
    for match in _SINGLE_VOWEL_RE.finditer(word):
        i = match.start()
        out.add(word[:i] + word[i] + word[i] + word[i + 1 :])
    return out


def _gemination_variants(word: str) -> set[str]:
    out: set[str] = {word}
    for match in _GEM_PAIR_RE.finditer(word):
        i = match.start()
        out.add(word[:i] + word[i] + word[i + 2 :])
    for match in _GEM_CANDIDATE_RE.finditer(word):
        i = match.start()
        out.add(word[:i] + word[i] + word[i] + word[i + 1 :])
    return out


def _hudhaa_variants(word: str) -> set[str]:
    out: set[str] = {word}
    for match in re.finditer(r"'", word):
        i = match.start()
        out.add(word[:i] + word[i + 1 :])
        out.add(word[:i] + "h" + word[i + 1 :])
    for match in re.finditer(r"([aeiou])h([aeiou])", word):
        i = match.start()
        out.add(word[: i + 1] + "'" + word[i + 2 :])
    return out


def generate_surface_variants(
    word: str,
    *,
    include_hin: bool = True,
    max_hops: int = 2,
) -> set[str]:
    """Local edit neighborhood for length / gemination / hudhaa / optional ``hin-`` prefix."""
    variants: set[str] = {word}
    variants |= _vowel_length_variants(word)
    variants |= _gemination_variants(word)
    variants |= _hudhaa_variants(word)
    if include_hin:
        if word.startswith("hin") and len(word) >= 5:
            variants.add(word[3:])
        else:
            variants.add("hin" + word)
    if max_hops <= 1:
        return {v for v in variants if v}
    expanded = set(variants)
    for v in list(variants):
        if include_hin:
            if v.startswith("hin") and len(v) >= 5:
                expanded.add(v[3:])
            else:
                expanded.add("hin" + v)
        expanded |= _vowel_length_variants(v)
        expanded |= _gemination_variants(v)
        expanded |= _hudhaa_variants(v)
    return {v for v in expanded if v}


@dataclass
class PostCorrectStats:
    tokens_changed: int = 0
    vowel_length_fixes: int = 0
    gemination_fixes: int = 0
    hudhaa_fixes: int = 0
    hin_prefix_restores: int = 0
    hin_prefix_strips: int = 0
    other_lexicon_swaps: int = 0

    def as_dict(self) -> dict:
        return {
            "tokens_changed": self.tokens_changed,
            "vowel_length_fixes": self.vowel_length_fixes,
            "gemination_fixes": self.gemination_fixes,
            "hudhaa_fixes": self.hudhaa_fixes,
            "hin_prefix_restores": self.hin_prefix_restores,
            "hin_prefix_strips": self.hin_prefix_strips,
            "other_lexicon_swaps": self.other_lexicon_swaps,
        }


@dataclass
class OromoASRPostCorrector:
    """Unigram-lexicon post-corrector for meaning-critical Oromo ASR slips."""

    unigrams: dict[str, int] = field(default_factory=dict)
    min_count: int = 2
    # Require candidate count / current count ratio to swap.
    min_gain_ratio: float = 1.5
    # Candidate generation mode: "skeleton" (strict length/gem/hudhaa) or "variants".
    mode: str = "skeleton"
    # Only rewrite tokens whose own lexicon count is below min_count (conservative).
    only_oov: bool = False
    # Allow hin- prefix restoration/stripping (off by default to avoid polarity flips).
    allow_hin_restore: bool = False
    # Max edit hops for mode="variants".
    max_hops: int = 1
    # Prefer hin+stem when both attested and stem form is not much more frequent.
    hin_restore_min_count: int = 3
    hin_stem_max_ratio: float = 5.0
    _skel_idx: dict[str, list[tuple[str, int]]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.mode not in ("skeleton", "variants"):
            raise ValueError(f"Unsupported mode {self.mode!r}; expected 'skeleton' or 'variants'.")
        self._skel_idx = skeleton_index(self.unigrams)

    @classmethod
    def from_texts(cls, texts: Iterable[str], min_count: int = 2, **kwargs) -> "OromoASRPostCorrector":
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(normalize_qubee_asr(text).split())
        return cls(unigrams=dict(counts), min_count=min_count, **kwargs)

    @classmethod
    def from_json(cls, path: str | Path, **kwargs) -> "OromoASRPostCorrector":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, dict) and "unigrams" in data:
            uni = {str(k): int(v) for k, v in data["unigrams"].items()}
            valid_fields = {k for k in cls.__dataclass_fields__ if not k.startswith("_")}
            meta = {k: v for k, v in data.get("config", {}).items() if k in valid_fields}
            meta.update(kwargs)
            return cls(unigrams=uni, **meta)
        uni = {str(k): int(v) for k, v in data.items()}
        return cls(unigrams=uni, **kwargs)

    def to_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "unigrams": self.unigrams,
            "config": {
                "min_count": self.min_count,
                "min_gain_ratio": self.min_gain_ratio,
                "mode": self.mode,
                "only_oov": self.only_oov,
                "allow_hin_restore": self.allow_hin_restore,
                "max_hops": self.max_hops,
                "hin_restore_min_count": self.hin_restore_min_count,
                "hin_stem_max_ratio": self.hin_stem_max_ratio,
            },
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _count(self, word: str) -> int:
        return int(self.unigrams.get(word, 0))

    def _candidate_pool(self, word: str) -> Iterable[str]:
        if self.mode == "skeleton":
            return (w for w, _ in self._skel_idx.get(phonemic_skeleton(word), ()))
        return generate_surface_variants(word, include_hin=self.allow_hin_restore, max_hops=self.max_hops)

    def _classify_change(self, word: str, cand: str) -> str:
        if is_hin_prefix_deletion(cand, word):
            return "hin_prefix_restore"
        if is_hin_prefix_deletion(word, cand):
            return "hin_prefix_strip"
        if is_vowel_length_only(cand, word) or is_vowel_length_only(word, cand):
            return "vowel_length"
        if is_gemination_only(cand, word) or is_gemination_only(word, cand):
            return "gemination"
        if is_hudhaa_only(cand, word) or is_hudhaa_only(word, cand):
            return "hudhaa"
        return "other_lexicon"

    def _best_variant(self, word: str) -> tuple[str, str | None]:
        """Return ``(chosen, reason)`` where reason names the fix class or None."""
        cur = self._count(word)
        if self.only_oov and cur >= self.min_count:
            return word, None

        best = word
        best_count = cur
        best_reason: str | None = None

        # 1) Optional hin+stem restoration when hyp looks like a stripped stem.
        if self.allow_hin_restore and not word.startswith("hin"):
            hin_form = "hin" + word
            hin_c = self._count(hin_form)
            if (
                hin_c >= self.hin_restore_min_count
                and hin_c * self.hin_stem_max_ratio >= max(cur, 1)
                and (hin_c >= cur * self.min_gain_ratio or (cur < self.min_count and hin_c >= self.hin_restore_min_count))
            ):
                return hin_form, "hin_prefix_restore"

        for cand in self._candidate_pool(word):
            if cand == word:
                continue
            if not self.allow_hin_restore and (
                is_hin_prefix_deletion(cand, word) or is_hin_prefix_deletion(word, cand)
            ):
                continue
            c = self._count(cand)
            if c < self.min_count:
                continue
            gain_ok = c >= max(cur, 1) * self.min_gain_ratio or (cur < self.min_count and c >= self.min_count)
            if not gain_ok:
                continue
            if c > best_count or (c == best_count and best != word and cand < best):
                best, best_count = cand, c
                best_reason = self._classify_change(word, cand)

        return best, best_reason

    def correct(self, text: str, stats: PostCorrectStats | None = None) -> str:
        """Correct an ASR-normalized (or raw) hypothesis string; returns ASR-normalized text."""
        words = normalize_qubee_asr(text).split()
        if not words:
            return ""
        out: list[str] = []
        for w in words:
            chosen, reason = self._best_variant(w)
            if chosen != w:
                if stats is not None:
                    stats.tokens_changed += 1
                    if reason == "vowel_length":
                        stats.vowel_length_fixes += 1
                    elif reason == "gemination":
                        stats.gemination_fixes += 1
                    elif reason == "hudhaa":
                        stats.hudhaa_fixes += 1
                    elif reason == "hin_prefix_restore":
                        stats.hin_prefix_restores += 1
                    elif reason == "hin_prefix_strip":
                        stats.hin_prefix_strips += 1
                    else:
                        stats.other_lexicon_swaps += 1
            out.append(chosen)
        return " ".join(out)

    def correct_many(self, texts: Sequence[str]) -> tuple[list[str], PostCorrectStats]:
        stats = PostCorrectStats()
        return [self.correct(t, stats) for t in texts], stats


def oracle_meaning_correct(reference: str, hypothesis: str) -> str:
    """Upper-bound repair: fix 1-to-1 meaning-critical substitutions using the reference.

    Only rewrites substitutions classified as vowel-length / gemination / hudhaa /
    ``hin-`` prefix deletion. Insertions, deletions (except leaving standalone
    ``hin`` deletes unrepaired without alignment insert), and other lexical
    substitutions are left unchanged — except deleted standalone ``hin`` is
    re-inserted when the alignment shows a pure delete of ``hin``.
    """
    ref = normalize_qubee_asr(reference)
    hyp = normalize_qubee_asr(hypothesis)
    if not hyp:
        return hyp
    out = process_words([ref], [hyp])
    ref_tokens = out.references[0]
    hyp_tokens = list(out.hypotheses[0])
    # Work on a mutable hyp token list with alignment-driven edits from the end
    # so index shifts stay valid.
    edits: list[tuple[str, int, int, list[str]]] = []
    for ch in out.alignments[0]:
        if (
            ch.type == "substitute"
            and (ch.ref_end_idx - ch.ref_start_idx) == 1
            and (ch.hyp_end_idx - ch.hyp_start_idx) == 1
        ):
            rw = ref_tokens[ch.ref_start_idx]
            hw = hyp_tokens[ch.hyp_start_idx]
            if (
                is_hin_prefix_deletion(rw, hw)
                or is_vowel_length_only(rw, hw)
                or is_gemination_only(rw, hw)
                or is_hudhaa_only(rw, hw)
            ):
                edits.append(("replace", ch.hyp_start_idx, ch.hyp_end_idx, [rw]))
        elif ch.type == "delete":
            restored = [ref_tokens[i] for i in range(ch.ref_start_idx, ch.ref_end_idx) if ref_tokens[i] == "hin"]
            if restored and (ch.ref_end_idx - ch.ref_start_idx) == len(restored):
                # Pure standalone hin deletion(s): insert back at hyp cursor.
                edits.append(("insert", ch.hyp_start_idx, ch.hyp_start_idx, restored))

    # Apply from right to left
    for op, start, end, tokens in sorted(edits, key=lambda e: e[1], reverse=True):
        if op == "replace":
            hyp_tokens[start:end] = tokens
        else:
            hyp_tokens[start:end] = tokens + hyp_tokens[start:end]
    return " ".join(hyp_tokens)


def build_unigram_lexicon(texts: Iterable[str], min_count: int = 1) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for text in texts:
        counts.update(normalize_qubee_asr(text).split())
    return {w: c for w, c in counts.items() if c >= min_count}


def skeleton_index(unigrams: dict[str, int]) -> dict[str, list[tuple[str, int]]]:
    """Map phonemic skeleton → [(word, count), ...] sorted by count descending."""
    idx: dict[str, list[tuple[str, int]]] = {}
    for w, c in unigrams.items():
        idx.setdefault(phonemic_skeleton(w), []).append((w, c))
    for key in idx:
        idx[key].sort(key=lambda pair: (-pair[1], pair[0]))
    return idx
