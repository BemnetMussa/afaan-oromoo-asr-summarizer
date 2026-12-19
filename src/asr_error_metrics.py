"""Meaning-critical ASR error metrics for Afaan Oromoo.

Ports the substitution taxonomy used in notebooks 09/11/12 into a reusable
module: vowel-length-only, gemination-only, hudhaa-only, and ``hin-`` negation
deletions (prefix substitutions and standalone ``hin`` deletions).

These errors flip or dilute speaker meaning and are not fixed by beam search
(Decision 12). Metrics are intended for ``Sagalee`` **dev** analysis; do not
use the test split for model selection.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Sequence

from jiwer import cer, process_words, wer

from .normalize import normalize_qubee_asr

_VOWEL_COLLAPSE = re.compile(r"([aeiou])\1+")
_CONS_COLLAPSE = re.compile(r"([bcdfghjklmnpqrstvwxyz])\1+")


def collapse_vowel_length(word: str) -> str:
    """Collapse repeated vowels (``aa`` → ``a``) for phonemic-length comparison."""
    return _VOWEL_COLLAPSE.sub(r"\1", word)


def collapse_gemination(word: str) -> str:
    """Collapse repeated consonants for gemination-only comparison."""
    return _CONS_COLLAPSE.sub(r"\1", word)


def strip_hudhaa(word: str) -> str:
    return word.replace("'", "")


def is_vowel_length_only(ref: str, hyp: str) -> bool:
    return ref != hyp and collapse_vowel_length(ref) == collapse_vowel_length(hyp)


def is_gemination_only(ref: str, hyp: str) -> bool:
    if ref == hyp or is_vowel_length_only(ref, hyp):
        return False
    return collapse_gemination(ref) == collapse_gemination(hyp)


def is_hudhaa_only(ref: str, hyp: str) -> bool:
    if ref == hyp or is_vowel_length_only(ref, hyp) or is_gemination_only(ref, hyp):
        return False
    return strip_hudhaa(ref) == strip_hudhaa(hyp)


def is_hin_prefix_deletion(ref: str, hyp: str) -> bool:
    """True when ``ref`` is ``hin`` + ``hyp`` (e.g. ``hintaane`` → ``taane``)."""
    return (
        ref.startswith("hin")
        and len(ref) >= 5
        and ref[3:] == hyp
        and hyp != ""
    )


def phonemic_skeleton(word: str) -> str:
    """Length-/gemination-/hudhaa-insensitive skeleton for lexicon grouping."""
    return collapse_gemination(collapse_vowel_length(strip_hudhaa(word)))


@dataclass
class MeaningErrorCounts:
    vowel_length_only: int = 0
    gemination_only: int = 0
    hudhaa_only: int = 0
    other_lexical_sub: int = 0
    hin_prefix_del_subs: int = 0
    hin_standalone_deletions: int = 0
    one_to_one_subs: int = 0

    @property
    def total_hin_deletions(self) -> int:
        return self.hin_prefix_del_subs + self.hin_standalone_deletions

    def as_breakdown(self) -> dict:
        return {
            "vowel_length_only": self.vowel_length_only,
            "gemination_only": self.gemination_only,
            "hudhaa_only": self.hudhaa_only,
            "other_lexical_sub": self.other_lexical_sub,
            "one_to_one_subs": self.one_to_one_subs,
            "hin_negation_errors": {
                "hin_prefix_del_subs": self.hin_prefix_del_subs,
                "hin_standalone_deletions": self.hin_standalone_deletions,
                "total_hin_deletions": self.total_hin_deletions,
            },
        }


@dataclass
class MeaningAuditResult:
    n: int
    wer_pct: float
    cer_pct: float
    spaceless_cer_pct: float
    hits: int
    substitutions: int
    deletions: int
    insertions: int
    total_ref_words: int
    meaning: MeaningErrorCounts = field(default_factory=MeaningErrorCounts)
    top_substitutions: list[list] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("meaning")
        breakdown = self.meaning.as_breakdown()
        d["1to1_sub_breakdown"] = {
            "vowel_length_only": breakdown["vowel_length_only"],
            "gemination_only": breakdown["gemination_only"],
            "hudhaa_only": breakdown["hudhaa_only"],
            "other_lexical_sub": breakdown["other_lexical_sub"],
        }
        d["hin_negation_errors"] = breakdown["hin_negation_errors"]
        d["one_to_one_subs"] = breakdown["one_to_one_subs"]
        d["top_20_substitutions"] = d.pop("top_substitutions")
        return d


def classify_1to1_substitution(ref_word: str, hyp_word: str) -> str:
    """Return the taxonomy label for a single 1-to-1 substitution pair."""
    if is_vowel_length_only(ref_word, hyp_word):
        return "vowel_length_only"
    if is_gemination_only(ref_word, hyp_word):
        return "gemination_only"
    if is_hudhaa_only(ref_word, hyp_word):
        return "hudhaa_only"
    return "other_lexical_sub"


def audit_meaning_errors(
    references: Sequence[str],
    hypotheses: Sequence[str],
    *,
    already_normalized: bool = False,
    top_k: int = 20,
) -> MeaningAuditResult:
    """Compute WER/CER plus meaning-critical substitution / ``hin-`` deletion counts.

    Classification mirrors notebooks 09/11/12:
    - 1-to-1 substitutions are bucketed as vowel-length / gemination / hudhaa / other.
    - ``hin`` + stem → stem substitutions increment ``hin_prefix_del_subs``.
    - Deleted standalone ``hin`` tokens increment ``hin_standalone_deletions``.
    """
    if len(references) != len(hypotheses):
        raise ValueError(f"Length mismatch: {len(references)} refs vs {len(hypotheses)} hyps")
    if not already_normalized:
        refs = [normalize_qubee_asr(r) for r in references]
        hyps = [normalize_qubee_asr(h) for h in hypotheses]
    else:
        refs = list(references)
        hyps = list(hypotheses)

    out = process_words(refs, hyps)
    meaning = MeaningErrorCounts()
    sub_pairs: Counter[tuple[str, str]] = Counter()

    for ref_tokens, hyp_tokens, chunks in zip(out.references, out.hypotheses, out.alignments):
        for ch in chunks:
            if (
                ch.type == "substitute"
                and (ch.ref_end_idx - ch.ref_start_idx) == 1
                and (ch.hyp_end_idx - ch.hyp_start_idx) == 1
            ):
                rw = ref_tokens[ch.ref_start_idx]
                hw = hyp_tokens[ch.hyp_start_idx]
                sub_pairs[(rw, hw)] += 1
                meaning.one_to_one_subs += 1
                if is_hin_prefix_deletion(rw, hw):
                    meaning.hin_prefix_del_subs += 1
                label = classify_1to1_substitution(rw, hw)
                if label == "vowel_length_only":
                    meaning.vowel_length_only += 1
                elif label == "gemination_only":
                    meaning.gemination_only += 1
                elif label == "hudhaa_only":
                    meaning.hudhaa_only += 1
                else:
                    meaning.other_lexical_sub += 1
            elif ch.type == "delete":
                for idx in range(ch.ref_start_idx, ch.ref_end_idx):
                    if ref_tokens[idx] == "hin":
                        meaning.hin_standalone_deletions += 1

    total_ref_words = out.hits + out.substitutions + out.deletions
    spaceless = cer([r.replace(" ", "") for r in refs], [p.replace(" ", "") for p in hyps])
    return MeaningAuditResult(
        n=len(refs),
        wer_pct=round(wer(refs, hyps) * 100, 2),
        cer_pct=round(cer(refs, hyps) * 100, 2),
        spaceless_cer_pct=round(spaceless * 100, 2),
        hits=out.hits,
        substitutions=out.substitutions,
        deletions=out.deletions,
        insertions=out.insertions,
        total_ref_words=total_ref_words,
        meaning=meaning,
        top_substitutions=[[f"{a} -> {b}", c] for (a, b), c in sub_pairs.most_common(top_k)],
    )


def polarity_token_set(text: str) -> set[str]:
    """Return ASR-normalized tokens that carry explicit ``hin`` / ``hin-`` negation."""
    toks = normalize_qubee_asr(text).split()
    return {t for t in toks if t == "hin" or (t.startswith("hin") and len(t) >= 5)}


def polarity_agreement(reference: str, hypothesis: str) -> dict:
    """Compare negation-token sets between reference and hypothesis.

    ``precision`` / ``recall`` are over polarity tokens (empty-safe).
    ``polarity_flip_risk`` is True when the reference has a negation token that is
    entirely absent from the hypothesis set (prefix or standalone).
    """
    ref_p = polarity_token_set(reference)
    hyp_p = polarity_token_set(hypothesis)
    inter = ref_p & hyp_p
    prec = len(inter) / len(hyp_p) if hyp_p else 1.0
    rec = len(inter) / len(ref_p) if ref_p else 1.0
    missing = sorted(ref_p - hyp_p)
    return {
        "ref_polarity_tokens": sorted(ref_p),
        "hyp_polarity_tokens": sorted(hyp_p),
        "missing_in_hyp": missing,
        "extra_in_hyp": sorted(hyp_p - ref_p),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "polarity_flip_risk": bool(missing),
    }


def summarize_polarity(references: Sequence[str], hypotheses: Sequence[str]) -> dict:
    """Corpus-level polarity preservation rates (including false negation additions)."""
    n_with_neg = 0
    n_flip_risk = 0
    n_false_neg_utts = 0
    n_aff_with_false_neg = 0
    recalls: list[float] = []
    precisions: list[float] = []
    for ref, hyp in zip(references, hypotheses):
        stats = polarity_agreement(ref, hyp)
        if stats["ref_polarity_tokens"]:
            n_with_neg += 1
            recalls.append(stats["recall"])
            if stats["polarity_flip_risk"]:
                n_flip_risk += 1
        if stats["extra_in_hyp"]:
            n_false_neg_utts += 1
            if not stats["ref_polarity_tokens"]:
                n_aff_with_false_neg += 1
        if stats["hyp_polarity_tokens"]:
            precisions.append(stats["precision"])
    n_aff = len(references) - n_with_neg
    return {
        "n_utterances": len(references),
        "n_with_ref_negation": n_with_neg,
        "n_polarity_flip_risk": n_flip_risk,
        "pct_flip_risk_among_negated": round(100.0 * n_flip_risk / n_with_neg, 2) if n_with_neg else 0.0,
        "n_utts_with_extra_negation": n_false_neg_utts,
        "n_affirmative_with_false_negation": n_aff_with_false_neg,
        "pct_false_neg_among_affirmative": round(100.0 * n_aff_with_false_neg / n_aff, 2) if n_aff else 0.0,
        "mean_polarity_precision": round(sum(precisions) / len(precisions), 4) if precisions else 1.0,
        "mean_polarity_recall": round(sum(recalls) / len(recalls), 4) if recalls else 1.0,
    }


# Silence unused-import lint for helpers re-exported to callers.
__all__ = [
    "MeaningAuditResult",
    "MeaningErrorCounts",
    "audit_meaning_errors",
    "classify_1to1_substitution",
    "collapse_gemination",
    "collapse_vowel_length",
    "is_gemination_only",
    "is_hin_prefix_deletion",
    "is_hudhaa_only",
    "is_vowel_length_only",
    "phonemic_skeleton",
    "polarity_agreement",
    "polarity_token_set",
    "strip_hudhaa",
    "summarize_polarity",
]
