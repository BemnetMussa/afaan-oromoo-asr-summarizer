#!/usr/bin/env python3
"""Evaluate automated summarization grounding metrics against human audit sheets.

100% CPU / torch-free. Never modifies ``human_label`` columns in any audit sheet.

Outputs:
- ``artifacts/metrics/grounding_audit_report.json``
- ``artifacts/metrics/afriteva/afriteva_audit_diagnostics.csv`` (triage worksheet,
  ``human_label`` intentionally left blank for human annotation)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.normalize import normalize_qubee_asr
from src.summary_metrics import (
    PREFIX_LEN,
    _INSTITUTIONAL_TITLE_PREFIXES,
    _STRIP,
    extract_entities,
    ungrounded_capitalized_tokens,
    ungrounded_person_title_priors,
    unsupported_entities,
)

DEFAULT_SHEETS = {
    "mbart_title_free": Path("artifacts/metrics/mbart/mbart_title_free_audit_sheet.csv"),
    "afriteva_title_free": Path("artifacts/metrics/afriteva/afriteva_title_free_audit_sheet.csv"),
    "mbart_08_faithfulness": Path("artifacts/metrics/mbart/faithfulness_audit_sheet.csv"),
}
DEFAULT_OUT_JSON = Path("artifacts/metrics/grounding_audit_report.json")
DEFAULT_AFRITEVA_TRIAGE = Path("artifacts/metrics/afriteva/afriteva_audit_diagnostics.csv")

_VOWEL_COLLAPSE = re.compile(r"([aeiou])\1+")
_CONS_COLLAPSE = re.compile(r"([bcdfghjklmnpqrstvwxyz])\1+")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _phonemic_skeleton(word: str) -> str:
    return _CONS_COLLAPSE.sub(r"\1", _VOWEL_COLLAPSE.sub(r"\1", word.replace("'", "")))


def _ungrounded_tokens_relaxed(source: str, summary: str, *, prefix_len: int = PREFIX_LEN, use_skeleton: bool = False) -> list[str]:
    """Diagnostic variant of ``ungrounded_capitalized_tokens`` with optional skeleton/prefix relaxation."""
    src_tokens = set(normalize_qubee_asr(source).split())
    if use_skeleton:
        src_keys = {_phonemic_skeleton(t) for t in src_tokens}
        src_prefixes = {_phonemic_skeleton(t)[:prefix_len] for t in src_tokens if len(_phonemic_skeleton(t)) >= prefix_len}
    else:
        src_keys = src_tokens
        src_prefixes = {t[:prefix_len] for t in src_tokens if len(t) >= prefix_len}

    def _in_src(tok: str) -> bool:
        parts = normalize_qubee_asr(tok).split()
        if not parts:
            return True
        for p in parts:
            key = _phonemic_skeleton(p) if use_skeleton else p
            if len(key) < prefix_len:
                if key not in src_keys:
                    return False
            else:
                if key[:prefix_len] not in src_prefixes:
                    return False
        return True

    bad: list[str] = []
    seen: set[str] = set()
    for ent in extract_entities(summary):
        for tok in ent.split():
            if tok not in seen and not _in_src(tok):
                seen.add(tok)
                bad.append(tok)
    for sent in _SENT_SPLIT.split(summary or ""):
        toks = [t.strip(_STRIP) for t in sent.split() if t.strip(_STRIP)]
        if not toks:
            continue
        tok0 = toks[0]
        if not (tok0[0].isupper() and any(c.isalpha() for c in tok0) and len(tok0) > 2):
            continue
        if any(normalize_qubee_asr(tok0).startswith(p) for p in _INSTITUTIONAL_TITLE_PREFIXES):
            if tok0 not in seen and not _in_src(tok0):
                seen.add(tok0)
                bad.append(tok0)
    return bad


def _score_row(src: str, summ: str) -> dict:
    _, span_bad = unsupported_entities(src, summ)
    tok_bad = ungrounded_capitalized_tokens(src, summ)
    prior_bad = ungrounded_person_title_priors(src, summ)
    skel_bad = _ungrounded_tokens_relaxed(src, summ, prefix_len=5, use_skeleton=True)
    len4_bad = _ungrounded_tokens_relaxed(src, summ, prefix_len=4, use_skeleton=True)
    return {
        "span_unsupported": span_bad,
        "token_ungrounded": tok_bad,
        "person_title_prior": prior_bad,
        "token_ungrounded_skeleton5": skel_bad,
        "token_ungrounded_skeleton4": len4_bad,
        "flags": {
            "span_unsupported": bool(span_bad),
            "token_ungrounded": bool(tok_bad),
            "person_title_prior": bool(prior_bad),
            "token_ungrounded_skeleton5": bool(skel_bad),
            "token_ungrounded_skeleton4": bool(len4_bad),
            "token_or_prior": bool(tok_bad or prior_bad),
        },
    }


def _binary_metrics(y_true: list[bool], y_pred: list[bool]) -> dict:
    tp = sum(t and p for t, p in zip(y_true, y_pred))
    fp = sum((not t) and p for t, p in zip(y_true, y_pred))
    tn = sum((not t) and (not p) for t, p in zip(y_true, y_pred))
    fn = sum(t and (not p) for t, p in zip(y_true, y_pred))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    acc = (tp + tn) / max(1, len(y_true))
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "specificity": round(spec, 4),
        "accuracy": round(acc, 4),
    }


def audit_sheet(path: Path) -> tuple[dict, list[dict]]:
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    scored_rows: list[dict] = []
    detectors = (
        "span_unsupported",
        "token_ungrounded",
        "person_title_prior",
        "token_ungrounded_skeleton5",
        "token_ungrounded_skeleton4",
        "token_or_prior",
    )
    flag_counts = Counter()
    span_miss_token_hit = 0
    span_miss_prior_hit = 0

    for r in rows:
        sc = _score_row(r["source"], r["summary"])
        for d in detectors:
            if sc["flags"][d]:
                flag_counts[d] += 1
        if not sc["flags"]["span_unsupported"] and sc["flags"]["token_ungrounded"]:
            span_miss_token_hit += 1
        if not sc["flags"]["span_unsupported"] and sc["flags"]["person_title_prior"]:
            span_miss_prior_hit += 1
        scored_rows.append({"row": r, "score": sc})

    n = len(rows)
    label_counts = Counter(r["human_label"].strip() for r in rows if r["human_label"].strip())
    report: dict = {
        "path": str(path),
        "n_rows": n,
        "n_human_labeled": sum(label_counts.values()),
        "human_label_distribution": dict(label_counts),
        "detector_flag_rates": {
            d: {"flagged": flag_counts[d], "pct": round(100.0 * flag_counts[d] / max(1, n), 2)}
            for d in detectors
        },
        "span_missed_but_token_caught": span_miss_token_hit,
        "span_missed_but_prior_caught": span_miss_prior_hit,
    }

    if sum(label_counts.values()) == n and n > 0:
        y_strict = [r["human_label"].strip() == "hallucinated_entity" for r in rows]
        y_lenient = [r["human_label"].strip() in ("hallucinated_entity", "minor_distortion") for r in rows]
        report["agreement_vs_human"] = {
            "strict_hallucinated_only": {
                d: _binary_metrics(y_strict, [sr["score"]["flags"][d] for sr in scored_rows])
                for d in detectors
            },
            "lenient_hallucinated_or_distortion": {
                d: _binary_metrics(y_lenient, [sr["score"]["flags"][d] for sr in scored_rows])
                for d in detectors
            },
        }
        report["token_or_prior_error_cases_strict"] = {
            "false_positives": [
                {
                    "id": sr["row"]["id"],
                    "human_label": sr["row"]["human_label"].strip(),
                    "token_ungrounded": sr["score"]["token_ungrounded"],
                    "person_title_prior": sr["score"]["person_title_prior"],
                    "human_notes": sr["row"]["human_notes"].strip(),
                }
                for sr in scored_rows
                if sr["score"]["flags"]["token_or_prior"] and sr["row"]["human_label"].strip() != "hallucinated_entity"
            ],
            "false_negatives": [
                {
                    "id": sr["row"]["id"],
                    "human_label": sr["row"]["human_label"].strip(),
                    "span_unsupported": sr["score"]["span_unsupported"],
                    "human_notes": sr["row"]["human_notes"].strip(),
                }
                for sr in scored_rows
                if (not sr["score"]["flags"]["token_or_prior"]) and sr["row"]["human_label"].strip() == "hallucinated_entity"
            ],
        }

    return report, scored_rows


def write_triage_csv(scored_rows: list[dict], out_path: Path) -> None:
    """Write a pre-triaged worksheet keeping ``human_label`` blank for human review."""
    fieldnames = [
        "triage_priority",
        "id",
        "span_unsupported",
        "token_ungrounded",
        "person_title_prior",
        "token_ungrounded_skeleton5",
        "summary",
        "source",
        "human_label",
        "human_notes",
    ]

    def _priority(sr: dict) -> tuple[int, str]:
        f = sr["score"]["flags"]
        if not f["span_unsupported"] and f["person_title_prior"]:
            return (1, "P1_span_miss_prior_hit")
        if not f["span_unsupported"] and f["token_ungrounded"]:
            return (2, "P2_span_miss_token_hit")
        if f["span_unsupported"] and not f["token_ungrounded_skeleton5"]:
            return (3, "P3_possible_inflection_fp")
        if f["span_unsupported"]:
            return (4, "P4_span_flagged")
        return (5, "P5_all_clean")

    ranked = sorted(scored_rows, key=lambda sr: (_priority(sr)[0], sr["row"]["id"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for sr in ranked:
            _, label = _priority(sr)
            r = sr["row"]
            sc = sr["score"]
            writer.writerow(
                {
                    "triage_priority": label,
                    "id": r["id"],
                    "span_unsupported": "; ".join(sc["span_unsupported"]),
                    "token_ungrounded": "; ".join(sc["token_ungrounded"]),
                    "person_title_prior": "; ".join(sc["person_title_prior"]),
                    "token_ungrounded_skeleton5": "; ".join(sc["token_ungrounded_skeleton5"]),
                    "summary": r["summary"],
                    "source": r["source"],
                    "human_label": "",  # Intentionally blank for human annotation
                    "human_notes": "",
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit summarization grounding metrics against human audit sheets.")
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--afriteva-triage-csv", type=Path, default=DEFAULT_AFRITEVA_TRIAGE)
    args = parser.parse_args()

    full_report: dict = {"sheets": {}}
    for name, path in DEFAULT_SHEETS.items():
        if not path.exists():
            continue
        rep, scored = audit_sheet(path)
        full_report["sheets"][name] = rep
        print(f"\n=== {name} (n={rep['n_rows']}, labeled={rep['n_human_labeled']}) ===")
        for det, stats in rep["detector_flag_rates"].items():
            print(f"  flag {det:<28} {stats['flagged']:2d}/{rep['n_rows']} ({stats['pct']:5.1f}%)")
        print(f"  span_missed_but_token_caught: {rep['span_missed_but_token_caught']}")
        print(f"  span_missed_but_prior_caught: {rep['span_missed_but_prior_caught']}")
        if "agreement_vs_human" in rep:
            print("  -- vs human (strict: hallucinated_entity only) --")
            for det, m in rep["agreement_vs_human"]["strict_hallucinated_only"].items():
                print(
                    f"    {det:<28} P={m['precision']:.3f} R={m['recall']:.3f} "
                    f"F1={m['f1']:.3f} Spec={m['specificity']:.3f} "
                    f"(TP={m['tp']} FP={m['fp']} TN={m['tn']} FN={m['fn']})"
                )
        if name == "afriteva_title_free":
            write_triage_csv(scored, args.afriteva_triage_csv)
            print(f"  -> wrote blank-label triage worksheet: {args.afriteva_triage_csv}")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved grounding audit report to {args.out_json}")


if __name__ == "__main__":
    main()
