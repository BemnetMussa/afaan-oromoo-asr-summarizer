#!/usr/bin/env python3
"""Oracle vs. Cascade evaluation on real BBC/VOA Afaan Oromoo broadcast clips.

Expected input: ``data/broadcasts/manifest.csv`` with required columns:
    audio_file, source, reference_transcript, reference_summary

See ``docs/BROADCAST_EVAL_PROTOCOL.md`` for collection, annotation, and usage.

Reports a 3-rung decomposition so punctuation/casing loss is not confounded with
ASR word errors:
1. ``oracle_clean``:     human display transcript -> summarizer
2. ``oracle_asr_style``: human lowercased/unpunctuated transcript -> summarizer
3. ``cascade``:          Whisper transcript -> normalize_qubee_asr -> summarizer

Outputs:
    artifacts/metrics/cascade/broadcast_eval.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.normalize import normalize_qubee_asr, normalize_qubee_text, script_profile
from src.summary_metrics import (
    bullet_lead_copy_pct,
    bullet_repeat_3gram_pct,
    entity_precision_source,
    person_title_hallucination_rate,
)

DEFAULT_MANIFEST = Path("data/broadcasts/manifest.csv")
DEFAULT_OUT = Path("artifacts/metrics/cascade/broadcast_eval.json")
DEFAULT_WHISPER = Path("artifacts/models/whisper_lora_om_continued")
DEFAULT_SUMMARIZER = Path("artifacts/models/mbart_title_free_om")

REQUIRED_COLUMNS = ("audio_file", "source", "reference_transcript", "reference_summary")
SUPPORTED_AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def validate_manifest(manifest_path: Path, *, check_audio_exists: bool = True) -> dict:
    """Validate a broadcast evaluation manifest before running GPU inference.

    Returns a summary dict with ``valid``, ``n_clips``, ``errors``, ``warnings``,
    and basic corpus stats (word counts and script check).
    """
    errors: list[str] = []
    warnings: list[str] = []

    if not manifest_path.exists():
        return {
            "valid": False,
            "n_clips": 0,
            "errors": [
                f"Manifest not found at {manifest_path}. See docs/BROADCAST_EVAL_PROTOCOL.md for the expected format."
            ],
            "warnings": [],
            "stats": {},
        }

    with manifest_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        missing_cols = [c for c in REQUIRED_COLUMNS if c not in fieldnames]
        if missing_cols:
            return {
                "valid": False,
                "n_clips": 0,
                "errors": [f"Missing required column(s): {', '.join(missing_cols)}"],
                "warnings": [],
                "stats": {},
            }
        rows = list(reader)

    if not rows:
        errors.append(f"{manifest_path} has 0 data rows.")

    seen_audio: set[str] = set()
    tr_words: list[int] = []
    sum_words: list[int] = []
    non_latin_clips = 0

    for idx, row in enumerate(rows, start=2):  # 1-based CSV line including header
        audio_file = (row.get("audio_file") or "").strip()
        source = (row.get("source") or "").strip()
        ref_tr = (row.get("reference_transcript") or "").strip()
        ref_sum = (row.get("reference_summary") or "").strip()

        if not audio_file:
            errors.append(f"Row {idx}: empty audio_file.")
        else:
            if audio_file in seen_audio:
                errors.append(f"Row {idx}: duplicate audio_file '{audio_file}'.")
            seen_audio.add(audio_file)
            ext = Path(audio_file).suffix.lower()
            if ext not in SUPPORTED_AUDIO_EXTS:
                errors.append(
                    f"Row {idx}: unsupported audio extension '{ext}' (expected one of {sorted(SUPPORTED_AUDIO_EXTS)})."
                )
            audio_path = manifest_path.parent / audio_file
            if check_audio_exists and not audio_path.exists():
                errors.append(f"Row {idx}: audio file not found: {audio_path}")

        if not source:
            warnings.append(f"Row {idx}: empty source label (e.g. BBC/VOA/OBN).")
        if not ref_tr:
            errors.append(f"Row {idx}: empty reference_transcript.")
        else:
            tr_words.append(len(normalize_qubee_asr(ref_tr).split()))
            prof = script_profile(ref_tr)
            if prof.get("non_latin_tokens"):
                non_latin_clips += 1
                warnings.append(
                    f"Row {idx}: reference_transcript contains non-Latin tokens ({prof['non_latin_tokens'][:3]}); "
                    "normalizer will transliterate/strip them."
                )
        if not ref_sum:
            errors.append(f"Row {idx}: empty reference_summary.")
        else:
            sum_words.append(len(normalize_qubee_asr(ref_sum).split()))

    stats = {
        "n_clips": len(rows),
        "mean_transcript_words": round(sum(tr_words) / len(tr_words), 1) if tr_words else 0.0,
        "mean_summary_words": round(sum(sum_words) / len(sum_words), 1) if sum_words else 0.0,
        "clips_with_non_latin_transcript": non_latin_clips,
    }
    return {
        "valid": not errors,
        "n_clips": len(rows),
        "errors": errors,
        "warnings": warnings,
        "stats": stats,
    }


def compute_gap_breakdown(oracle_clean: dict, oracle_asr_style: dict, cascade: dict) -> dict:
    """Decompose total Oracle->Cascade drop into formatting loss vs. ASR error loss."""
    keys = ("rouge1", "rouge2", "rougeL", "chrf++", "entity_precision_source_pct")
    out: dict[str, dict[str, float | None]] = {}
    for k in keys:
        oc = oracle_clean.get(k)
        oa = oracle_asr_style.get(k)
        ca = cascade.get(k)
        if oc is None or oa is None or ca is None:
            out[k] = {"formatting_drop": None, "asr_drop": None, "total_drop": None}
        else:
            out[k] = {
                "formatting_drop": round(oa - oc, 2),
                "asr_drop": round(ca - oa, 2),
                "total_drop": round(ca - oc, 2),
            }
    return out


def _score_summaries(preds: list[str], refs: list[str], sources: list[str], rouge, chrf) -> dict:
    r = rouge.compute(predictions=preds, references=refs)
    out = {k: round(r[k] * 100, 2) for k in ("rouge1", "rouge2", "rougeL")}
    out["chrf++"] = round(chrf.compute(predictions=preds, references=refs, word_order=2)["score"], 2)
    out.update(entity_precision_source(sources, preds))
    out.update(person_title_hallucination_rate(sources, preds))
    return out


def _finalize_rung(
    joined: list[str],
    refs: list[str],
    clean_sources: list[str],
    bullets_all: list[list[str]],
    windows_all: list[list[str]],
    rouge,
    chrf,
) -> dict:
    metrics = _score_summaries(joined, refs, clean_sources, rouge, chrf)
    metrics["lead_copy_pct"] = bullet_lead_copy_pct(windows_all, bullets_all)
    metrics["repeat_3gram_pct"] = bullet_repeat_3gram_pct(bullets_all)
    metrics["mean_bullets"] = round(sum(len(b) for b in bullets_all) / max(1, len(bullets_all)), 2)
    metrics["mean_windows"] = round(sum(len(w) for w in windows_all) / max(1, len(windows_all)), 2)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 3-rung Oracle vs. Cascade on real broadcast clips.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--whisper-adapter", type=Path, default=DEFAULT_WHISPER)
    parser.add_argument(
        "--summarizer-adapter",
        "--mbart-adapter",
        dest="summarizer_adapter",
        type=Path,
        default=DEFAULT_SUMMARIZER,
        help="Path to mBART-50 or AfriTeVa V2 LoRA adapter (--mbart-adapter kept as alias).",
    )
    parser.add_argument("--window-tokens", type=int, default=400)
    parser.add_argument("--faithfulness-rerank", action="store_true")
    parser.add_argument("--entity-guard", action="store_true")
    parser.add_argument("--diverse-beams", action="store_true")
    parser.add_argument("--validate-only", action="store_true", help="Validate manifest without loading models.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    validation = validate_manifest(args.manifest, check_audio_exists=True)
    if args.validate_only:
        print(json.dumps(validation, indent=2, ensure_ascii=False))
        raise SystemExit(0 if validation["valid"] else 1)

    if not validation["valid"]:
        raise SystemExit(
            "Manifest validation failed:\n- " + "\n- ".join(validation["errors"])
        )

    import evaluate
    from jiwer import cer, wer

    from src.pipeline import OromoBroadcastPipeline, summarize_bullets

    with args.manifest.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    pipe = OromoBroadcastPipeline(args.whisper_adapter, summarizer_adapter=args.summarizer_adapter)
    rouge = evaluate.load("rouge")
    chrf = evaluate.load("chrf")

    ref_transcripts_disp: list[str] = []
    ref_transcripts_asr: list[str] = []
    hyp_transcripts_asr: list[str] = []
    ref_summaries: list[str] = []

    oc_joined, oa_joined, ca_joined = [], [], []
    oc_bullets_all, oa_bullets_all, ca_bullets_all = [], [], []
    oc_windows_all, oa_windows_all, ca_windows_all = [], [], []
    clip_records: list[dict] = []

    sum_kwargs = {
        "max_tokens": args.window_tokens,
        "faithfulness_rerank": args.faithfulness_rerank,
        "entity_guard": args.entity_guard,
        "diverse_beams": args.diverse_beams,
    }

    for row in rows:
        audio_path = args.manifest.parent / row["audio_file"].strip()
        res = pipe.run(
            audio_path,
            window_tokens=args.window_tokens,
            faithfulness_rerank=args.faithfulness_rerank,
            entity_guard=args.entity_guard,
            diverse_beams=args.diverse_beams,
        )

        ref_tr_disp = normalize_qubee_text(row["reference_transcript"])
        ref_tr_asr = normalize_qubee_asr(row["reference_transcript"])
        ref_sum = normalize_qubee_text(row["reference_summary"])

        oc_bullets, oc_windows = summarize_bullets(ref_tr_disp, pipe.m_tokenizer, pipe.m_model, **sum_kwargs)
        oa_bullets, oa_windows = summarize_bullets(ref_tr_asr, pipe.m_tokenizer, pipe.m_model, **sum_kwargs)

        ref_transcripts_disp.append(ref_tr_disp)
        ref_transcripts_asr.append(ref_tr_asr)
        hyp_transcripts_asr.append(res.transcript)
        ref_summaries.append(ref_sum)

        oc_joined.append(" ".join(oc_bullets))
        oa_joined.append(" ".join(oa_bullets))
        ca_joined.append(" ".join(res.bullets))
        oc_bullets_all.append(oc_bullets)
        oa_bullets_all.append(oa_bullets)
        ca_bullets_all.append(res.bullets)
        oc_windows_all.append(oc_windows)
        oa_windows_all.append(oa_windows)
        ca_windows_all.append(res.windows)

        clip_records.append(
            {
                "audio_file": row["audio_file"].strip(),
                "source": row.get("source", "").strip(),
                "audio_seconds": res.audio_seconds,
                "timings": res.timings,
                "wer_pct": round(wer(ref_tr_asr, res.transcript) * 100, 2),
                "cer_pct": round(cer(ref_tr_asr, res.transcript) * 100, 2),
                "oracle_clean_bullets": oc_bullets,
                "oracle_asr_style_bullets": oa_bullets,
                "cascade_bullets": res.bullets,
                "transcript": res.transcript,
            }
        )

    oracle_clean = _finalize_rung(oc_joined, ref_summaries, ref_transcripts_disp, oc_bullets_all, oc_windows_all, rouge, chrf)
    oracle_asr = _finalize_rung(oa_joined, ref_summaries, ref_transcripts_disp, oa_bullets_all, oa_windows_all, rouge, chrf)
    cascade = _finalize_rung(ca_joined, ref_summaries, ref_transcripts_disp, ca_bullets_all, ca_windows_all, rouge, chrf)

    payload = {
        "config": {
            "manifest": str(args.manifest),
            "whisper_adapter": str(args.whisper_adapter),
            "summarizer_adapter": str(args.summarizer_adapter),
            "window_tokens": args.window_tokens,
            "faithfulness_rerank": args.faithfulness_rerank,
            "entity_guard": args.entity_guard,
            "diverse_beams": args.diverse_beams,
        },
        "n_clips": len(rows),
        "asr_overall": {
            "wer_pct": round(wer(ref_transcripts_asr, hyp_transcripts_asr) * 100, 2),
            "cer_pct": round(cer(ref_transcripts_asr, hyp_transcripts_asr) * 100, 2),
        },
        "oracle_clean": oracle_clean,
        "oracle_asr_style": oracle_asr,
        "cascade_summary": cascade,
        "gap_breakdown": compute_gap_breakdown(oracle_clean, oracle_asr, cascade),
        "clips": clip_records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                k: payload[k]
                for k in ("n_clips", "asr_overall", "oracle_clean", "oracle_asr_style", "cascade_summary", "gap_breakdown")
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
