#!/usr/bin/env python3
"""Meaning-critical post-ASR error audit & ablation on Sagalee **dev** only.

Never uses ``sagalee_test_predictions.csv``.

Lexicon modes:
- If ``--lexicon-json`` is provided, uses that external training-only unigram lexicon.
- Otherwise, builds a **sentence-disjoint 5-fold CV proxy** over Sagalee dev unique
  normalized sentences (grouped by normalized reference so no exact sentence appears
  in its own fold across speakers). Clearly tagged as a dev-CV proxy, not a
  production training lexicon.

Also computes the ``oracle_meaning_correct`` upper bound to show the exact
recoverable ceiling for vowel-length, gemination, hudhaa, ``hin-`` prefix, and
standalone ``hin`` deletion errors.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import zlib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.asr_error_metrics import audit_meaning_errors, summarize_polarity
from src.asr_postcorrect import (
    OromoASRPostCorrector,
    PostCorrectStats,
    build_unigram_lexicon,
    oracle_meaning_correct,
)
from src.normalize import normalize_qubee_asr

DEFAULT_OUT = Path("artifacts/metrics/whisper/postcorrect_dev_eval.json")
SYSTEMS = [
    ("ckpt2000_greedy", Path("artifacts/metrics/whisper/sagalee_dev_predictions.csv"), "greedy"),
    ("ckpt2000_beam4", Path("artifacts/metrics/whisper/sagalee_dev_predictions.csv"), "beam4"),
    ("continued_greedy", Path("artifacts/metrics/whisper/continued_dev_predictions.csv"), "greedy"),
    ("continued_beam4", Path("artifacts/metrics/whisper/continued_dev_predictions.csv"), "beam4"),
    ("mms_zero_shot", Path("artifacts/metrics/mms/mms_zero_shot_dev_predictions.csv"), "mms_zero_shot"),
]

ABLATION_CONFIGS: dict[str, dict] = {
    "skel_all_mc2_r1.5": {
        "mode": "skeleton",
        "only_oov": False,
        "allow_hin_restore": False,
        "min_count": 2,
        "min_gain_ratio": 1.5,
    },
    "skel_oov_mc2_r1.5": {
        "mode": "skeleton",
        "only_oov": True,
        "allow_hin_restore": False,
        "min_count": 2,
        "min_gain_ratio": 1.5,
    },
    "skel_all_mc3_r3.0": {
        "mode": "skeleton",
        "only_oov": False,
        "allow_hin_restore": False,
        "min_count": 3,
        "min_gain_ratio": 3.0,
    },
    "skel_all_mc5_r5.0": {
        "mode": "skeleton",
        "only_oov": False,
        "allow_hin_restore": False,
        "min_count": 5,
        "min_gain_ratio": 5.0,
    },
    "skel_hin_mc3_r3.0": {
        "mode": "skeleton",
        "only_oov": False,
        "allow_hin_restore": True,
        "min_count": 3,
        "min_gain_ratio": 3.0,
        "hin_restore_min_count": 3,
    },
    "var1_all_mc2_r1.5_hin": {
        "mode": "variants",
        "max_hops": 1,
        "only_oov": False,
        "allow_hin_restore": True,
        "min_count": 2,
        "min_gain_ratio": 1.5,
    },
    "var2_all_mc2_r1.5_hin": {
        "mode": "variants",
        "max_hops": 2,
        "only_oov": False,
        "allow_hin_restore": True,
        "min_count": 2,
        "min_gain_ratio": 1.5,
    },
}


def _load_rows(csv_path: Path, hyp_col: str) -> list[dict]:
    if "test" in csv_path.name.lower():
        raise ValueError(f"Refusing to run post-correction tuning on a test split file: {csv_path}")
    rows: list[dict] = []
    with csv_path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(
                {
                    "utterance_id": r["utterance_id"],
                    "speaker_id": r.get("speaker_id", ""),
                    "dialect": r.get("dialect", ""),
                    "bucket": r.get("bucket", ""),
                    "reference": normalize_qubee_asr(r["reference"]),
                    "hypothesis": normalize_qubee_asr(r[hyp_col]),
                }
            )
    return rows


def _assign_sentence_folds(rows: list[dict], n_folds: int = 5) -> list[int]:
    return [zlib.crc32(r["reference"].encode("utf-8")) % n_folds for r in rows]


def _run_lexicon_cv(
    rows: list[dict],
    folds: list[int],
    n_folds: int,
    cfg: dict,
    external_unigrams: dict[str, int] | None,
) -> tuple[list[str], dict]:
    stats = PostCorrectStats()
    if external_unigrams is not None:
        pc = OromoASRPostCorrector(unigrams=external_unigrams, **cfg)
        preds = [pc.correct(r["hypothesis"], stats=stats) for r in rows]
        return preds, stats.as_dict()

    # Pre-build one corrector per fold using only out-of-fold unique sentences' occurrences.
    fold_pcs: list[OromoASRPostCorrector] = []
    for k in range(n_folds):
        train_texts = [r["reference"] for r, f in zip(rows, folds) if f != k]
        uni = build_unigram_lexicon(train_texts, min_count=1)
        fold_pcs.append(OromoASRPostCorrector(unigrams=uni, **cfg))

    preds = [fold_pcs[f].correct(r["hypothesis"], stats=stats) for r, f in zip(rows, folds)]
    return preds, stats.as_dict()


def _utt_edit_distance(ref: str, hyp: str) -> int:
    from jiwer import process_words

    out = process_words([ref], [hyp])
    return out.substitutions + out.deletions + out.insertions


def _score_condition(
    refs: list[str],
    base_hyps: list[str],
    hyps: list[str],
    rows: list[dict],
    pc_stats: dict | None = None,
    include_slices: bool = False,
) -> dict:
    audit = audit_meaning_errors(refs, hyps, already_normalized=True).to_dict()
    audit.pop("top_20_substitutions", None)
    pol = summarize_polarity(refs, hyps)

    improved = regressed = unchanged = 0
    for ref, bh, ch in zip(refs, base_hyps, hyps):
        if bh == ch:
            unchanged += 1
            continue
        d_base = _utt_edit_distance(ref, bh)
        d_cur = _utt_edit_distance(ref, ch)
        if d_cur < d_base:
            improved += 1
        elif d_cur > d_base:
            regressed += 1
        else:
            unchanged += 1

    payload: dict = {
        "metrics": audit,
        "polarity": pol,
        "vs_baseline": {
            "utts_improved": improved,
            "utts_regressed": regressed,
            "utts_unchanged": unchanged,
        },
    }
    if pc_stats is not None:
        payload["postcorrect_stats"] = pc_stats

    if include_slices:
        by_bucket: dict[str, dict] = {}
        for bucket in ("seen_exact", "unseen"):
            idxs = [i for i, r in enumerate(rows) if r["bucket"] == bucket]
            if idxs:
                b_refs = [refs[i] for i in idxs]
                b_hyps = [hyps[i] for i in idxs]
                b_aud = audit_meaning_errors(b_refs, b_hyps, already_normalized=True).to_dict()
                b_aud.pop("top_20_substitutions", None)
                by_bucket[bucket] = {
                    "metrics": b_aud,
                    "polarity": summarize_polarity(b_refs, b_hyps),
                }
        by_dialect: dict[str, dict] = {}
        dialect_groups: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(rows):
            dialect_groups[r["dialect"]].append(i)
        for dialect, idxs in sorted(dialect_groups.items()):
            d_refs = [refs[i] for i in idxs]
            d_hyps = [hyps[i] for i in idxs]
            d_aud = audit_meaning_errors(d_refs, d_hyps, already_normalized=True).to_dict()
            d_aud.pop("top_20_substitutions", None)
            by_dialect[dialect] = {"n": len(idxs), "wer_pct": d_aud["wer_pct"], "cer_pct": d_aud["cer_pct"]}
        payload["by_bucket"] = by_bucket
        payload["by_dialect"] = by_dialect

    return payload


def _fmt_row(label: str, cond: dict) -> str:
    m = cond["metrics"]
    b = m["1to1_sub_breakdown"]
    h = m["hin_negation_errors"]["total_hin_deletions"]
    p = cond["polarity"]
    vb = cond["vs_baseline"]
    return (
        f"  {label:<24} WER={m['wer_pct']:5.2f} CER={m['cer_pct']:4.2f} "
        f"vl={b['vowel_length_only']:4d} gem={b['gemination_only']:3d} hud={b['hudhaa_only']:2d} "
        f"hinDel={h:2d} flip={p['pct_flip_risk_among_negated']:5.2f}% fNeg={p['pct_false_neg_among_affirmative']:4.2f}% "
        f"(+{vb['utts_improved']}/-{vb['utts_regressed']})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate meaning-critical ASR post-correction on Sagalee dev.")
    parser.add_argument("--lexicon-json", type=Path, default=None, help="Optional training-only unigram lexicon JSON.")
    parser.add_argument("--n-folds", type=int, default=5, help="Folds for sentence-disjoint dev-CV proxy.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output JSON path.")
    args = parser.parse_args()

    external_unigrams: dict[str, int] | None = None
    lexicon_source = f"dev_sentence_disjoint_{args.n_folds}fold_cv_proxy"
    if args.lexicon_json is not None:
        raw = json.loads(args.lexicon_json.read_text(encoding="utf-8"))
        external_unigrams = {
            str(k): int(v) for k, v in (raw["unigrams"] if isinstance(raw, dict) and "unigrams" in raw else raw).items()
        }
        lexicon_source = f"external_json:{args.lexicon_json}"

    report: dict = {
        "experiment": "Proposal A: Meaning-critical post-ASR error audit & lexicon post-correction",
        "split": "turiabu/Sagalee (dev, n=2387) — test split untouched",
        "lexicon_source": lexicon_source,
        "lexicon_caveat": (
            "Sentence-disjoint CV groups all speaker occurrences of each unique normalized dev sentence "
            "into the same fold (0 exact sentence leakage), but remains an in-domain small-corpus proxy "
            "(~22k tokens/fold, 12 near_duplicate dev items); replace with Sagalee train + XL-Sum train "
            "lexicon via --lexicon-json for deployment."
            if external_unigrams is None
            else "Using external unigram lexicon; ensure it was built from training splits only."
        ),
        "ablation_configs": ABLATION_CONFIGS,
        "systems": {},
    }

    for sys_name, csv_path, hyp_col in SYSTEMS:
        rows = _load_rows(csv_path, hyp_col)
        refs = [r["reference"] for r in rows]
        base_hyps = [r["hypothesis"] for r in rows]
        folds = _assign_sentence_folds(rows, n_folds=args.n_folds)
        unique_sents = len({r["reference"] for r in rows})
        print(f"\n=== {sys_name} (n={len(rows)}, unique_refs={unique_sents}) ===")

        sys_out: dict = {"n": len(rows), "unique_refs": unique_sents, "conditions": {}}
        base_scored = _score_condition(refs, base_hyps, base_hyps, rows, include_slices=True)
        sys_out["conditions"]["baseline"] = base_scored
        print(_fmt_row("baseline", base_scored))

        best_label = None
        best_wer = base_scored["metrics"]["wer_pct"]
        for cfg_name, cfg in ABLATION_CONFIGS.items():
            preds, pc_stats = _run_lexicon_cv(rows, folds, args.n_folds, cfg, external_unigrams)
            include_slices = cfg_name in ("skel_all_mc2_r1.5", "skel_oov_mc2_r1.5", "skel_all_mc3_r3.0")
            scored = _score_condition(refs, base_hyps, preds, rows, pc_stats=pc_stats, include_slices=include_slices)
            sys_out["conditions"][cfg_name] = scored
            print(_fmt_row(cfg_name, scored))
            if scored["metrics"]["wer_pct"] < best_wer:
                best_wer = scored["metrics"]["wer_pct"]
                best_label = cfg_name

        oracle_hyps = [oracle_meaning_correct(r, h) for r, h in zip(refs, base_hyps)]
        oracle_scored = _score_condition(refs, base_hyps, oracle_hyps, rows, include_slices=True)
        sys_out["conditions"]["oracle_meaning_only"] = oracle_scored
        sys_out["best_lexicon_config_by_wer"] = best_label
        sys_out["recoverable_wer_pts"] = round(
            base_scored["metrics"]["wer_pct"] - oracle_scored["metrics"]["wer_pct"], 2
        )
        print(_fmt_row("oracle_meaning_only", oracle_scored))
        print(
            f"  -> oracle recoverable WER: -{sys_out['recoverable_wer_pts']:.2f} pts "
            f"({base_scored['metrics']['wer_pct']:.2f}% -> {oracle_scored['metrics']['wer_pct']:.2f}%)"
        )
        report["systems"][sys_name] = sys_out

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved evaluation report to {args.out}")


if __name__ == "__main__":
    main()
