"""Phase 7 — Paired Bootstrap, Subgroup (Clean vs. ASR), and Qualitative Analysis on 200 Validation Docs.

Operates strictly on artifacts/models/phase6/analysis/phase7/predictions/*.jsonl.
Held-out test set (n=757) is NEVER accessed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from rouge_score import rouge_scorer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.summary_metrics import ungrounded_person_title_priors, unsupported_entities

PRED_DIR = Path("artifacts/models/phase6/analysis/phase7/predictions")
OUT_DIR = Path("artifacts/models/phase6/analysis/phase7")

FILES = {
    "A": PRED_DIR / "A_baseline_512.jsonl",
    "B": PRED_DIR / "B_1024_unfiltered_ep4.jsonl",
    "C-Ep2": PRED_DIR / "C_step_1024_clean_ep2.jsonl",
    "C-Ep6": PRED_DIR / "C_step_1024_clean_ep6.jsonl",
}


def load_records(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def score_per_doc(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    out = []
    for r in rows:
        sc = scorer.score(r["reference"], r["prediction"])
        ents, bad = unsupported_entities(r["source"], r["prediction"], canonical_equiv=True)
        priors = ungrounded_person_title_priors(r["source"], r["prediction"], canonical_equiv=True)
        out.append(
            {
                "doc_id": r["doc_id"],
                "input_style": r["input_style"],
                "r1": sc["rouge1"].fmeasure * 100.0,
                "r2": sc["rouge2"].fmeasure * 100.0,
                "rl": sc["rougeL"].fmeasure * 100.0,
                "n_ents": len(ents),
                "n_unsup": len(bad),
                "has_unsup": 1.0 if bad else 0.0,
                "unsup_list": bad,
                "n_priors": len(priors),
                "has_prior": 1.0 if priors else 0.0,
                "prior_list": priors,
                "prediction": r["prediction"],
                "reference": r["reference"],
                "source": r["source"],
            }
        )
    return out


def paired_bootstrap_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    """Bootstrap CI for mean(x - y) over paired documents."""
    rng = np.random.default_rng(seed)
    diff = x - y
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean_diff": round(float(diff.mean()), 3),
        "ci95_low": round(float(lo), 3),
        "ci95_high": round(float(hi), 3),
        "excludes_zero": bool(lo > 0 or hi < 0),
        "wins": int((diff > 1e-9).sum()),
        "ties": int((np.abs(diff) <= 1e-9).sum()),
        "losses": int((diff < -1e-9).sum()),
    }


def main() -> None:
    per_model = {k: score_per_doc(load_records(p)) for k, p in FILES.items()}
    n = len(per_model["A"])
    assert all(len(v) == n for v in per_model.values())

    # 1. Subgroup breakdown (clean_qubee vs asr_style)
    subgroups: dict[str, dict[str, Any]] = {}
    for style in ("all", "clean_qubee", "asr_style"):
        subgroups[style] = {}
        for m, docs in per_model.items():
            sub = docs if style == "all" else [d for d in docs if d["input_style"] == style]
            tot_e = sum(d["n_ents"] for d in sub)
            tot_u = sum(d["n_unsup"] for d in sub)
            subgroups[style][m] = {
                "n": len(sub),
                "rouge1": round(float(np.mean([d["r1"] for d in sub])), 2),
                "rouge2": round(float(np.mean([d["r2"] for d in sub])), 2),
                "rougeL": round(float(np.mean([d["rl"] for d in sub])), 2),
                "ent_prec_pct": round(100.0 * (tot_e - tot_u) / max(1, tot_e), 2),
                "unsup_total": tot_u,
                "pct_unsup_docs": round(100.0 * float(np.mean([d["has_unsup"] for d in sub])), 2),
                "prior_hits": sum(d["n_priors"] for d in sub),
                "pct_prior_docs": round(100.0 * float(np.mean([d["has_prior"] for d in sub])), 2),
            }

    # 2. Paired bootstrap comparisons
    pairs = [
        ("B", "A"),
        ("C-Ep2", "A"),
        ("C-Ep6", "A"),
        ("C-Ep2", "B"),
        ("C-Ep6", "B"),
        ("C-Ep6", "C-Ep2"),
    ]
    bootstrap_results: dict[str, dict[str, Any]] = {}
    for m1, m2 in pairs:
        key = f"{m1} vs {m2}"
        d1, d2 = per_model[m1], per_model[m2]
        bootstrap_results[key] = {}
        for metric in ("r1", "rl", "n_unsup", "has_unsup", "n_priors", "has_prior"):
            x = np.array([d[metric] for d in d1], dtype=float)
            y = np.array([d[metric] for d in d2], dtype=float)
            bootstrap_results[key][metric] = paired_bootstrap_ci(x, y)

    # 3. Qualitative paired examples: where A & B hallucinated priors/entities and C-Ep2 & C-Ep6 fixed them
    fixed_examples = []
    remaining_c_priors = []
    for a, b, c2, c6 in zip(per_model["A"], per_model["B"], per_model["C-Ep2"], per_model["C-Ep6"]):
        if (a["n_priors"] > 0 or a["n_unsup"] > 0) and (b["n_priors"] > 0 or b["n_unsup"] > 0) and c2["n_priors"] == 0 and c2["n_unsup"] == 0 and c6["n_priors"] == 0 and c6["n_unsup"] == 0:
            fixed_examples.append(
                {
                    "doc_id": a["doc_id"],
                    "input_style": a["input_style"],
                    "reference": a["reference"],
                    "A": {"pred": a["prediction"], "rl": round(a["rl"], 2), "unsup": a["unsup_list"], "priors": a["prior_list"]},
                    "B": {"pred": b["prediction"], "rl": round(b["rl"], 2), "unsup": b["unsup_list"], "priors": b["prior_list"]},
                    "C-Ep2": {"pred": c2["prediction"], "rl": round(c2["rl"], 2)},
                    "C-Ep6": {"pred": c6["prediction"], "rl": round(c6["rl"], 2)},
                }
            )
        if c2["n_priors"] > 0 and c6["n_priors"] > 0:
            remaining_c_priors.append(
                {
                    "doc_id": c6["doc_id"],
                    "input_style": c6["input_style"],
                    "reference": c6["reference"],
                    "C-Ep2": {"pred": c2["prediction"], "priors": c2["prior_list"]},
                    "C-Ep6": {"pred": c6["prediction"], "priors": c6["prior_list"]},
                }
            )

    out_payload = {
        "n_docs": n,
        "subgroups": subgroups,
        "paired_bootstrap_95ci": bootstrap_results,
        "n_both_c_fixed_ab_hallucinations": len(fixed_examples),
        "sample_fixed_examples": fixed_examples[:5],
        "n_remaining_both_c_priors": len(remaining_c_priors),
        "sample_remaining_c_priors": remaining_c_priors[:3],
    }
    (OUT_DIR / "paired_analysis.json").write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== SUBGROUP BREAKDOWN (clean_qubee vs asr_style) ===")
    for style in ("all", "clean_qubee", "asr_style"):
        print(f"\n[{style}]")
        for m, s in subgroups[style].items():
            print(f"  {m:6s}: R1={s['rouge1']:5.2f} RL={s['rougeL']:5.2f} | EntP={s['ent_prec_pct']:5.2f}% Unsup={s['unsup_total']:2d}({s['pct_unsup_docs']:4.1f}%) | Priors={s['prior_hits']:3d}({s['pct_prior_docs']:4.1f}%)")

    print("\n=== PAIRED BOOTSTRAP 95% CIs (2,000 resamples) ===")
    for pair, res in bootstrap_results.items():
        rl = res["rl"]
        up = res["n_unsup"]
        pr = res["n_priors"]
        print(
            f"  {pair:14s}: ΔRL={rl['mean_diff']:+6.2f} [{rl['ci95_low']:+6.2f}, {rl['ci95_high']:+6.2f}] {'*' if rl['excludes_zero'] else ' '} | "
            f"ΔUnsup/doc={up['mean_diff']:+5.3f} [{up['ci95_low']:+5.3f}, {up['ci95_high']:+5.3f}] {'*' if up['excludes_zero'] else ' '} | "
            f"ΔPriors/doc={pr['mean_diff']:+5.3f} [{pr['ci95_low']:+5.3f}, {pr['ci95_high']:+5.3f}] {'*' if pr['excludes_zero'] else ' '}"
        )

    print(f"\nDocs where A & B both hallucinated and BOTH C-Ep2 & C-Ep6 had 0 hallucinations: {len(fixed_examples)}")
    for ex in fixed_examples[:2]:
        print(f"\n  [{ex['doc_id']} | {ex['input_style']}]")
        print(f"    REF  : {ex['reference']}")
        print(f"    A    : {ex['A']['pred']} (priors={ex['A']['priors']}, unsup={ex['A']['unsup']})")
        print(f"    B    : {ex['B']['pred']} (priors={ex['B']['priors']}, unsup={ex['B']['unsup']})")
        print(f"    C-Ep2: {ex['C-Ep2']['pred']} (RL={ex['C-Ep2']['rl']})")
        print(f"    C-Ep6: {ex['C-Ep6']['pred']} (RL={ex['C-Ep6']['rl']})")


if __name__ == "__main__":
    main()
