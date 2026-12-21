"""Phase 8 — Final Held-Out Test Set Evaluation (XL-Sum Oromo test, n = 757).

Evaluates A (512 baseline), B (1024 unfiltered Ep4), C-Ep2 (ckpt-410), and C-Ep6 (ckpt-1230)
once on the previously untouched XL-Sum Oromo test split (50% clean Qubee + 50% ASR-style,
seed=44, shuffle=False) with identical standard 4-beam decoding.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analyze_phase7_paired import paired_bootstrap_ci, score_per_doc
from scripts.export_phase7_validation import GEN_SETTINGS, MODELS, generate_predictions, verify_checkpoint
from scripts.train_phase6_afriteva import SEED, build_title_free_mix, compute_factuality_and_rouge

OUT_DIR = Path("artifacts/models/phase6/analysis/phase8_test")


def load_phase8_test_split() -> tuple[list[str], list[str], list[str], list[str]]:
    ds = load_dataset("csebuetnlp/xlsum", "oromo", split="test", trust_remote_code=True)
    test_rows = [dict(r) for r in ds]
    ids, sources, refs, style_counts = build_title_free_mix(test_rows, seed=SEED + 2, shuffle=False)
    styles = ["clean_qubee" if k % 2 == 0 else "asr_style" for k in range(len(ids))]
    assert len(ids) == 757
    assert len(set(ids)) == 757
    return ids, sources, refs, styles


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8 Final Held-Out Test Evaluation")
    parser.add_argument("--ckpt-root", type=Path, default=Path("artifacts/models/phase6"))
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for spec in MODELS:
        if spec["model_key"] != "A":
            spec["checkpoint_path"] = args.ckpt_root / spec["checkpoint_id"]

    verified = [verify_checkpoint(spec) for spec in MODELS]
    ids, sources, refs, styles = load_phase8_test_split()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = args.batch_size if device == "cuda" else 8

    all_rows: dict[str, list[dict[str, Any]]] = {}
    summary_rows: list[dict[str, Any]] = []

    for spec, vinfo in zip(MODELS, verified):
        jsonl_path = out_dir / f"{spec['out_stem']}.jsonl"
        if jsonl_path.exists():
            with jsonl_path.open(encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
            assert len(rows) == 757
            preds = [r["prediction"] for r in rows]
            wall_s, peak_mb = 0.0, 0.0
        else:
            preds, wall_s, peak_mb = generate_predictions(
                ckpt_dir=spec["checkpoint_path"],
                sources=sources,
                max_input_tokens=spec["max_input_tokens"],
                batch_size=batch_size,
                device=device,
            )
            rows = [
                {
                    "doc_index": idx,
                    "doc_id": doc_id,
                    "input_style": style,
                    "model_key": spec["model_key"],
                    "checkpoint_id": spec["checkpoint_id"],
                    "max_input_tokens": spec["max_input_tokens"],
                    "source": src,
                    "reference": ref,
                    "prediction": pred,
                }
                for idx, (doc_id, style, src, ref, pred) in enumerate(zip(ids, styles, sources, refs, preds))
            ]
            with jsonl_path.open("w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

        all_rows[spec["model_key"]] = rows
        m = compute_factuality_and_rouge(sources, preds, refs)
        summary_rows.append(
            {
                **vinfo,
                "eval_wall_s": wall_s,
                "peak_gpu_mb": peak_mb,
                **m,
            }
        )
        print(
            f"[{spec['model_key']}] R1={m['rouge']['rouge1']} R2={m['rouge']['rouge2']} RL={m['rouge']['rougeL']} | "
            f"EntP(c)={m['factuality_canonical']['entity_precision_source_pct']}% "
            f"Unsup(c)={m['factuality_canonical']['entities_unsupported']}({m['factuality_canonical']['pct_summaries_with_unsupported_entity']}%) "
            f"Priors(c)={m['factuality_canonical']['person_title_prior_hits']}({m['factuality_canonical']['pct_summaries_with_person_title_prior']}%)",
            flush=True,
        )

    # Paired bootstrap & subgroup breakdown
    per_model = {k: score_per_doc(v) for k, v in all_rows.items()}
    subgroups: dict[str, dict[str, Any]] = {}
    for style in ("all", "clean_qubee", "asr_style"):
        subgroups[style] = {}
        for k, docs in per_model.items():
            sub = docs if style == "all" else [d for d in docs if d["input_style"] == style]
            tot_e = sum(d["n_ents"] for d in sub)
            tot_u = sum(d["n_unsup"] for d in sub)
            subgroups[style][k] = {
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

    pairs = [("B", "A"), ("C-Ep2", "A"), ("C-Ep6", "A"), ("C-Ep2", "B"), ("C-Ep6", "B"), ("C-Ep6", "C-Ep2")]
    boot: dict[str, dict[str, Any]] = {}
    for m1, m2 in pairs:
        boot[f"{m1} vs {m2}"] = {
            metric: paired_bootstrap_ci(
                np.array([d[metric] for d in per_model[m1]], dtype=float),
                np.array([d[metric] for d in per_model[m2]], dtype=float),
            )
            for metric in ("r1", "rl", "n_unsup", "has_unsup", "n_priors", "has_prior")
        }

    results = {
        "n_docs": 757,
        "split": "test",
        "generation_settings": GEN_SETTINGS,
        "models": summary_rows,
        "subgroups": subgroups,
        "paired_bootstrap_95ci": boot,
    }
    (out_dir / "phase8_test_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Phase 8 — Final Held-Out Test Set Results (`XL-Sum` Oromo `test`, `n = 757`)",
        "",
        "| Model | R1 / R2 / RL | EntPrec (canon) | Unsup (Docs) | Prior Hits (Docs) | `rep3` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summary_rows:
        r = s["rouge"]
        fc = s["factuality_canonical"]
        md.append(
            f"| **{s['model_key']}** | `{r['rouge1']} / {r['rouge2']} / {r['rougeL']}` | "
            f"`{fc['entity_precision_source_pct']}%` | `{fc['entities_unsupported']}` (`{fc['pct_summaries_with_unsupported_entity']}%`) | "
            f"`{fc['person_title_prior_hits']}` (`{fc['pct_summaries_with_person_title_prior']}%`) | `{s['fluency']['repeat_3gram_pct']}%` |"
        )
    (out_dir / "phase8_test_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("Phase 8 held-out test evaluation complete:", out_dir)


if __name__ == "__main__":
    main()
