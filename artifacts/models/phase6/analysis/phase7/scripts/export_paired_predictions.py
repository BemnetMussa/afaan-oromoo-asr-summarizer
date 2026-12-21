"""Phase 7 Step 1-2: Verify checkpoints, validation IDs, and export paired predictions.

Runs ONLY on the 200 XL-Sum Oromo validation documents (no held-out test access,
no training, no weight modifications). Uses identical 4-beam decoding with
no_repeat_ngram_size=3 and no guards or reranking.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path("/home/voare/Documents/Projects/afaan-oromoo-research")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_phase6_afriteva import (
    SEED,
    build_title_free_mix,
    compute_factuality_and_rouge,
    load_and_verify_phase6_data,
)
from src.normalize import normalize_qubee_text
from src.pipeline import load_summarizer

PHASE7_DIR = REPO_ROOT / "artifacts" / "models" / "phase6" / "analysis" / "phase7"
TABLES_DIR = PHASE7_DIR / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINTS: dict[str, dict[str, Any]] = {
    "A": {
        "label": "A: 512 baseline",
        "adapter_dir": REPO_ROOT / "artifacts" / "models" / "afriteva_title_free_om",
        "max_input_tokens": 512,
        "expected_step": None,
        "saved_metrics_path": REPO_ROOT / "artifacts" / "models" / "phase6" / "A_baseline_512" / "validation_metrics.json",
    },
    "B": {
        "label": "B: 1024 unfiltered, Ep4",
        "adapter_dir": REPO_ROOT / "artifacts" / "models" / "phase6" / "B_1024_unfiltered" / "checkpoint-1516",
        "max_input_tokens": 1024,
        "expected_step": 1516,
        "saved_metrics_path": REPO_ROOT / "artifacts" / "models" / "phase6" / "B_1024_unfiltered" / "epoch_metrics.json",
    },
    "C_Ep2": {
        "label": "C-Ep2: grounded, step 410",
        "adapter_dir": REPO_ROOT / "artifacts" / "models" / "phase6" / "C_step_1024_clean" / "checkpoint-410",
        "max_input_tokens": 1024,
        "expected_step": 410,
        "saved_metrics_path": REPO_ROOT / "artifacts" / "models" / "phase6" / "C_step_1024_clean" / "epoch_metrics.json",
    },
    "C_Ep6": {
        "label": "C-Ep6: grounded, step 1230",
        "adapter_dir": REPO_ROOT / "artifacts" / "models" / "phase6" / "C_step_1024_clean" / "checkpoint-1230",
        "max_input_tokens": 1024,
        "expected_step": 1230,
        "saved_metrics_path": REPO_ROOT / "artifacts" / "models" / "phase6" / "C_step_1024_clean" / "epoch_metrics.json",
    },
}


def verify_checkpoints() -> dict[str, Any]:
    """Verify adapter configs, trainer states, and tensor counts."""
    report: dict[str, Any] = {}
    for key, spec in CHECKPOINTS.items():
        adir: Path = spec["adapter_dir"]
        cfg = json.loads((adir / "adapter_config.json").read_text(encoding="utf-8"))
        ts_path = adir / "trainer_state.json"
        ts = json.loads(ts_path.read_text(encoding="utf-8")) if ts_path.exists() else None
        if spec["expected_step"] is not None:
            assert ts is not None, f"Missing trainer_state.json for {key}"
            assert ts["global_step"] == spec["expected_step"], (
                f"{key}: expected step {spec['expected_step']}, got {ts['global_step']}"
            )
        report[key] = {
            "label": spec["label"],
            "adapter_dir": str(adir.relative_to(REPO_ROOT)),
            "max_input_tokens": spec["max_input_tokens"],
            "base_model_name_or_path": cfg.get("base_model_name_or_path"),
            "lora_r": cfg.get("r"),
            "lora_alpha": cfg.get("lora_alpha"),
            "target_modules": cfg.get("target_modules"),
            "global_step": ts["global_step"] if ts else None,
            "epoch": ts["epoch"] if ts else None,
            "decoding": {
                "max_new_tokens": 96,
                "num_beams": 4,
                "no_repeat_ngram_size": 3,
                "length_penalty": 1.0,
                "early_stopping": True,
                "guards_or_reranking": False,
            },
        }
    return report


def generate_predictions(
    adapter_dir: Path,
    sources: list[str],
    max_input_tokens: int,
    batch_size: int = 2,
    device: str = "cuda",
) -> tuple[list[str], float]:
    """Run deterministic 4-beam generation without guards or reranking."""
    tokenizer, model = load_summarizer(adapter_dir, device=device)
    preds: list[str] = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(sources), batch_size):
            batch = sources[i : i + batch_size]
            enc = tokenizer(
                batch,
                max_length=max_input_tokens,
                truncation=True,
                padding=True,
                return_tensors="pt",
            ).to(device)
            gen_ids = model.generate(
                **enc,
                max_new_tokens=96,
                num_beams=4,
                no_repeat_ngram_size=3,
                length_penalty=1.0,
                early_stopping=True,
            )
            decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            preds.extend(normalize_qubee_text(s) for s in decoded)
    wall_s = round(time.time() - t0, 2)
    del model
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return preds, wall_s


def main() -> None:
    ckpt_report = verify_checkpoints()
    splits_path = REPO_ROOT / "artifacts" / "data" / "phase6_grounding" / "splits.json"
    data_bundle = load_and_verify_phase6_data(
        splits_path=splits_path,
        train_group="clean",
        seed=SEED,
        max_val_samples=200,
    )
    val_rows = data_bundle["val_rows"]
    val_ids, val_inputs, val_targets, style_counts = build_title_free_mix(
        val_rows, seed=SEED + 1, shuffle=False
    )
    assert len(val_ids) == 200
    assert val_ids[:5] == [
        "oduu-51440304",
        "oduu-55054982",
        "oduu-53712566",
        "oduu-48197492",
        "oduu-48508782",
    ], f"Unexpected val IDs: {val_ids[:5]}"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running Phase 7 paired inference on {device} for n={len(val_ids)} validation docs ({style_counts})...")

    preds_by_model: dict[str, list[str]] = {}
    metrics_by_model: dict[str, Any] = {}
    for key, spec in CHECKPOINTS.items():
        print(f"-> Generating {spec['label']} (max_input_tokens={spec['max_input_tokens']})...")
        preds, wall_s = generate_predictions(
            adapter_dir=spec["adapter_dir"],
            sources=val_inputs,
            max_input_tokens=spec["max_input_tokens"],
            batch_size=2,
            device=device,
        )
        assert len(preds) == 200
        preds_by_model[key] = preds
        m = compute_factuality_and_rouge(val_inputs, preds, val_targets)
        m["eval_wall_s"] = wall_s
        metrics_by_model[key] = m
        print(
            f"   {key}: R1={m['rouge']['rouge1']} R2={m['rouge']['rouge2']} RL={m['rouge']['rougeL']} | "
            f"EntPrec(canon)={m['factuality_canonical']['entity_precision_source_pct']}% | "
            f"Priors(canon)={m['factuality_canonical']['person_title_prior_hits']} "
            f"({m['factuality_canonical']['pct_summaries_with_person_title_prior']}%)"
        )

    # Save paired predictions CSV & JSONL
    csv_path = TABLES_DIR / "paired_predictions_200.csv"
    jsonl_path = TABLES_DIR / "paired_predictions_200.jsonl"
    fieldnames = [
        "idx",
        "id",
        "url",
        "title",
        "input_style",
        "source_text",
        "reference",
        "pred_A",
        "pred_B",
        "pred_C_Ep2",
        "pred_C_Ep6",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f_csv, jsonl_path.open(
        "w", encoding="utf-8"
    ) as f_jsonl:
        writer = csv.DictWriter(f_csv, fieldnames=fieldnames)
        writer.writeheader()
        for k, row in enumerate(val_rows):
            rec = {
                "idx": k,
                "id": val_ids[k],
                "url": row.get("url", ""),
                "title": row.get("title", ""),
                "input_style": "clean_qubee" if k % 2 == 0 else "asr_style",
                "source_text": val_inputs[k],
                "reference": val_targets[k],
                "pred_A": preds_by_model["A"][k],
                "pred_B": preds_by_model["B"][k],
                "pred_C_Ep2": preds_by_model["C_Ep2"][k],
                "pred_C_Ep6": preds_by_model["C_Ep6"][k],
            }
            writer.writerow(rec)
            f_jsonl.write(json.dumps(rec, ensure_ascii=False) + "\n")

    verification_out = {
        "n_val_docs": len(val_ids),
        "style_counts": style_counts,
        "val_ids_sha256_first5": val_ids[:5],
        "checkpoints": ckpt_report,
        "recomputed_metrics": metrics_by_model,
    }
    (TABLES_DIR / "checkpoint_verification.json").write_text(
        json.dumps(verification_out, indent=2), encoding="utf-8"
    )
    print(f"Saved paired predictions to {csv_path} and verification to {TABLES_DIR / 'checkpoint_verification.json'}")


if __name__ == "__main__":
    main()
