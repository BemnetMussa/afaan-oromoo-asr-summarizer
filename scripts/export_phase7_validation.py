"""Phase 7 — Validation Prediction Export for A, B (Ep4), C-Ep2 (ckpt-410), and C-Ep6 (ckpt-1230).

Reproduces exact Phase 6 validation inputs (200 XL-Sum Oromo validation docs, 50% clean Qubee +
50% ASR-style, seed=43, shuffle=False) and exact Phase 6 inference settings (standard 4-beam,
no_repeat_ngram_size=3, max_new_tokens=96, length_penalty=1.0, early_stopping=True; no entity
guard, no suppression, no reranking). Held-out test set is NEVER accessed.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_phase6_afriteva import (
    MODEL_ID,
    SEED,
    build_title_free_mix,
    compute_factuality_and_rouge,
)
from src.normalize import normalize_qubee_text

OUT_DIR = Path("artifacts/models/phase6/analysis/phase7/predictions")

GEN_SETTINGS = {
    "max_new_tokens": 96,
    "num_beams": 4,
    "no_repeat_ngram_size": 3,
    "length_penalty": 1.0,
    "early_stopping": True,
    "entity_guard": False,
    "source_entity_suppression": False,
    "faithfulness_rerank": False,
}

MODELS: list[dict[str, Any]] = [
    {
        "model_key": "A",
        "out_stem": "A_baseline_512",
        "checkpoint_id": "afriteva_title_free_om",
        "checkpoint_path": Path("artifacts/models/afriteva_title_free_om"),
        "max_input_tokens": 512,
        "expected_global_step": None,
        "phase6_ref_file": Path("artifacts/models/phase6/A_baseline_512/validation_metrics.json"),
        "phase6_ref_epoch": None,
    },
    {
        "model_key": "B",
        "out_stem": "B_1024_unfiltered_ep4",
        "checkpoint_id": "B_1024_unfiltered/checkpoint-1516",
        "checkpoint_path": Path("artifacts/models/phase6/B_1024_unfiltered/checkpoint-1516"),
        "max_input_tokens": 1024,
        "expected_global_step": 1516,
        "phase6_ref_file": Path("artifacts/models/phase6/B_1024_unfiltered/epoch_metrics.json"),
        "phase6_ref_epoch": 4.0,
    },
    {
        "model_key": "C-Ep2",
        "out_stem": "C_step_1024_clean_ep2",
        "checkpoint_id": "C_step_1024_clean/checkpoint-410",
        "checkpoint_path": Path("artifacts/models/phase6/C_step_1024_clean/checkpoint-410"),
        "max_input_tokens": 1024,
        "expected_global_step": 410,
        "phase6_ref_file": Path("artifacts/models/phase6/C_step_1024_clean/epoch_metrics.json"),
        "phase6_ref_epoch": 2.0,
    },
    {
        "model_key": "C-Ep6",
        "out_stem": "C_step_1024_clean_ep6",
        "checkpoint_id": "C_step_1024_clean/checkpoint-1230",
        "checkpoint_path": Path("artifacts/models/phase6/C_step_1024_clean/checkpoint-1230"),
        "max_input_tokens": 1024,
        "expected_global_step": 1230,
        "phase6_ref_file": Path("artifacts/models/phase6/C_step_1024_clean/epoch_metrics.json"),
        "phase6_ref_epoch": 6.0,
    },
]


def verify_checkpoint(spec: dict[str, Any]) -> dict[str, Any]:
    ckpt_dir: Path = spec["checkpoint_path"]
    adapter_cfg_p = ckpt_dir / "adapter_config.json"
    weights_p = ckpt_dir / "adapter_model.safetensors"
    if not adapter_cfg_p.exists() or not weights_p.exists():
        raise FileNotFoundError(f"Missing checkpoint files in {ckpt_dir}")

    adapter_cfg = json.loads(adapter_cfg_p.read_text(encoding="utf-8"))
    base_name = adapter_cfg.get("base_model_name_or_path")
    assert base_name == MODEL_ID, f"{ckpt_dir}: expected base {MODEL_ID}, got {base_name}"
    assert adapter_cfg.get("r") == 16 and adapter_cfg.get("lora_alpha") == 32

    trainer_state_p = ckpt_dir / "trainer_state.json"
    global_step = None
    if spec["expected_global_step"] is not None:
        if not trainer_state_p.exists():
            raise FileNotFoundError(f"Missing trainer_state.json in {ckpt_dir}")
        ts = json.loads(trainer_state_p.read_text(encoding="utf-8"))
        global_step = int(ts["global_step"])
        assert global_step == spec["expected_global_step"], (
            f"{ckpt_dir}: expected global_step={spec['expected_global_step']}, got {global_step}"
        )

    return {
        "model_key": spec["model_key"],
        "checkpoint_id": spec["checkpoint_id"],
        "checkpoint_path": str(ckpt_dir),
        "base_model": base_name,
        "lora_r": adapter_cfg.get("r"),
        "lora_alpha": adapter_cfg.get("lora_alpha"),
        "global_step": global_step,
        "max_input_tokens": spec["max_input_tokens"],
        "weights_bytes": weights_p.stat().st_size,
    }


def load_phase6_200_validation() -> tuple[list[str], list[str], list[str], list[str]]:
    ds = load_dataset("csebuetnlp/xlsum", "oromo", split="validation", trust_remote_code=True)
    val_rows = [dict(r) for r in ds][:200]
    ids, sources, refs, style_counts = build_title_free_mix(val_rows, seed=SEED + 1, shuffle=False)
    styles = ["clean_qubee" if k % 2 == 0 else "asr_style" for k in range(len(ids))]
    assert len(ids) == 200
    assert len(set(ids)) == 200
    assert style_counts == {"clean_qubee": 100, "asr_style": 100}
    return ids, sources, refs, styles


def generate_predictions(
    ckpt_dir: Path,
    sources: list[str],
    max_input_tokens: int,
    batch_size: int = 4,
    device: str = "cuda",
) -> tuple[list[str], float, float]:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    base = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
    model = PeftModel.from_pretrained(base, str(ckpt_dir)).to(device)
    model.eval()

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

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
                max_new_tokens=GEN_SETTINGS["max_new_tokens"],
                num_beams=GEN_SETTINGS["num_beams"],
                no_repeat_ngram_size=GEN_SETTINGS["no_repeat_ngram_size"],
                length_penalty=GEN_SETTINGS["length_penalty"],
                early_stopping=GEN_SETTINGS["early_stopping"],
            )
            decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            preds.extend(normalize_qubee_text(s) for s in decoded)

    wall_s = round(time.time() - t0, 2)
    peak_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if device == "cuda" and torch.cuda.is_available()
        else 0.0
    )
    del model, base
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return preds, wall_s, peak_mb


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7 Validation Prediction Export")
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
    ids, sources, refs, styles = load_phase6_200_validation()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = args.batch_size if device == "cuda" else 8

    exported_records: dict[str, list[dict[str, Any]]] = {}
    eval_summaries: list[dict[str, Any]] = []

    for spec, vinfo in zip(MODELS, verified):
        preds, wall_s, peak_mb = generate_predictions(
            ckpt_dir=spec["checkpoint_path"],
            sources=sources,
            max_input_tokens=spec["max_input_tokens"],
            batch_size=batch_size,
            device=device,
        )
        assert len(preds) == 200
        metrics = compute_factuality_and_rouge(sources, preds, refs)

        # Load Phase 6 reference numbers for cross-check if available locally
        if spec["phase6_ref_file"].exists():
            ref_data = json.loads(spec["phase6_ref_file"].read_text(encoding="utf-8"))
            ref_row = (
                next(r for r in ref_data if r["epoch"] == spec["phase6_ref_epoch"])
                if spec["phase6_ref_epoch"] is not None
                else ref_data
            )
            phase6_logged = {
                "rouge": ref_row["rouge"],
                "factuality_canonical": ref_row["factuality_canonical"],
                "fluency": ref_row["fluency"],
            }
        else:
            phase6_logged = None

        eval_summaries.append(
            {
                **vinfo,
                "device": device,
                "batch_size": batch_size,
                "eval_wall_s": wall_s,
                "peak_gpu_mb": peak_mb,
                "reproduced": {
                    "rouge": metrics["rouge"],
                    "factuality_canonical": metrics["factuality_canonical"],
                    "fluency": metrics["fluency"],
                },
                "phase6_logged": phase6_logged,
            }
        )

        rows: list[dict[str, Any]] = []
        for idx, (doc_id, style, src, ref, pred) in enumerate(zip(ids, styles, sources, refs, preds)):
            rows.append(
                {
                    "doc_index": idx,
                    "doc_id": doc_id,
                    "input_style": style,
                    "model_key": spec["model_key"],
                    "checkpoint_id": spec["checkpoint_id"],
                    "checkpoint_path": str(spec["checkpoint_path"]),
                    "max_input_tokens": spec["max_input_tokens"],
                    "generation_settings": json.dumps(GEN_SETTINGS, sort_keys=True),
                    "source": src,
                    "reference": ref,
                    "prediction": pred,
                }
            )
        exported_records[spec["model_key"]] = rows

        jsonl_path = out_dir / f"{spec['out_stem']}.jsonl"
        csv_path = out_dir / f"{spec['out_stem']}.csv"
        with jsonl_path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    # Cross-export alignment verification
    ref_ids = [r["doc_id"] for r in exported_records["A"]]
    ref_srcs = [r["source"] for r in exported_records["A"]]
    ref_refs = [r["reference"] for r in exported_records["A"]]
    for k, rows in exported_records.items():
        assert len(rows) == 200, f"{k}: expected 200 rows, got {len(rows)}"
        assert [r["doc_id"] for r in rows] == ref_ids, f"{k}: doc_id order mismatch!"
        assert len(set(r["doc_id"] for r in rows)) == 200, f"{k}: duplicate doc_ids!"
        assert [r["source"] for r in rows] == ref_srcs, f"{k}: source mismatch!"
        assert [r["reference"] for r in rows] == ref_refs, f"{k}: reference mismatch!"

    integrity = {
        "n_docs": 200,
        "unique_doc_ids": 200,
        "identical_order_across_all_4_models": True,
        "identical_sources_and_references": True,
        "held_out_test_set_accessed": False,
        "generation_settings": GEN_SETTINGS,
        "models": eval_summaries,
    }
    (out_dir / "integrity_report.json").write_text(json.dumps(integrity, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        "# Phase 7 — Validation Prediction Export Integrity Report",
        "",
        f"- **Documents:** `200` unique `XL-Sum` Oromo validation documents (`100` clean Qubee + `100` ASR-style, `seed=43`, `shuffle=False`).",
        f"- **Alignment:** Verified identical `doc_id` order, `source`, and `reference` across **A**, **B**, **C-Ep2**, and **C-Ep6** (`0` duplicates, `0` missing).",
        f"- **Generation settings:** `num_beams=4`, `no_repeat_ngram_size=3`, `max_new_tokens=96`, `length_penalty=1.0`, `early_stopping=True`, `entity_guard=False`, `source_entity_suppression=False`, `faithfulness_rerank=False`.",
        f"- **Device / Batch Size:** `{device}` (`batch_size={batch_size}`).",
        f"- **Held-out test set (`757`):** Untouched (`false`).",
        "",
        "## Checkpoint Verification & Metric Reproduction vs. Phase 6 Logs",
        "",
        "| Model | Checkpoint (`global_step`) | `max_input` | Reproduced R1 / R2 / RL | Phase 6 R1 / R2 / RL | Reproduced EntPrec / PriorHits | Phase 6 EntPrec / PriorHits |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in eval_summaries:
        rr = s["reproduced"]["rouge"]
        rf = s["reproduced"]["factuality_canonical"]
        if s["phase6_logged"] is not None:
            pr = s["phase6_logged"]["rouge"]
            pf = s["phase6_logged"]["factuality_canonical"]
            pr_str = f"`{pr['rouge1']} / {pr['rouge2']} / {pr['rougeL']}`"
            pf_str = f"`{pf['entity_precision_source_pct']}% / {pf['person_title_prior_hits']}`"
        else:
            pr_str = "`(check locally)`"
            pf_str = "`(check locally)`"
        md_lines.append(
            f"| **{s['model_key']}** | `{s['checkpoint_id']}` (`{s['global_step']}`) | `{s['max_input_tokens']}` | "
            f"`{rr['rouge1']} / {rr['rouge2']} / {rr['rougeL']}` | {pr_str} | "
            f"`{rf['entity_precision_source_pct']}% / {rf['person_title_prior_hits']}` | {pf_str} |"
        )
    (out_dir / "integrity_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("Phase 7 validation export complete:", out_dir)


if __name__ == "__main__":
    main()
