"""Phase 6 Training & Validation-Only Selection for Grounding-Aware AfriTeVa V2 Base (1024 Tokens).

Supports Conditions:
- A_baseline_512:      Existing artifacts/models/afriteva_title_free_om (validation eval only, untouched)
- B_1024_unfiltered:   1024-token LoRA on 6,062 leak-free XL-Sum Oromo train examples (4 epochs, ~1,516 steps)
- C_4ep_1024_clean:    1024-token LoRA on 3,275 balanced-clean examples (4 epochs, ~820 steps)
- C_step_1024_clean:   1024-token LoRA on 3,275 balanced-clean examples (1,516 steps, step-matched to B)

Strict safeguards:
- 925 ambiguous & 1,862 excluded examples are excluded from C-4ep and C-step.
- Held-out XL-Sum test set (n=757) is NEVER touched during training or checkpoint selection.
- Every epoch checkpoint is saved; ROUGE and factuality metrics are logged separately on validation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Pin to single T4 GPU unless caller explicitly overrides CUDA_VISIBLE_DEVICES
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

from src.normalize import normalize_qubee_asr, normalize_qubee_text
from src.summary_metrics import (
    entity_precision_source,
    person_title_hallucination_rate,
    repeat_3gram_pct,
    ungrounded_person_title_priors,
    unsupported_entities,
)

SEED = 42
MODEL_ID = "castorini/afriteva_v2_base"
DEFAULT_SPLITS_PATH = Path("artifacts/data/phase6_grounding/splits.json")
DEFAULT_BASELINE_A_DIR = Path("artifacts/models/afriteva_title_free_om")
DEFAULT_OUTPUT_ROOT = Path("artifacts/models/phase6")

LORA_CONFIG_DICT = {
    "r": 16,
    "lora_alpha": 32,
    "target_modules": ["q", "k", "v", "o"],
    "lora_dropout": 0.05,
    "bias": "none",
}

PHASE6_CONDITIONS: dict[str, dict[str, Any]] = {
    "B_1024_unfiltered": {
        "max_input_tokens": 1024,
        "train_group": "all_dedup",
        "num_train_epochs": 4,
        "max_steps": -1,
        "description": "1024-token LoRA on 6,062 unfiltered leak-free train examples (4 epochs, ~1,516 steps)",
    },
    "C_4ep_1024_clean": {
        "max_input_tokens": 1024,
        "train_group": "clean",
        "num_train_epochs": 4,
        "max_steps": -1,
        "description": "1024-token LoRA on 3,275 clean grounded examples (4-epoch control, ~820 steps)",
    },
    "C_step_1024_clean": {
        "max_input_tokens": 1024,
        "train_group": "clean",
        "num_train_epochs": 8,
        "max_steps": 1516,
        "description": "1024-token LoRA on 3,275 clean grounded examples (step-matched 1,516 steps, ~7.4 epochs)",
    },
}


def set_all_seeds(seed: int = SEED) -> None:
    import torch
    from transformers import set_seed

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    set_seed(seed)


def load_xlsum_oromo_splits() -> dict[str, list[dict[str, Any]]]:
    """Load XL-Sum Oromo train & validation splits (test split is only inspected for ID/text leakage check)."""
    from datasets import load_dataset

    ds = load_dataset("csebuetnlp/xlsum", "oromo", trust_remote_code=True)
    return {
        "train": [dict(r) for r in ds["train"]],
        "validation": [dict(r) for r in ds["validation"]],
        "test_meta": [{"id": r["id"], "url": r["url"], "text": r["text"]} for r in ds["test"]],
    }


def load_and_verify_phase6_data(
    splits_path: Path,
    train_group: str,
    seed: int = SEED,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
) -> dict[str, Any]:
    """Deterministically load and verify train/validation splits using splits.json."""
    manifest = json.loads(splits_path.read_text(encoding="utf-8"))
    clean_ids = set(manifest["groups"]["clean"])
    ambiguous_ids = set(manifest["groups"]["ambiguous"])
    excluded_ids = set(manifest["groups"]["excluded"])

    assert len(clean_ids) == 3275, f"Expected 3275 clean IDs, got {len(clean_ids)}"
    assert len(ambiguous_ids) == 925, f"Expected 925 ambiguous IDs, got {len(ambiguous_ids)}"
    assert len(excluded_ids) == 1862, f"Expected 1862 excluded IDs, got {len(excluded_ids)}"
    assert not (clean_ids & ambiguous_ids)
    assert not (clean_ids & excluded_ids)
    assert not (ambiguous_ids & excluded_ids)

    raw = load_xlsum_oromo_splits()
    val_rows = raw["validation"]
    test_meta = raw["test_meta"]

    val_ids = {r["id"] for r in val_rows}
    test_ids = {r["id"] for r in test_meta}
    val_urls = {r["url"] for r in val_rows}
    test_urls = {r["url"] for r in test_meta}
    val_texts = {r["text"].strip() for r in val_rows}
    test_texts = {r["text"].strip() for r in test_meta}

    if train_group == "clean":
        allowed_ids = clean_ids
    elif train_group == "all_dedup":
        allowed_ids = clean_ids | ambiguous_ids | excluded_ids
    else:
        raise ValueError(f"Unsupported train_group: {train_group}")

    # Deterministic order: sort by XL-Sum ID before shuffling with fixed seed
    by_id = {r["id"]: r for r in raw["train"]}
    selected_train = [by_id[eid] for eid in sorted(allowed_ids)]

    # Verify zero leakage against validation and untouched test set
    sel_ids = {r["id"] for r in selected_train}
    sel_urls = {r["url"] for r in selected_train}
    sel_texts = {r["text"].strip() for r in selected_train}
    assert len(sel_ids & val_ids) == 0, "Train/validation ID overlap!"
    assert len(sel_ids & test_ids) == 0, "Train/test ID overlap!"
    assert len(sel_urls & val_urls) == 0, "Train/validation URL overlap!"
    assert len(sel_urls & test_urls) == 0, "Train/test URL overlap!"
    assert len(sel_texts & val_texts) == 0, "Train/validation text overlap!"
    assert len(sel_texts & test_texts) == 0, "Train/test text overlap!"
    if train_group == "clean":
        assert len(sel_ids & ambiguous_ids) == 0, "Ambiguous IDs leaked into clean!"
        assert len(sel_ids & excluded_ids) == 0, "Excluded IDs leaked into clean!"

    if max_train_samples is not None:
        selected_train = selected_train[:max_train_samples]
    if max_val_samples is not None:
        val_rows = val_rows[:max_val_samples]

    return {
        "train_rows": selected_train,
        "val_rows": val_rows,
        "leakage_verified": True,
        "counts": {
            "train_selected": len(selected_train),
            "validation": len(val_rows),
            "test_untouched": len(test_meta),
            "ambiguous_excluded": len(ambiguous_ids) if train_group == "clean" else 0,
        },
        "seed": seed,
    }


def build_title_free_mix(
    rows: list[dict[str, Any]],
    seed: int,
    shuffle: bool,
) -> tuple[list[str], list[str], list[str], dict[str, int]]:
    """Build deterministic 50% clean Qubee + 50% ASR-style title-free inputs."""
    rng = random.Random(seed)
    indices = list(range(len(rows)))
    if shuffle:
        rng.shuffle(indices)

    ids, inputs, targets = [], [], []
    counts: Counter[str] = Counter()
    for k, idx in enumerate(indices):
        row = rows[idx]
        ids.append(row["id"])
        if k % 2 == 0:
            inputs.append(normalize_qubee_text(row["text"]))
            counts["clean_qubee"] += 1
        else:
            inputs.append(normalize_qubee_asr(row["text"]))
            counts["asr_style"] += 1
        targets.append(normalize_qubee_text(row["summary"]))
    return ids, inputs, targets, dict(counts)


def compute_factuality_and_rouge(
    sources: list[str],
    preds: list[str],
    refs: list[str],
) -> dict[str, Any]:
    """Compute ROUGE-1/2/L and factuality metrics separately (original & canonical_equiv=True)."""
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    r1, r2, rl = [], [], []
    for pred, ref in zip(preds, refs):
        scores = scorer.score(ref, pred)
        r1.append(scores["rouge1"].fmeasure * 100.0)
        r2.append(scores["rouge2"].fmeasure * 100.0)
        rl.append(scores["rougeL"].fmeasure * 100.0)

    def _faithfulness_block(canonical: bool) -> dict[str, Any]:
        ep = entity_precision_source(sources, preds, canonical_equiv=canonical)
        prior = person_title_hallucination_rate(sources, preds, canonical_equiv=canonical)
        docs_with_unsup = sum(
            1 for src, pred in zip(sources, preds) if unsupported_entities(src, pred, canonical_equiv=canonical)[1]
        )
        docs_with_prior = sum(
            1 for src, pred in zip(sources, preds) if ungrounded_person_title_priors(src, pred, canonical_equiv=canonical)
        )
        n = max(1, len(preds))
        return {
            "entity_precision_source_pct": ep["entity_precision_source_pct"],
            "entities_total": ep["entities_total"],
            "entities_unsupported": ep["entities_unsupported"],
            "pct_summaries_with_unsupported_entity": round(100.0 * docs_with_unsup / n, 2),
            "person_title_prior_hits": prior["person_title_prior_hits"],
            "pct_summaries_with_person_title_prior": round(100.0 * docs_with_prior / n, 2),
        }

    mean_words = round(sum(len(p.split()) for p in preds) / max(1, len(preds)), 2)
    return {
        "n_docs": len(preds),
        "rouge": {
            "rouge1": round(float(np.mean(r1)), 2),
            "rouge2": round(float(np.mean(r2)), 2),
            "rougeL": round(float(np.mean(rl)), 2),
        },
        "fluency": {
            "repeat_3gram_pct": repeat_3gram_pct(preds),
            "mean_words": mean_words,
        },
        "factuality_original": _faithfulness_block(canonical=False),
        "factuality_canonical": _faithfulness_block(canonical=True),
    }


def evaluate_model_on_validation(
    model: Any,
    tokenizer: Any,
    val_sources: list[str],
    val_refs: list[str],
    max_input_tokens: int,
    batch_size: int = 8,
    device: str = "cuda",
) -> dict[str, Any]:
    """Run deterministic 4-beam generation on validation sources and report ROUGE + factuality separately."""
    import torch

    was_training = model.training
    model.eval()
    preds: list[str] = []
    t0 = time.time()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    with torch.no_grad():
        for i in range(0, len(val_sources), batch_size):
            batch = val_sources[i : i + batch_size]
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

    eval_wall_s = round(time.time() - t0, 2)
    peak_gpu_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if device == "cuda" and torch.cuda.is_available()
        else 0.0
    )
    metrics = compute_factuality_and_rouge(val_sources, preds, val_refs)
    metrics["eval_wall_s"] = eval_wall_s
    metrics["peak_gpu_mb"] = peak_gpu_mb
    if was_training:
        model.train()
    return metrics


def run_training(args: argparse.Namespace) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        TrainerCallback,
    )

    cfg = PHASE6_CONDITIONS[args.condition]
    max_input_tokens = cfg["max_input_tokens"]
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 1
    if torch.cuda.is_available():
        assert n_gpu == 1, f"Expected single GPU (CUDA_VISIBLE_DEVICES=0), got n_gpu={n_gpu}"
    eff_bs = args.batch_size * max(1, n_gpu) * args.grad_accum
    assert eff_bs == 16, f"Expected effective batch size 16, got {eff_bs}"

    max_train = 64 if args.smoke_test else args.max_train_samples
    max_val = 32 if args.smoke_test else args.max_val_samples
    data_bundle = load_and_verify_phase6_data(
        splits_path=args.splits_path,
        train_group=cfg["train_group"],
        seed=SEED,
        max_train_samples=max_train,
        max_val_samples=max_val,
    )

    train_ids, train_inputs, train_targets, train_style_counts = build_title_free_mix(
        data_bundle["train_rows"], seed=SEED, shuffle=True
    )
    val_ids, val_inputs, val_targets, val_style_counts = build_title_free_mix(
        data_bundle["val_rows"], seed=SEED + 1, shuffle=False
    )

    steps_per_epoch = math.ceil(len(train_inputs) / eff_bs)
    num_epochs = 1 if args.smoke_test else cfg["num_train_epochs"]
    max_steps = -1 if args.smoke_test else cfg["max_steps"]
    planned_steps = (steps_per_epoch * num_epochs) if max_steps <= 0 else max_steps
    warmup_steps = 50

    out_dir = (
        args.output_root / "smoke_test" / args.condition
        if args.smoke_test
        else args.output_root / args.condition
    )

    plan_summary = {
        "condition": args.condition,
        "smoke_test": args.smoke_test,
        "model_id": MODEL_ID,
        "max_input_tokens": max_input_tokens,
        "train_group": cfg["train_group"],
        "counts": data_bundle["counts"],
        "train_style_counts": train_style_counts,
        "val_style_counts": val_style_counts,
        "first_5_train_ids": train_ids[:5],
        "first_5_val_ids": val_ids[:5],
        "n_gpu": n_gpu,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "effective_batch_size": eff_bs,
        "steps_per_epoch": steps_per_epoch,
        "num_train_epochs": num_epochs,
        "max_steps": max_steps,
        "planned_optimizer_steps": planned_steps,
        "scheduler_total_steps": planned_steps,
        "warmup_steps": warmup_steps,
        "lora_config": LORA_CONFIG_DICT,
        "output_dir": str(out_dir),
        "test_set_untouched": True,
    }
    print(json.dumps(plan_summary, indent=2))
    if args.dry_run:
        return

    set_all_seeds(SEED)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_config.json").write_text(json.dumps(plan_summary, indent=2), encoding="utf-8")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora_config = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, **LORA_CONFIG_DICT)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    def _tokenize(inputs: list[str], targets: list[str]) -> Dataset:
        enc = tokenizer(inputs, max_length=max_input_tokens, truncation=True)
        lab = tokenizer(text_target=targets, max_length=128, truncation=True)
        enc["labels"] = lab["input_ids"]
        return Dataset.from_dict(enc)

    train_ds = _tokenize(train_inputs, train_targets)
    val_ds = _tokenize(val_inputs, val_targets)

    # Validation subset for per-epoch ROUGE + factuality audit (never test!)
    audit_n = min(len(val_inputs), 32 if args.smoke_test else 200)
    audit_sources = val_inputs[:audit_n]
    audit_refs = val_targets[:audit_n]

    epoch_records: list[dict[str, Any]] = []
    t_train_start = time.time()

    class Phase6EpochCallback(TrainerCallback):
        def __init__(self) -> None:
            self.last_train_loss: float | None = None

        def on_log(self, cb_args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                self.last_train_loss = float(logs["loss"])
                dt = round(time.time() - t_train_start, 1)
                print(f"[{dt:6.1f}s] step={state.global_step} | train_loss={self.last_train_loss:.4f}", flush=True)

        def on_evaluate(self, cb_args, state, control, metrics=None, **kwargs):
            train_peak_mb = (
                round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
                if device == "cuda" and torch.cuda.is_available()
                else 0.0
            )
            val_report = evaluate_model_on_validation(
                model=kwargs["model"],
                tokenizer=tokenizer,
                val_sources=audit_sources,
                val_refs=audit_refs,
                max_input_tokens=max_input_tokens,
                batch_size=args.eval_batch_size,
                device=device,
            )
            eval_peak_mb = val_report.pop("peak_gpu_mb", 0.0)
            rec = {
                "epoch": round(float(state.epoch or 0.0), 2),
                "global_step": int(state.global_step),
                "train_loss": self.last_train_loss,
                "eval_loss": round(float(metrics.get("eval_loss", 0.0)), 4) if metrics else None,
                "train_wall_s": round(time.time() - t_train_start, 1),
                "train_peak_gpu_mb": train_peak_mb,
                "eval_peak_gpu_mb": eval_peak_mb,
                "peak_gpu_mb": max(train_peak_mb, eval_peak_mb),
                **val_report,
            }
            if device == "cuda" and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            epoch_records.append(rec)
            (out_dir / "epoch_metrics.json").write_text(json.dumps(epoch_records, indent=2), encoding="utf-8")
            print(
                f"[Epoch {rec['epoch']} | step {rec['global_step']}] "
                f"R1={rec['rouge']['rouge1']} R2={rec['rouge']['rouge2']} RL={rec['rouge']['rougeL']} | "
                f"EntPrec(canon)={rec['factuality_canonical']['entity_precision_source_pct']}% "
                f"PriorHits(canon)={rec['factuality_canonical']['person_title_prior_hits']} | "
                f"PeakGPU={rec['peak_gpu_mb']}MB",
                flush=True,
            )

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=5e-4,
        warmup_steps=50,
        num_train_epochs=num_epochs,
        max_steps=max_steps,
        fp16=False,  # T5/AfriTeVa overflows in fp16 on T4
        gradient_checkpointing=True,
        seed=SEED,
        data_seed=SEED,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=None,  # Keep every epoch checkpoint for validation-only selection
        load_best_model_at_end=False,  # Never auto-select by ROUGE-L alone
        logging_steps=1 if args.smoke_test else 50,
        disable_tqdm=True,
        report_to=["tensorboard"],
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        callbacks=[Phase6EpochCallback()],
    )

    trainer.train()
    total_wall_s = round(time.time() - t_train_start, 1)
    print(f"Finished {args.condition} in {total_wall_s}s. All epoch checkpoints saved under {out_dir}.")

    ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    assert ckpts, f"No epoch checkpoints saved under {out_dir}"
    latest_ckpt = ckpts[-1]
    if args.smoke_test:
        from peft import PeftModel

        reloaded_base = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
        reloaded_model = PeftModel.from_pretrained(reloaded_base, str(latest_ckpt)).to(device)
        reloaded_model.eval()
        sample_enc = tokenizer(
            val_inputs[:1], max_length=max_input_tokens, truncation=True, return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            sample_out = reloaded_model.generate(**sample_enc, max_new_tokens=32, num_beams=2)
        reloaded_text = normalize_qubee_text(tokenizer.decode(sample_out[0], skip_special_tokens=True))
        print(f"Checkpoint reload verified ({latest_ckpt.name}): {reloaded_text!r}")

    if epoch_records:
        csv_path = out_dir / "epoch_metrics.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "epoch",
                    "global_step",
                    "train_loss",
                    "eval_loss",
                    "rouge1",
                    "rouge2",
                    "rougeL",
                    "ent_prec_orig",
                    "unsup_orig",
                    "prior_hits_orig",
                    "ent_prec_canon",
                    "unsup_canon",
                    "prior_hits_canon",
                    "repeat_3gram_pct",
                    "mean_words",
                    "peak_gpu_mb",
                    "train_wall_s",
                ]
            )
            for r in epoch_records:
                writer.writerow(
                    [
                        r["epoch"],
                        r["global_step"],
                        r["train_loss"],
                        r["eval_loss"],
                        r["rouge"]["rouge1"],
                        r["rouge"]["rouge2"],
                        r["rouge"]["rougeL"],
                        r["factuality_original"]["entity_precision_source_pct"],
                        r["factuality_original"]["entities_unsupported"],
                        r["factuality_original"]["person_title_prior_hits"],
                        r["factuality_canonical"]["entity_precision_source_pct"],
                        r["factuality_canonical"]["entities_unsupported"],
                        r["factuality_canonical"]["person_title_prior_hits"],
                        r["fluency"]["repeat_3gram_pct"],
                        r["fluency"]["mean_words"],
                        r["peak_gpu_mb"],
                        r["train_wall_s"],
                    ]
                )


def run_eval_baseline_a(args: argparse.Namespace) -> None:
    """Evaluate existing Condition A (512-token baseline) on validation only without modifying it."""
    import torch
    from src.pipeline import load_summarizer

    data_bundle = load_and_verify_phase6_data(
        splits_path=args.splits_path,
        train_group="clean",
        seed=SEED,
        max_val_samples=args.max_val_samples or 200,
    )
    _, val_inputs, val_targets, _ = build_title_free_mix(data_bundle["val_rows"], seed=SEED + 1, shuffle=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer, model = load_summarizer(args.baseline_a_dir, device=device)
    report = evaluate_model_on_validation(
        model=model,
        tokenizer=tokenizer,
        val_sources=val_inputs,
        val_refs=val_targets,
        max_input_tokens=512,
        batch_size=args.eval_batch_size,
        device=device,
    )
    out_dir = args.output_root / "A_baseline_512"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "validation_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Condition A (512 baseline) validation report:", json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6 Grounding-Aware AfriTeVa V2 Base Training")
    parser.add_argument(
        "--condition",
        choices=list(PHASE6_CONDITIONS.keys()),
        default="C_4ep_1024_clean",
        help="Experiment condition to run.",
    )
    parser.add_argument("--splits-path", type=Path, default=DEFAULT_SPLITS_PATH)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--baseline-a-dir", type=Path, default=DEFAULT_BASELINE_A_DIR)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--smoke-test", action="store_true", help="64-example 1-epoch preflight smoke test.")
    parser.add_argument("--dry-run", action="store_true", help="Verify splits, leakage, and config without training.")
    parser.add_argument("--eval-baseline-a", action="store_true", help="Evaluate existing Condition A on validation.")
    args = parser.parse_args()

    if args.eval_baseline_a:
        run_eval_baseline_a(args)
    else:
        run_training(args)


if __name__ == "__main__":
    main()
