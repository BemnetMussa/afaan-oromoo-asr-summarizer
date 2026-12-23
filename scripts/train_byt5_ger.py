"""Train In-Domain N=5 ByT5-small Generative Error Correction (GER) with Degeneracy Guard.

Splits Sagalee dev (n=2,387) by disjoint speaker_id into ~80% dev_train / ~20% dev_val,
trains google/byt5-small in fp32 on (5-best Whisper hypotheses -> clean Qubee reference),
tunes the edit-ratio degeneracy guard on dev_val, and evaluates once on Sagalee test (n=1,178).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import jiwer
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.normalize import normalize_qubee_asr

SEED = 42
BYT5_MODEL = "google/byt5-small"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def format_ger_input(beams: list[str]) -> str:
    parts = [f"{i + 1}: {b}" for i, b in enumerate(beams[:5]) if b]
    return "correct oromo: " + " | ".join(parts)


def speaker_disjoint_split(records: list[dict[str, Any]], val_frac: float = 0.2) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    speakers = sorted({r.get("speaker_id", "") for r in records if r.get("speaker_id", "")})
    rng = random.Random(SEED)
    if len(speakers) >= 5:
        rng.shuffle(speakers)
        n_val = max(1, int(round(len(speakers) * val_frac)))
        val_spk = set(speakers[:n_val])
        tr = [r for r in records if r.get("speaker_id", "") not in val_spk]
        va = [r for r in records if r.get("speaker_id", "") in val_spk]
        if tr and va:
            return tr, va
    idx = list(range(len(records)))
    rng.shuffle(idx)
    cut = int(round(len(idx) * (1.0 - val_frac)))
    return [records[i] for i in idx[:cut]], [records[i] for i in idx[cut:]]


def filter_unrecoverable_deletions(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    kept = []
    for r in records:
        b1 = r["beams"][0] if r["beams"] else ""
        ref = r["reference"]
        if not b1 or not ref:
            continue
        if len(ref.split()) > 2 * len(b1.split()) + 3:
            continue
        kept.append(r)
    return kept


def generate_corrections(
    model: Any,
    tokenizer: Any,
    records: list[dict[str, Any]],
    batch_size: int = 16,
    device: str = "cuda",
) -> list[str]:
    model.eval()
    preds: list[str] = []
    for i in range(0, len(records), batch_size):
        chunk = records[i : i + batch_size]
        inputs = [format_ger_input(r["beams"]) for r in chunk]
        enc = tokenizer(inputs, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=256, num_beams=2)
        decoded = tokenizer.batch_decode(out, skip_special_tokens=True)
        preds.extend(normalize_qubee_asr(d) for d in decoded)
    return preds


def apply_guard(b1_list: list[str], pred_list: list[str], max_cer_ratio: float) -> tuple[list[str], int]:
    final: list[str] = []
    reverted = 0
    for b1, pred in zip(b1_list, pred_list):
        if not pred:
            final.append(b1)
            reverted += 1
            continue
        diff_ratio = jiwer.cer(b1, pred) if b1 else 1.0
        if diff_ratio > max_cer_ratio:
            final.append(b1)
            reverted += 1
        else:
            final.append(pred)
    return final, reverted


def score_preds(refs: list[str], hyps: list[str]) -> dict[str, float]:
    return {
        "wer_pct": round(100.0 * jiwer.wer(refs, hyps), 2),
        "cer_pct": round(100.0 * jiwer.cer(refs, hyps), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ByT5-small GER on held-out Sagalee dev N-best.")
    parser.add_argument("--ger-dir", type=Path, default=Path("/kaggle/working/ger"))
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/byt5_ger"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--local-4gb", action="store_true", help="Fit in 4GB VRAM using bf16 + adafactor + grad checkpointing.")
    args = parser.parse_args()

    set_seed(SEED)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dev_records = load_jsonl(args.ger_dir / "dev_nbest.jsonl")
    test_records = load_jsonl(args.ger_dir / "test_nbest.jsonl")
    dev_tr_raw, dev_val = speaker_disjoint_split(dev_records, val_frac=0.2)
    dev_tr = filter_unrecoverable_deletions(dev_tr_raw)
    print(f"GER split: dev_tr={len(dev_tr)} (filtered from {len(dev_tr_raw)}), dev_val={len(dev_val)}, test={len(test_records)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(BYT5_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(BYT5_MODEL).to(device)
    if args.local_4gb:
        model.config.use_cache = False
        model.gradient_checkpointing_enable()

    def _to_ds(recs: list[dict[str, Any]]) -> Dataset:
        rows = [{"input_text": format_ger_input(r["beams"]), "target_text": r["reference"]} for r in recs]
        ds = Dataset.from_list(rows)
        def _tok(batch: dict[str, Any]) -> dict[str, Any]:
            m_in = tokenizer(batch["input_text"], truncation=True, max_length=512)
            labels = tokenizer(text_target=batch["target_text"], truncation=True, max_length=256)
            m_in["labels"] = labels["input_ids"]
            return m_in
        return ds.map(_tok, batched=True, remove_columns=["input_text", "target_text"])

    tr_ds = _to_ds(dev_tr)
    va_ds = _to_ds(dev_val)

    train_args = Seq2SeqTrainingArguments(
        output_dir=str(args.out_dir / "ckpt"),
        per_device_train_batch_size=2 if args.local_4gb else 8,
        gradient_accumulation_steps=8 if args.local_4gb else 2,
        per_device_eval_batch_size=4 if args.local_4gb else 16,
        learning_rate=args.lr,
        warmup_steps=50,
        num_train_epochs=args.epochs,
        fp16=False,  # ByT5 overflows in fp16
        bf16=args.local_4gb,
        gradient_checkpointing=args.local_4gb,
        optim="adafactor" if args.local_4gb else "adamw_torch",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=50,
        disable_tqdm=True,
        report_to=[],
        seed=SEED,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=train_args,
        train_dataset=tr_ds,
        eval_dataset=va_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
    )

    t0 = time.time()
    trainer.train()
    train_wall_s = round(time.time() - t0, 1)

    if args.local_4gb:
        trainer.model.config.use_cache = True
    gen_bs = 8 if args.local_4gb else 16

    val_refs = [r["reference"] for r in dev_val]
    val_b1 = [r["beams"][0] for r in dev_val]
    val_raw_preds = generate_corrections(trainer.model, tokenizer, dev_val, batch_size=gen_bs, device=device)

    val_base = score_preds(val_refs, val_b1)
    best_thr = 1.0
    best_val = score_preds(val_refs, val_raw_preds)
    best_reverted = 0
    guard_grid = []
    for thr in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 1.0):
        guarded, rev = apply_guard(val_b1, val_raw_preds, thr)
        sc = score_preds(val_refs, guarded)
        guard_grid.append({"max_cer_ratio": thr, "reverted": rev, **sc})
        if sc["wer_pct"] < best_val["wer_pct"] or (sc["wer_pct"] == best_val["wer_pct"] and thr < best_thr):
            best_thr = thr
            best_val = sc
            best_reverted = rev

    test_refs = [r["reference"] for r in test_records]
    test_b1 = [r["beams"][0] for r in test_records]
    test_raw_preds = generate_corrections(trainer.model, tokenizer, test_records, batch_size=gen_bs, device=device)
    test_guarded, test_reverted = apply_guard(test_b1, test_raw_preds, best_thr)

    results = {
        "split_counts": {"dev_train": len(dev_tr), "dev_val": len(dev_val), "test": len(test_records)},
        "train_wall_s": train_wall_s,
        "dev_val_baseline": val_base,
        "dev_val_guard_grid": guard_grid,
        "selected_max_cer_ratio": best_thr,
        "dev_val_best": {**best_val, "reverted": best_reverted},
        "test_baseline_b1": score_preds(test_refs, test_b1),
        "test_byt5_unguarded": score_preds(test_refs, test_raw_preds),
        "test_byt5_guarded": {**score_preds(test_refs, test_guarded), "reverted": test_reverted},
    }
    (args.out_dir / "ger_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("GER complete:", json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
