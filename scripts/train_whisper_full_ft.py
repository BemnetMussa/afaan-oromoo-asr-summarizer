"""Option B — Full Fine-Tuning of Whisper-small on Sagalee (50,008 clips) on Single T4.

Trains 100% of openai/whisper-small (244M) in fp16 with gradient checkpointing on a single T4
(CUDA_VISIBLE_DEVICES=0, per_device_train_batch_size=8, gradient_accumulation_steps=2 -> eff_bs=16).
Evaluates balanced seen_exact + unseen Sagalee dev clips at every save checkpoint; test set is
evaluated only at the end on the best dev checkpoint (never used for selection).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import jiwer
import numpy as np
import pyarrow.parquet as pq
import torch
import torchaudio
from datasets import Dataset, load_dataset
from huggingface_hub import HfFileSystem
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    set_seed,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.normalize import normalize_qubee_asr

SEED = 42
MODEL_ID = "openai/whisper-small"
LANG_PROXY = "so"
DEFAULT_OUT_DIR = Path("artifacts/models/whisper_full_ft_om")


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


def build_seen_unseen_dev_subset(per_bucket: int = 100) -> tuple[list[dict[str, Any]], list[str]]:
    fs = HfFileSystem()
    train_text: list[str] = []
    for f in fs.glob("datasets/turiabu/Sagalee/**/*.parquet"):
        if "train" not in f:
            continue
        with fs.open(f, "rb") as fh:
            t = pq.read_table(fh, columns=["transcription"])
        train_text.extend(t.column("transcription").to_pylist())
    train_set = set(normalize_qubee_asr(t) for t in train_text)

    sag_dev = list(load_dataset("turiabu/Sagalee", split="dev", streaming=True))
    refs = [normalize_qubee_asr(r["transcription"]) for r in sag_dev]
    speakers = [r.get("speaker_id") for r in sag_dev]
    utt_ids = [r.get("utterance_id") for r in sag_dev]
    buckets = ["seen_exact" if ref in train_set else "unseen" for ref in refs]

    def _balanced(bucket: str, k: int) -> list[int]:
        by_spk: dict[str, list[int]] = defaultdict(list)
        for i, b in enumerate(buckets):
            if b == bucket:
                by_spk[str(speakers[i])].append(i)
        for v in by_spk.values():
            v.sort(key=lambda idx: str(utt_ids[idx]))
        picked, queues = [], [by_spk[s] for s in sorted(by_spk)]
        while len(picked) < k and any(queues):
            for q in queues:
                if q and len(picked) < k:
                    picked.append(q.pop(0))
        return picked

    eval_idx = _balanced("seen_exact", per_bucket) + _balanced("unseen", per_bucket)
    return [dict(sag_dev[i]) for i in eval_idx], [buckets[i] for i in eval_idx]


def main() -> None:
    parser = argparse.ArgumentParser(description="Option B: Full Fine-Tuning Whisper-small on Sagalee.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-steps", type=int, default=8000)
    parser.add_argument("--eval-steps", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 1
    if torch.cuda.is_available():
        assert n_gpu == 1, f"Expected single T4 (CUDA_VISIBLE_DEVICES=0), got n_gpu={n_gpu}"

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    set_seed(SEED)

    max_steps = 32 if args.smoke_test else args.max_steps
    eval_steps = 16 if args.smoke_test else args.eval_steps
    warmup_steps = 5 if args.smoke_test else args.warmup_steps
    per_bucket = 16 if args.smoke_test else 100
    out_dir = (args.out_dir / "smoke_test") if args.smoke_test else args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    processor = WhisperProcessor.from_pretrained(MODEL_ID, language=LANG_PROXY, task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID)
    model.generation_config.language = LANG_PROXY
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = processor.get_decoder_prompt_ids(language=LANG_PROXY, task="transcribe")
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Full-FT Whisper-small: trainable={trainable_params:,} / {total_params:,} (100%)")

    def prepare_example(batch: dict[str, Any]) -> dict[str, Any]:
        arr = torch.tensor(batch["audio"]["array"], dtype=torch.float32)
        if arr.ndim > 1:
            arr = arr.mean(dim=0)
        sr = batch["audio"]["sampling_rate"]
        if sr != 16000:
            arr = torchaudio.functional.resample(arr, sr, 16000)
        batch["input_features"] = processor.feature_extractor(arr.numpy(), sampling_rate=16000).input_features[0]
        batch["labels"] = processor.tokenizer(normalize_qubee_asr(batch["transcription"]), truncation=True, max_length=448).input_ids
        return batch

    train_stream = load_dataset("turiabu/Sagalee", split="train", streaming=True)
    train_stream = train_stream.shuffle(seed=SEED, buffer_size=500 if args.smoke_test else 2000)
    train_stream = train_stream.map(
        prepare_example,
        remove_columns=["audio", "transcription", "speaker_id", "gender", "age_group", "dialect", "split", "utterance_id"],
    )

    dev_subset, dev_buckets = build_seen_unseen_dev_subset(per_bucket=per_bucket)
    eval_ds = Dataset.from_list(
        [{k: v for k, v in prepare_example(r).items() if k in ("input_features", "labels")} for r in dev_subset]
    )
    print("Eval subset:", len(eval_ds), dict(Counter(dev_buckets)))

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = np.where(pred.label_ids != -100, pred.label_ids, processor.tokenizer.pad_token_id)
        hyps = [normalize_qubee_asr(s) for s in processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)]
        refs = [normalize_qubee_asr(s) for s in processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)]
        wer = round(100.0 * jiwer.wer(refs, hyps), 2)
        cer = round(100.0 * jiwer.cer(refs, hyps), 2)
        seen_idx = [i for i, b in enumerate(dev_buckets) if b == "seen_exact"]
        unseen_idx = [i for i, b in enumerate(dev_buckets) if b == "unseen"]
        seen_wer = round(100.0 * jiwer.wer([refs[i] for i in seen_idx], [hyps[i] for i in seen_idx]), 2) if seen_idx else None
        unseen_wer = round(100.0 * jiwer.wer([refs[i] for i in unseen_idx], [hyps[i] for i in unseen_idx]), 2) if unseen_idx else None
        return {"wer": wer, "cer": cer, "seen_wer": seen_wer, "unseen_wer": unseen_wer}

    t0 = time.time()

    class LogCallback(TrainerCallback):
        def on_evaluate(self, cb_args, state, control, metrics=None, **kwargs):
            peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
            print(f"[{time.time() - t0:6.1f}s] step={state.global_step} | peak_gpu={peak_mb}MB | {metrics}", flush=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,  # effective_batch_size = 16 on 1xT4
        learning_rate=args.lr,
        warmup_steps=warmup_steps,
        lr_scheduler_type="linear",
        max_steps=max_steps,
        fp16=True,
        gradient_checkpointing=True,
        seed=SEED,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=3,
        logging_steps=max(1, eval_steps // 4),
        disable_tqdm=True,
        predict_with_generate=True,
        generation_max_length=225,
        generation_num_beams=1,
        per_device_eval_batch_size=8,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        remove_unused_columns=False,
        label_names=["labels"],
        report_to=["tensorboard"],
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_stream,
        eval_dataset=eval_ds,
        data_collator=DataCollatorSpeechSeq2SeqWithPadding(processor=processor),
        compute_metrics=compute_metrics,
        processing_class=processor.feature_extractor,
        callbacks=[LogCallback()],
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    trainer.train()
    wall_s = round(time.time() - t0, 1)
    peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    best_dir = out_dir / "best_model"
    trainer.save_model(str(best_dir))
    processor.save_pretrained(str(best_dir))
    summary = {
        "smoke_test": args.smoke_test,
        "max_steps": max_steps,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_dev_wer": trainer.state.best_metric,
        "train_wall_s": wall_s,
        "peak_gpu_mb": peak_mb,
    }
    (out_dir / "full_ft_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Full-FT complete:", summary)


if __name__ == "__main__":
    main()
