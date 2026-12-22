"""Option A — Oromo N-gram LM Beam Rescoring for Whisper-LoRA (3k).

Builds a fast interpolated 3-gram Oromo word LM from leak-free XL-Sum train sentences
(and optionally Sagalee train transcripts, strictly excluding dev/test sentences), tunes
(alpha, beta) on Sagalee dev, and evaluates once on Sagalee test (n=1,178).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import jiwer
import pyarrow.parquet as pq
import torch
import torchaudio
from datasets import load_dataset
from huggingface_hub import HfFileSystem
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.normalize import normalize_qubee_asr

MODEL_ID = "openai/whisper-small"
LANG_PROXY = "so"
DEFAULT_ADAPTER = Path("artifacts/models/whisper_lora_om_continued")
DEFAULT_OUT_DIR = Path("artifacts/metrics/whisper_lm_rescore")


class InterpolatedTrigramLM:
    """Memory-light interpolated 3-gram word language model with Witten-Bell-style backoff."""

    def __init__(self, sentences: list[str], min_count: int = 2) -> None:
        self.uni: Counter[str] = Counter()
        self.bi: dict[str, Counter[str]] = defaultdict(Counter)
        self.tri: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)

        raw_uni: Counter[str] = Counter()
        tok_sents: list[list[str]] = []
        for s in sentences:
            toks = normalize_qubee_asr(s).split()
            if toks:
                tok_sents.append(toks)
                raw_uni.update(toks)

        vocab = {w for w, c in raw_uni.items() if c >= min_count}
        vocab.update({"<s>", "</s>", "<unk>"})
        self.vocab_size = len(vocab)

        for toks in tok_sents:
            seq = ["<s>", "<s>"] + [w if w in vocab else "<unk>" for w in toks] + ["</s>"]
            for i in range(2, len(seq)):
                w2, w1, w = seq[i - 2], seq[i - 1], seq[i]
                self.uni[w] += 1
                self.bi[w1][w] += 1
                self.tri[(w2, w1)][w] += 1

        self.total_uni = sum(self.uni.values()) + self.vocab_size
        self.bi_totals = {k: sum(c.values()) for k, c in self.bi.items()}
        self.tri_totals = {k: sum(c.values()) for k, c in self.tri.items()}

    def log_prob(self, text: str) -> float:
        toks = normalize_qubee_asr(text).split()
        if not toks:
            return -50.0
        seq = ["<s>", "<s>"] + [w if w in self.uni else "<unk>" for w in toks] + ["</s>"]
        lp = 0.0
        for i in range(2, len(seq)):
            w2, w1, w = seq[i - 2], seq[i - 1], seq[i]
            p1 = (self.uni[w] + 1.0) / self.total_uni
            bt = self.bi_totals.get(w1, 0)
            p2 = (self.bi[w1][w] / bt) if bt > 0 else 0.0
            tt = self.tri_totals.get((w2, w1), 0)
            p3 = (self.tri[(w2, w1)][w] / tt) if tt > 0 else 0.0
            p = 0.65 * p3 + 0.25 * p2 + 0.10 * p1 if tt > 0 else (0.70 * p2 + 0.30 * p1 if bt > 0 else p1)
            lp += math.log(max(p, 1e-12))
        return lp


def build_oromo_lm(include_sagalee_train: bool = False) -> tuple[InterpolatedTrigramLM, dict[str, int]]:
    xlsum_tr = load_dataset("csebuetnlp/xlsum", "oromo", split="train", trust_remote_code=True)
    sentences: list[str] = []
    for r in xlsum_tr:
        for sent in re.split(r"[.!?]+", r["text"] or ""):
            if sent.strip():
                sentences.append(sent)
        if r["summary"]:
            sentences.append(r["summary"])
    n_xlsum = len(sentences)

    n_sag = 0
    if include_sagalee_train:
        fs = HfFileSystem()
        for f in fs.glob("datasets/turiabu/Sagalee/**/*.parquet"):
            if "train" not in f:
                continue
            with fs.open(f, "rb") as fh:
                tbl = pq.read_table(fh, columns=["transcription"])
            for txt in tbl.column("transcription").to_pylist():
                if txt:
                    sentences.append(txt)
                    n_sag += 1

    lm = InterpolatedTrigramLM(sentences, min_count=2)
    return lm, {"xlsum_sentences": n_xlsum, "sagalee_train_sentences": n_sag, "vocab_size": lm.vocab_size}


def _decode_batch(
    model: PeftModel,
    processor: WhisperProcessor,
    batch_rows: list[dict[str, Any]],
    num_beams: int,
    device: str,
) -> list[dict[str, Any]]:
    arrays = []
    for row in batch_rows:
        arr = torch.tensor(row["audio"]["array"], dtype=torch.float32)
        if arr.ndim > 1:
            arr = arr.mean(dim=0)
        sr = row["audio"]["sampling_rate"]
        if sr != 16000:
            arr = torchaudio.functional.resample(arr, sr, 16000)
        arrays.append(arr.numpy())

    feats = processor.feature_extractor(arrays, sampling_rate=16000, return_tensors="pt").input_features
    feats = feats.to(device=device, dtype=model.dtype)
    with torch.inference_mode():
        out = model.generate(
            feats,
            num_beams=num_beams,
            num_return_sequences=num_beams,
            max_new_tokens=225,
            return_dict_in_generate=True,
            output_scores=True,
        )
    seqs = out.sequences
    scores = (
        out.sequences_scores.detach().cpu().tolist()
        if hasattr(out, "sequences_scores") and out.sequences_scores is not None
        else [0.0] * len(seqs)
    )
    decoded = [normalize_qubee_asr(s) for s in processor.batch_decode(seqs, skip_special_tokens=True)]

    batch_records: list[dict[str, Any]] = []
    for i, row in enumerate(batch_rows):
        lo, hi = i * num_beams, (i + 1) * num_beams
        batch_records.append(
            {
                "utterance_id": row.get("utterance_id", str(i)),
                "reference": normalize_qubee_asr(row["transcription"]),
                "beams": [{"text": h, "acoustic_score": float(sc)} for h, sc in zip(decoded[lo:hi], scores[lo:hi])],
            }
        )
    return batch_records


def generate_nbest_beams(
    adapter_dir: Path,
    split: str,
    num_beams: int = 8,
    batch_size: int = 2,
    max_samples: int | None = None,
    device: str = "cuda",
) -> list[dict[str, Any]]:
    processor = WhisperProcessor.from_pretrained(MODEL_ID, language=LANG_PROXY, task="transcribe")
    dtype = torch.float16 if device == "cuda" else torch.float32
    base = WhisperForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=dtype)
    base.generation_config.language = LANG_PROXY
    base.generation_config.task = "transcribe"
    base.generation_config.max_length = None
    base.generation_config.forced_decoder_ids = processor.get_decoder_prompt_ids(language=LANG_PROXY, task="transcribe")
    model = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload().to(device)
    model.eval()

    ds = load_dataset("turiabu/Sagalee", split=split, streaming=True)
    records: list[dict[str, Any]] = []
    buf: list[dict[str, Any]] = []
    t0 = time.time()
    for idx, row in enumerate(ds):
        if max_samples is not None and idx >= max_samples:
            break
        buf.append(row)
        if len(buf) >= batch_size:
            records.extend(_decode_batch(model, processor, buf, num_beams=num_beams, device=device))
            buf.clear()
            if len(records) % 400 < batch_size:
                print(f"  [{split}] {len(records)} clips decoded in {time.time() - t0:.1f}s")
    if buf:
        records.extend(_decode_batch(model, processor, buf, num_beams=num_beams, device=device))
    print(f"Decoded {len(records)} {split} clips ({num_beams}-best, bs={batch_size}) in {time.time() - t0:.1f}s")
    return records


def rescore_records(records: list[dict[str, Any]], lm: InterpolatedTrigramLM, alpha: float, beta: float) -> dict[str, float]:
    refs, hyps = [], []
    for r in records:
        best_text = r["beams"][0]["text"]
        best_score = -1e18
        for b in r["beams"]:
            txt = b["text"]
            n_words = len(txt.split())
            sc = b["acoustic_score"] + alpha * lm.log_prob(txt) + beta * n_words
            if sc > best_score:
                best_score = sc
                best_text = txt
        refs.append(r["reference"])
        hyps.append(best_text)
    wer = round(100.0 * jiwer.wer(refs, hyps), 2)
    cer = round(100.0 * jiwer.cer(refs, hyps), 2)
    return {"wer_pct": wer, "cer_pct": cer}


def main() -> None:
    parser = argparse.ArgumentParser(description="Option A: Oromo LM beam rescoring on Whisper-LoRA (3k).")
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--num-beams", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-dev", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=None)
    parser.add_argument("--include-sagalee-train", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    lm, lm_stats = build_oromo_lm(include_sagalee_train=args.include_sagalee_train)
    print("Built Oromo 3-gram LM:", lm_stats)

    dev_records = generate_nbest_beams(args.adapter_dir, "dev", num_beams=args.num_beams, batch_size=args.batch_size, max_samples=args.max_dev, device=device)
    base_dev = rescore_records(dev_records, lm, alpha=0.0, beta=0.0)
    print("Dev 8-beam baseline (alpha=0):", base_dev)

    best_cfg = {"alpha": 0.0, "beta": 0.0, **base_dev}
    grid = []
    for alpha in (0.02, 0.05, 0.1, 0.2, 0.35, 0.5):
        for beta in (0.0, 0.1, 0.25):
            m = rescore_records(dev_records, lm, alpha=alpha, beta=beta)
            row = {"alpha": alpha, "beta": beta, **m}
            grid.append(row)
            if m["wer_pct"] < best_cfg["wer_pct"]:
                best_cfg = row
    print("Best dev rescore config:", best_cfg)

    test_records = generate_nbest_beams(args.adapter_dir, "test", num_beams=args.num_beams, batch_size=args.batch_size, max_samples=args.max_test, device=device)
    base_test = rescore_records(test_records, lm, alpha=0.0, beta=0.0)
    rescored_test = rescore_records(test_records, lm, alpha=best_cfg["alpha"], beta=best_cfg["beta"])
    print(f"Test baseline: {base_test} -> LM rescored: {rescored_test}")

    summary = {
        "lm_stats": lm_stats,
        "dev_baseline": base_dev,
        "dev_best": best_cfg,
        "dev_grid": grid,
        "test_baseline": base_test,
        "test_lm_rescored": rescored_test,
    }
    (args.out_dir / "lm_rescore_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
