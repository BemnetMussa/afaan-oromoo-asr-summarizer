"""Generate N-best beam hypotheses from saved Whisper Full-FT checkpoint for GER."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torchaudio
from datasets import load_dataset
from transformers import WhisperForConditionalGeneration, WhisperProcessor

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.normalize import normalize_qubee_asr

LANG_PROXY = "so"


def resolve_model_dir(model_dir: Path) -> Path:
    if (model_dir / "model.safetensors").exists():
        return model_dir
    for cand in sorted(Path("/kaggle/input").rglob("best_model")):
        if (cand / "model.safetensors").exists():
            return cand
    raise FileNotFoundError(f"Could not find model.safetensors in {model_dir} or /kaggle/input/**/best_model")


def decode_split(
    model: WhisperForConditionalGeneration,
    processor: WhisperProcessor,
    split: str,
    out_jsonl: Path,
    num_beams: int,
    batch_size: int,
    device: str,
) -> None:
    ds = load_dataset("turiabu/Sagalee", split=split, streaming=True)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    buf: list[dict[str, Any]] = []
    n_written = 0

    def _flush(rows: list[dict[str, Any]], fh: Any) -> None:
        nonlocal n_written
        arrays = []
        for r in rows:
            arr = torch.tensor(r["audio"]["array"], dtype=torch.float32)
            if arr.ndim > 1:
                arr = arr.mean(dim=0)
            sr = r["audio"]["sampling_rate"]
            if sr != 16000:
                arr = torchaudio.functional.resample(arr, sr, 16000)
            arrays.append(arr.numpy())

        feats = processor.feature_extractor(arrays, sampling_rate=16000, return_tensors="pt").input_features
        feats = feats.to(device=device, dtype=model.dtype)
        with torch.inference_mode():
            ids = model.generate(
                feats,
                num_beams=num_beams,
                num_return_sequences=num_beams,
                max_new_tokens=128,
            )
        decoded = [normalize_qubee_asr(s) for s in processor.batch_decode(ids, skip_special_tokens=True)]
        for i, r in enumerate(rows):
            lo, hi = i * num_beams, (i + 1) * num_beams
            rec = {
                "utterance_id": r.get("utterance_id", str(n_written)),
                "speaker_id": str(r.get("speaker_id", "")),
                "reference": normalize_qubee_asr(r["transcription"]),
                "beams": decoded[lo:hi],
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_written += 1

    with out_jsonl.open("w", encoding="utf-8") as fh:
        for row in ds:
            buf.append(row)
            if len(buf) >= batch_size:
                _flush(buf, fh)
                buf.clear()
                if n_written % 400 < batch_size:
                    print(f"  [{split}] {n_written} clips in {time.time() - t0:.1f}s", flush=True)
        if buf:
            _flush(buf, fh)
    print(f"Saved {n_written} {split} N={num_beams} records to {out_jsonl} in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate N-best Whisper beams for ByT5 GER.")
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/models/whisper_full_ft_om/best_model"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/metrics/stage1_ab/ger"))
    parser.add_argument("--num-beams", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    model_dir = resolve_model_dir(args.model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    processor = WhisperProcessor.from_pretrained(str(model_dir), language=LANG_PROXY, task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(str(model_dir), torch_dtype=dtype).to(device)
    model.generation_config.language = LANG_PROXY
    model.generation_config.task = "transcribe"
    model.generation_config.max_length = None
    model.generation_config.forced_decoder_ids = processor.get_decoder_prompt_ids(language=LANG_PROXY, task="transcribe")
    model.eval()

    decode_split(model, processor, "dev", args.out_dir / "dev_nbest.jsonl", args.num_beams, args.batch_size, device)
    decode_split(model, processor, "test", args.out_dir / "test_nbest.jsonl", args.num_beams, args.batch_size, device)


if __name__ == "__main__":
    main()
