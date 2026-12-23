"""Evaluate a saved Whisper checkpoint on Sagalee test (n=1,178) with 4-beam decoding."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import jiwer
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Whisper checkpoint on Sagalee test.")
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/models/whisper_full_ft_om/best_model"))
    parser.add_argument("--out-json", type=Path, default=Path("artifacts/metrics/stage1_ab/option_b_full_ft/test_eval.json"))
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    model_dir = resolve_model_dir(args.model_dir)
    print(f"Loading model from: {model_dir}", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    processor = WhisperProcessor.from_pretrained(str(model_dir), language=LANG_PROXY, task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(str(model_dir), torch_dtype=dtype).to(device)
    model.generation_config.language = LANG_PROXY
    model.generation_config.task = "transcribe"
    model.generation_config.max_length = None
    model.generation_config.forced_decoder_ids = processor.get_decoder_prompt_ids(language=LANG_PROXY, task="transcribe")
    model.eval()

    ds = load_dataset("turiabu/Sagalee", split=args.split, streaming=True)
    refs: list[str] = []
    hyps: list[str] = []
    buf: list[dict[str, Any]] = []
    t0 = time.time()

    def _run_batch(rows: list[dict[str, Any]]) -> None:
        arrays = []
        for row in rows:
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
            ids = model.generate(feats, num_beams=args.num_beams, max_new_tokens=128)
        decoded = processor.batch_decode(ids, skip_special_tokens=True)
        for row, hyp in zip(rows, decoded):
            refs.append(normalize_qubee_asr(row["transcription"]))
            hyps.append(normalize_qubee_asr(hyp))

    for row in ds:
        buf.append(row)
        if len(buf) >= args.batch_size:
            _run_batch(buf)
            buf.clear()
            if len(refs) % 200 < args.batch_size:
                print(f"  [{args.split}] {len(refs)} clips in {time.time() - t0:.1f}s", flush=True)
    if buf:
        _run_batch(buf)

    word_out = jiwer.process_words(refs, hyps)
    wer_pct = round(100.0 * word_out.wer, 2)
    cer_pct = round(100.0 * jiwer.cer(refs, hyps), 2)
    total_err = max(1, word_out.substitutions + word_out.deletions + word_out.insertions)
    res = {
        "model_dir": str(model_dir),
        "split": args.split,
        "n_clips": len(refs),
        "num_beams": args.num_beams,
        "wer_pct": wer_pct,
        "cer_pct": cer_pct,
        "substitutions": word_out.substitutions,
        "deletions": word_out.deletions,
        "insertions": word_out.insertions,
        "sub_share_pct": round(100.0 * word_out.substitutions / total_err, 1),
        "del_share_pct": round(100.0 * word_out.deletions / total_err, 1),
        "ins_share_pct": round(100.0 * word_out.insertions / total_err, 1),
        "wall_s": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("Eval complete:", res, flush=True)


if __name__ == "__main__":
    main()
