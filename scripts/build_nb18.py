"""Build notebooks/18_mms_zero_shot_eval from notebook 13's verified cells."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
src = json.load(open(ROOT / "notebooks/13_whisper_seen_unseen_eval/13_whisper_seen_unseen_eval.ipynb"))
cells = ["".join(c["source"]) for c in src["cells"]]
audit_code = cells[6][cells[6].index("def detailed_audit"):]

md = """# Group 7 — Architecture Comparison: Meta MMS-1B (`orm` adapter) Zero-Shot on Full `Sagalee dev` (`n=2,387`)

**Research Question:** Does a CTC model with a native Afaan Oromoo adapter (`facebook/mms-1b-all`, `target_lang="orm"`), with **no Sagalee training**, approach our Whisper-small + LoRA (`26.54%` dev WER, beam 4)? Does letter-level CTC output make fewer vowel-length errors?

- Same normalizer (`normalize_qubee_asr`), same metrics and the same seen / near-duplicate / unseen buckets as notebooks 13 and 15.
- Greedy CTC decoding, no language model.
- Published reference: MMS-1B zero-shot scores `31.9%` WER on WAXAL Oromo and `65.9%` on FLEURS Oromo (WaxalNet, arXiv:2606.02375).
"""

pip = '!pip uninstall -y -q torchao && pip install -q "datasets>=2.19.0,<4.0.0" "transformers>=4.40" accelerate jiwer torchaudio'

imports = """import json
import re
import time
import unicodedata
from collections import Counter, defaultdict

import pandas as pd
import torch
import torchaudio
from jiwer import wer, cer, process_words
from datasets import load_dataset
from transformers import AutoProcessor, Wav2Vec2ForCTC

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")
"""

model_code = """MODEL_ID = "facebook/mms-1b-all"
processor = AutoProcessor.from_pretrained(MODEL_ID, target_lang="orm")
model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID, target_lang="orm", ignore_mismatched_sizes=True,
                                       torch_dtype=torch.float16).to(device).eval()
print("Vocab size (orm):", model.config.vocab_size)

def run_ctc(wavs, bs=8):
    t0 = time.time()
    order = sorted(range(len(wavs)), key=lambda i: len(wavs[i]))
    preds = [None] * len(wavs)
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        inp = processor([wavs[i] for i in idx], sampling_rate=16000, padding=True, return_tensors="pt")
        with torch.no_grad():
            logits = model(inp.input_values.to(device, dtype=torch.float16),
                           attention_mask=inp.attention_mask.to(device)).logits
        for i, text in zip(idx, processor.batch_decode(logits.argmax(dim=-1))):
            preds[i] = normalize_qubee_asr(text)
    return preds, round(time.time() - t0, 1)

""" + audit_code

run_code = """preds_mms, dt_mms = run_ctc(wavs_16k)
print(f"MMS-1B (orm) zero-shot WER: {wer(refs, preds_mms) * 100:.2f}% | CER: {cer(refs, preds_mms) * 100:.2f}% | {dt_mms}s")
for i in range(5):
    print("REF:", refs[i]); print("MMS:", preds_mms[i]); print()
"""

save_code = """results = {
    "experiment": "MMS-1B (orm adapter) zero-shot, architecture comparison",
    "dataset": "turiabu/Sagalee (dev, n=2,387)",
    "model": MODEL_ID,
    "decoding": "greedy CTC, no LM",
    "bucket_counts": dict(Counter(buckets)),
    "runtime_sec": dt_mms,
    "overall": detailed_audit(refs, preds_mms, dialects),
    "by_bucket": {},
}
for b in ("seen_exact", "near_duplicate", "unseen"):
    idx = [i for i, x in enumerate(buckets) if x == b]
    if idx:
        results["by_bucket"][b] = detailed_audit([refs[i] for i in idx], [preds_mms[i] for i in idx], [dialects[i] for i in idx])
print(json.dumps({b: {k: v[k] for k in ("n", "wer_pct", "cer_pct")} for b, v in results["by_bucket"].items()}, indent=2))
print("1-to-1 substitution breakdown:", results["overall"]["1to1_sub_breakdown"])

with open("mms_zero_shot_dev.json", "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
pd.DataFrame({"utterance_id": utt_ids, "speaker_id": speakers, "dialect": dialects, "bucket": buckets,
              "reference": refs, "mms_zero_shot": preds_mms}).to_csv("mms_zero_shot_dev_predictions.csv", index=False)
print("Saved mms_zero_shot_dev.json and mms_zero_shot_dev_predictions.csv")
"""

def code(s):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s}

nb = {
    "cells": [{"cell_type": "markdown", "metadata": {}, "source": md}, code(pip), code(imports), code(cells[3]),
              code(cells[4]), code(cells[5]), code(model_code), code(run_code), code(save_code)],
    "metadata": src["metadata"], "nbformat": 4, "nbformat_minor": 4,
}
out = ROOT / "notebooks/18_mms_zero_shot_eval"
out.mkdir(exist_ok=True)
json.dump(nb, open(out / "18_mms_zero_shot_eval.ipynb", "w"), indent=1, ensure_ascii=False)
json.dump({
    "id": "bemnetmussa/afaan-oromoo-mms-zero-shot-eval", "title": "afaan-oromoo-mms-zero-shot-eval",
    "code_file": "18_mms_zero_shot_eval.ipynb", "language": "python", "kernel_type": "notebook",
    "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
    "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": [],
}, open(out / "kernel-metadata.json", "w"), indent=2)
print("built", out)
