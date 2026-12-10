"""Build notebooks/17_whisper_test_eval from notebook 13's verified cells."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
src = json.load(open(ROOT / "notebooks/13_whisper_seen_unseen_eval/13_whisper_seen_unseen_eval.ipynb"))
cells = ["".join(c["source"]) for c in src["cells"]]
audit_code = cells[6][cells[6].index("def run_decode"):]

md = """# Group 7 — Final `Sagalee test` Evaluation (`n=1,178`): `checkpoint-2000` vs. Continued Adapter

**Purpose:** One-time scoring of the held-out `Sagalee test` split for the final Whisper configuration (Decision 14), with `checkpoint-2000` re-scored under the identical normalizer and metrics for a like-for-like comparison. No decisions are tuned on these numbers.

- **Decoding:** greedy and `num_beams=4`, `language="so"`, `max_new_tokens=225`, `normalize_qubee_asr`.
- **Buckets:** `seen_exact` (normalized transcript in train), `near_duplicate` (word-set Jaccard >= 0.8), `unseen`.
"""

imports = cells[2][:cells[2].index("adapter_files")] + """adapter_files = glob.glob("/kaggle/input/**/adapter_config.json", recursive=True)
ADAPTERS = {
    "ckpt2000": os.path.dirname(next(p for p in adapter_files if "ckpt2000" in p)),
    "continued": os.path.dirname(next(p for p in adapter_files if "continued" in p)),
}
print("Adapters:", ADAPTERS)
"""

load_test = cells[5].replace('split="dev"', 'split="test"').replace("sag_dev", "sag_test").replace(
    "dev_speakers", "test_speakers").replace("Dev speakers", "Test speakers").replace("Sagalee dev", "Sagalee test")

model_code = """MODEL_ID = "openai/whisper-small"
LANG_PROXY = "so"
processor = WhisperProcessor.from_pretrained(MODEL_ID, language=LANG_PROXY, task="transcribe")
forced_ids = processor.get_decoder_prompt_ids(language=LANG_PROXY, task="transcribe")

def load_model(adapter_dir):
    base = WhisperForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=torch.float16)
    m = PeftModel.from_pretrained(base, adapter_dir).to(device)
    m.generation_config.language = LANG_PROXY
    m.generation_config.task = "transcribe"
    m.generation_config.forced_decoder_ids = forced_ids
    return m.eval()

""" + audit_code

run_code = """preds, runtimes = {}, {}
for name, path in ADAPTERS.items():
    model = load_model(path)
    for mode, kw in (("greedy", {}), ("beam4", {"num_beams": 4})):
        p, dt = run_decode(wavs_16k, bs=16, **kw)
        preds[(name, mode)] = p
        runtimes[f"{name}_{mode}"] = dt
        print(f"{name:9s} {mode:6s} WER {wer(refs, p) * 100:.2f}% | CER {cer(refs, p) * 100:.2f}% | {dt}s")
    del model
    torch.cuda.empty_cache()
"""

save_code = """def subset(idx, *lists):
    return [[lst[i] for i in idx] for lst in lists]

results = {
    "experiment": "Final Sagalee test evaluation: checkpoint-2000 vs continued adapter (Decision 14)",
    "dataset": f"turiabu/Sagalee (test, n={len(refs)})",
    "bucket_definition": "seen_exact: normalized transcript in train; near_duplicate: word-set Jaccard >= 0.8 with a train sentence; unseen: otherwise",
    "bucket_counts": dict(Counter(buckets)),
    "test_speakers": len(test_speakers),
    "test_speakers_also_in_train": len(speaker_overlap),
    "runtime_sec": runtimes,
}
for name in ADAPTERS:
    results[name] = {"overall": {}, "by_bucket": {}}
    for mode in ("greedy", "beam4"):
        results[name]["overall"][mode] = detailed_audit(refs, preds[(name, mode)], dialects)
    for b in ("seen_exact", "near_duplicate", "unseen"):
        idx = [i for i, x in enumerate(buckets) if x == b]
        if not idx:
            continue
        results[name]["by_bucket"][b] = {}
        for mode in ("greedy", "beam4"):
            r_, p_, d_ = subset(idx, refs, preds[(name, mode)], dialects)
            results[name]["by_bucket"][b][mode] = detailed_audit(r_, p_, d_)

for name in ADAPTERS:
    for mode in ("greedy", "beam4"):
        row = [f"overall {results[name]['overall'][mode]['wer_pct']}"]
        row += [f"{b} {v[mode]['wer_pct']}" for b, v in results[name]["by_bucket"].items()]
        print(f"{name:9s} {mode:6s} WER | " + " | ".join(row))

with open("sagalee_test_final.json", "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
pd.DataFrame({
    "utterance_id": utt_ids, "speaker_id": speakers, "dialect": dialects, "bucket": buckets,
    "max_train_jaccard": jaccards, "reference": refs,
    **{f"{n}_{m}": preds[(n, m)] for n in ADAPTERS for m in ("greedy", "beam4")},
}).to_csv("sagalee_test_predictions.csv", index=False)
print("Saved sagalee_test_final.json and sagalee_test_predictions.csv")
"""

def code(s):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s}

nb = {
    "cells": [{"cell_type": "markdown", "metadata": {}, "source": md}, code(cells[1]), code(imports), code(cells[3]),
              code(cells[4]), code(load_test), code(model_code), code(run_code), code(save_code)],
    "metadata": src["metadata"], "nbformat": 4, "nbformat_minor": 4,
}
out = ROOT / "notebooks/17_whisper_test_eval"
out.mkdir(exist_ok=True)
json.dump(nb, open(out / "17_whisper_test_eval.ipynb", "w"), indent=1, ensure_ascii=False)
json.dump({
    "id": "bemnetmussa/afaan-oromoo-whisper-test-eval", "title": "afaan-oromoo-whisper-test-eval",
    "code_file": "17_whisper_test_eval.ipynb", "language": "python", "kernel_type": "notebook",
    "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
    "dataset_sources": ["bemnetmussa/whisper-lora-om-ckpt2000", "bemnetmussa/whisper-lora-om-continued"],
    "competition_sources": [], "kernel_sources": [], "model_sources": [],
}, open(out / "kernel-metadata.json", "w"), indent=2)
print("built", out)
