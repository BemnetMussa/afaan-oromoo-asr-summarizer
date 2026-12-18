# Real Broadcast Evaluation Protocol (Oracle vs. Cascade)

This protocol defines how to assemble and evaluate a **real Afaan Oromoo broadcast benchmark** (`Audio -> Whisper -> Qubee Normalizer -> Summarizer`) using [`scripts/eval_broadcasts.py`](../scripts/eval_broadcasts.py). Because `data/` is gitignored, store audio files and filled manifests under `data/broadcasts/` (never commit copyrighted broadcast audio).

---

## 1. Target Dataset Size & Coverage

- **Recommended size:** 10–20 real news segments (1–5 minutes each; ~20–60 minutes total).
- **Sources:** Public Afaan Oromoo news broadcasts such as BBC Afaan Oromoo, VOA Afaan Oromoo, or OBN (mix at least 2 sources / speakers / dialects if possible).
- **Include hard cases:** At least a few clips with dense named entities (people, cities, institutions, numbers), negation (`hin` / `hin-`), and background music/studio noise.
- **Audio formats:** `.wav`, `.mp3`, `.flac`, `.ogg`, or `.m4a` (`src.audio` resamples automatically to 16 kHz mono).

## 2. Manifest Format (`data/broadcasts/manifest.csv`)

Copy [`docs/broadcast_manifest_template.csv`](./broadcast_manifest_template.csv) to `data/broadcasts/manifest.csv` and fill one row per clip:

| Column | Required | Description |
| :--- | :--- | :--- |
| `audio_file` | Yes | Path relative to `manifest.csv` (e.g. `bbc_01.wav`). Must be unique. |
| `source` | Recommended | Broadcaster / program label (e.g. `BBC Afaan Oromoo`, `VOA`, `OBN`). |
| `reference_transcript` | Yes | Human-verified verbatim Qubee transcript (proper casing + punctuation preserved). |
| `reference_summary` | Yes | Concise 1–3 sentence human-written summary capturing the key facts without adding outside info. |

## 3. Annotation Guidelines

- **Transcript:** Transcribe spoken words faithfully in standard Qubee (`'`, double vowels, geminated consonants). Do not paraphrase or silently correct the speaker. Keep punctuation/capitalization so `oracle_clean` vs. `oracle_asr_style` can isolate casing/punctuation loss.
- **Summary:** Write directly from the clip only (no external facts from headlines/articles). Preserve names, numbers, and negation polarity.

## 4. Validate Locally (CPU, no GPU required)

```bash
.venv/bin/python scripts/eval_broadcasts.py --validate-only --manifest data/broadcasts/manifest.csv
```

Checks required columns, missing/duplicate audio files, supported extensions, empty transcripts/summaries, word counts, and non-Latin script tokens.

## 5. Run 3-Rung Oracle vs. Cascade Evaluation (GPU recommended)

```bash
# mBART-50 title-free (default course stack)
python3 scripts/eval_broadcasts.py \
  --manifest data/broadcasts/manifest.csv \
  --whisper-adapter artifacts/models/whisper_lora_om_continued \
  --summarizer-adapter artifacts/models/mbart_title_free_om \
  --out artifacts/metrics/cascade/broadcast_eval_mbart.json

# AfriTeVa V2 Base title-free (comparison)
python3 scripts/eval_broadcasts.py \
  --manifest data/broadcasts/manifest.csv \
  --whisper-adapter artifacts/models/whisper_lora_om_continued \
  --summarizer-adapter artifacts/models/afriteva_title_free_om \
  --out artifacts/metrics/cascade/broadcast_eval_afriteva.json
```

### What the 3-Rung Decomposition Measures

| Rung | Input to Summarizer | What It Isolates |
| :--- | :--- | :--- |
| `oracle_clean` | Human transcript (cased, punctuated) | Summarizer ceiling on clean broadcasts |
| `oracle_asr_style` | Human transcript (`normalize_qubee_asr`) | `formatting_drop`: loss from removing casing & punctuation |
| `cascade` | Whisper transcript (`normalize_qubee_asr`) | `asr_drop`: pure loss from ASR word/entity/negation errors |

Each rung reports ROUGE-1/2/L, chrF++, span-level `entity_precision_source`, token-level ungrounded tokens & person/title priors (`person_title_hallucination_rate`), `lead_copy_pct`, `repeat_3gram_pct`, and mean bullets/windows.
