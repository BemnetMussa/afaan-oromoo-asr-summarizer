# Research & Engineering Decision Log

This log records every strategic choice, empirical observation, and pivot for **Group 7: Afaan Oromoo Broadcast Speech-to-Text & Summarizer**.

---

## Decision 01: Compute & Environment Strategy
- **Context:** Local machine has an NVIDIA RTX 3050 Ti (4 GB VRAM) and Python 3.12.3. `/home/voare/Documents/AI/zero/.venv` already has PyTorch 2.14.1+cu130 and Torchaudio 2.11.0+cu130 installed.
- **Decision:** Reuse `/home/voare/Documents/AI/zero/.venv` for local data prep, tokenization analysis, baseline inference, and Streamlit UI; reserve Google Colab / Kaggle (16 GB T4) for Week 2 LoRA fine-tuning of Whisper and mBART.
- **Rationale:** Avoids redundant 2.5 GB CUDA downloads and prevents 4 GB VRAM OOM bottlenecks during seq2seq fine-tuning.

---

## Decision 02: Locked Dataset Strategy
- **ASR (Model 1 — Whisper):**
  - **Training / Adaptation:** `turiabu/Sagalee` (~100h multi-dialect Oromo speech, clean + noisy) — chosen for sufficient data volume and real-world acoustic diversity, with a published Whisper baseline (10.82% WER).
  - **Standardized Benchmark:** `google/fleurs` (`om_et`) — fast, clean 16 kHz test set for standardized Zero-Shot vs. Fine-Tuned WER/CER comparison.
- **Summarization (Model 2 — mBART):**
  - **Training & Benchmark:** `csebuetnlp/xlsum` (`oromo`) — 6,063 train / 757 val / 757 test real BBC Afaan Oromoo news article–summary pairs (outputs formatted into concise bullets per Group 7 spec).
- **Live Demo / End-to-End Validation:**
  - 3–5 real BBC / VOA Afaan Oromoo broadcast audio clips.

---

## Decision 03: Two-Stage Sequential Execution
- **Decision:** Tackle **Stage 1 (Audio → Transcript with Whisper)** end-to-end first (normalization, audio chunking, tokenization, baseline WER, LoRA fine-tuning), then tackle **Stage 2 (Transcript → Bulleted Summary with mBART)**, and finally connect both in the **Streamlit** dashboard.
- **Rationale:** Isolates each model's metrics and avoids over-engineering before Stage 1 is solid.

---

## Decision 04: Data-Driven Qubee & Audio Cleaning Rules (Step 2 Findings)
- **Empirical Findings (`01_asr_eda` & `02_asr_data_prep`):**
  1. **`Sagalee` Audio Sample Rate:** All 1,178 `test` clips are **24,000 Hz** (vs. 16,000 Hz in `FLEURS`). Resampling to 16 kHz mono (`src/audio.py`) is mandatory.
  2. **Inline `[...]` Brackets:** Both `FLEURS` (`[Weels]`) and `Sagalee` (`[tsinaatsila]`, `[kan jedhu]`) use brackets for real spoken words. Only explicit non-speech tags (`[music]`, `[muuziqaa]`, `[applause]`, `[laughter]`, `[inaudible]`, `[noise]`, `[silence]`) are stripped; general brackets are removed while preserving inner words.
  3. **Quotation Marks:** `Sagalee` uses `''` (double apostrophes) as quotes. Converting `'{2,}` to `"` before edge-apostrophe stripping prevents stray `'` from leaking into words while keeping internal *hudhaa* (`ka'uun`, `danda'an`).
  4. **Curly *Hudhaa*:** Standardizing `’`, `‘`, `` ` ``, `ʼ`, `ʻ` $\rightarrow$ `'` reduced curly apostrophes to 0 across both datasets.

---

## Decision 05: Separate Roles of `Sagalee` vs. `FLEURS`
- **`turiabu/Sagalee` (Primary ASR Dataset):** Full `train` (50,008 clips) + `dev` (2,387 clips) used for Whisper LoRA fine-tuning on Kaggle GPU (Step 5), and `test` (1,178 clips) used for primary ASR evaluation.
- **`google/fleurs` (`om_et`, 41 test clips):** Kept strictly separate as an external standardized benchmark (never merged with `Sagalee` during training).

---

## Decision 06: Lock Stage 1 (`checkpoint-2000`) & System-Level Optimization for Stage 2
- **Stage 1 Results (`05b_whisper_eval`):**
  - `turiabu/Sagalee` (`test`, `n=1,178`): **236.00% $\rightarrow$ 27.77% WER** | **102.84% $\rightarrow$ 5.99% CER**
  - `google/fleurs` (`om_et` `test`, `n=41`): **150.42% $\rightarrow$ 68.68% WER** | **86.62% $\rightarrow$ 19.66% CER**
- **Decision:** Lock `checkpoint-2000` (14 MB LoRA adapter + TensorBoard logs saved in `artifacts/`) and move to **Stage 2 (mBART Summarization)**.
- **System-Level Principle:** Optimize for the **end-to-end broadcast-to-summary objective**, not individual components in isolation. Specifically, Stage 2 will account for the mismatch between clean cased BBC articles (`XL-Sum`) and lowercased/unpunctuated Whisper ASR transcripts.

---

## Decision 07: Lock Stage 2 (`mBART-50` LoRA) & Inference Decoding Guard
- **Stage 2 Results (`08_mbart_lora_finetune`, `n=757` `XL-Sum` `oromo` test):**
  - Zero-Shot `mBART-50`: `ROUGE-1: 0.55` / `ROUGE-L: 0.54` / `chrF++: 8.73` (clean); `0.50` / `0.46` / `7.14` (ASR-style).
  - Fine-Tuned `mBART-50 + LoRA` (4 epochs, 50/50 clean+ASR mix):
    - **Clean text:** `ROUGE-1: 18.04` / `ROUGE-2: 6.72` / `ROUGE-L: 16.32` / `BLEU: 2.91` / `chrF++: 23.53`
    - **ASR-style:** `ROUGE-1: 16.83` / `ROUGE-2: 5.75` / `ROUGE-L: 14.83` / `BLEU: 1.57` / `chrF++: 23.68`
- **Inference Guard:** Qualitative review showed occasional n-gram repetition with `num_beams=2`; production inference in `src/pipeline.py` / `app.py` will enforce `no_repeat_ngram_size=3` and `repetition_penalty=1.2`, plus sentence-to-bullet formatting.

---

## Decision 08: End-to-End System Optimization & Postpone Dashboard
- **Decision:** Postpone the Streamlit UI until we establish a **real end-to-end evaluation** `(Audio + Verified Transcript + Reference Summary)`, diagnose cascade bottlenecks (`docs/SYSTEM_LIMITATIONS.md`), and optimize the complete audio-to-summary system against final summary quality & faithfulness.
- **Rationale:** Optimizing Whisper or mBART in isolation does not guarantee faithful broadcast summaries; every improvement must be measured on end-to-end output.
