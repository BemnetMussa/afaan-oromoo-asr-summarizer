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

---

## Decision 09: Empirical Audit Findings & Controlled Experiment Plan (`09_error_and_cascade_audit`)
- **Whisper ASR (`Sagalee test`, `n=1,178`, `12,931` words):**
  - `81.9%` of errors are substitutions (`2,942` subs vs. `256` dels, `393` ins).
  - `30.4%` (`485`) of 1-to-1 substitutions are **pure vowel-length slips** (`keessa ↔ keessaa`, `irraa ↔ irra`, `dinagdee ↔ diinagdee`).
  - **Critical faithfulness failure:** Negation prefix `hin-` is dropped in frequent substitutions (`hintaane -> taane` 4x, `hinjiru -> jiru` 3x), flipping sentence polarity.
- **mBART-50 (`XL-Sum test`, `n=757`):**
  - Guarded decoding (`num_beams=4, no_repeat_ngram_size=3, repetition_penalty=1.2`) with zero retraining improved ASR-input `ROUGE-1` (`16.95 -> 18.46`), `ROUGE-L` (`14.95 -> 16.16`), `chrF++` (`23.70 -> 24.47`), cut 3-gram repetition from **`13.21% -> 0.26%`**, and cut ungrounded entities from **`15.98% -> 12.02%`**.
- **Cascade Noise Gap:** Injecting empirically calibrated Whisper noise (`~6%` CER) into `XL-Sum` dropped `ROUGE-1` from `18.46 -> 16.49` (`-1.97` pts) and raised ungrounded entities (`12.02% -> 13.47%`), proving `normalize_qubee_asr` alone under-represents real Whisper errors.
- **Controlled Experiment 1:** Train `mBART-50 + LoRA` with **1/3 clean + 1/3 `normalize_qubee_asr` + 1/3 empirically calibrated Whisper-noise** inputs on `XL-Sum train`, and evaluate on the exact same held-out `audit_report.json` benchmarks.

---

## Decision 10: Experiment 1 Results (`10_mbart_noise_aware`) — Keep Baseline `08` Adapter, Prioritize Whisper ASR
- **Setup:** Trained `mBART-50 + LoRA` (`r=16, alpha=32`, 4 epochs, `seed=42`) on `XL-Sum train` (`6,062` rows after removing 1 duplicate `train`/`validation` text) with 1/3 clean (`2,021`) + 1/3 `normalize_qubee_asr` (`2,021`) + 1/3 calibrated Whisper noise (`2,020`, including `1,762` `hin-` negation deletions), clean targets, and model selection strictly on `validation` (`757` rows, best `checkpoint-760`, `eval_rougeL=16.0`).
- **Held-Out `XL-Sum test` (`n=757`, Guarded Decoding `num_beams=4, nr=3, rp=1.2`):**
  - **Clean:** `ROUGE-1: 19.86` (+0.42 vs. `08` guarded `19.44`) | `ROUGE-2: 7.53` | `ROUGE-L: 17.91` | `chrF++: 24.69` | `repeat_3gram: 0.00%` | **`ungrounded_cap_entity: 20.08%`** (vs. `12.42%` in `08`).
  - **ASR-normalized:** `ROUGE-1: 19.21` (+0.75 vs. `08` guarded `18.46`) | `ROUGE-2: 6.74` | `ROUGE-L: 17.11` | `chrF++: 24.39` | `repeat_3gram: 0.13%` | **`ungrounded_cap_entity: 25.50%`** (vs. `12.02%` in `08`).
  - **Calibrated Whisper Noise (`28.41%` WER / `4.63%` CER):** `ROUGE-1: 16.19` | `ROUGE-2: 4.95` | `ROUGE-L: 14.34` | `chrF++: 23.08` | `repeat_3gram: 0.13%` | **`ungrounded_cap_entity: 32.10%`**.
- **Conclusion:** While noise-aware training slightly raised ROUGE-1/2/L on clean/ASR inputs and drove 3-gram repetition to `0.00%–0.13%`, training on 28.4% WER corrupted inputs caused mBART to guess/hallucinate capitalized entities at nearly double the rate (`20.08%–32.10%` vs. `12.02%–13.47%` in `08`). We preserve `artifacts/models/mbart_noise_aware_om` as an experimental artifact, **retain `08`'s `mbart_lora_om` as the default summarizer**, and proceed to **Priority 1 (Whisper ASR improvement on `Sagalee dev`)** and **Priority 4 (BBC/VOA end-to-end broadcast evaluation)** per [ENGINEERING_STRATEGY.md](ENGINEERING_STRATEGY.md).

---

## Decision 11: Locked Full `Sagalee dev` Baseline (`11_whisper_dev_baseline`, `n=2,387`)
- **Purpose:** Replace the speaker/dialect-skewed first-250 `dev` slice (`2` of `12` speakers) with an apples-to-apples baseline on **full `Sagalee dev`** (`n=2,387`, `12` speakers, `4` dialects, `27,880` ref words) under identical conditions (`language="so"`, `task="transcribe"`, greedy `num_beams=1`, `normalize_qubee_asr`), while preserving `Sagalee test` (`27.77%` WER / `5.99%` CER) untouched.
- **Zero-Shot `openai/whisper-small` (`language="so"`):** **`124.01%` WER / `101.12%` CER** (`0` word hits; outputs Arabic script even with `language="so"`).
- **Fine-Tuned `checkpoint-2000` (`language="so"`):** **`32.14%` WER / `7.25%` CER** (`6.92%` spaceless CER), `7,239` subs (`80.8%` of errors), `1,031` vowel-length-only 1-to-1 subs (`30.1%`), **`39` `hin-` negation deletions** (`21` prefix + `18` standalone).
- **Dialect Breakdown (`checkpoint-2000`):** `Wallagga-Maccaa` (`n=2,149`): `31.94%` WER; `Giddugala (Shawaa)` (`n=106`): `23.70%` WER; **`Giddugala/Shawaa-Tuulama` (`n=106`): `46.86%` WER**; `Arsii-Baale` (`n=26`): `27.62%` WER.

---

## Decision 12: W-Exp 1 Beam-Search Diagnostic (`12_whisper_beam_eval`) — Adopt `num_beams=4` as the Decoding Baseline
- **Research question:** Does `checkpoint-2000` already rank the correct Oromo words highly enough that a wider search (beam search) recovers them, without retraining?
- **Setup:** `checkpoint-2000`, full `Sagalee dev` (`n=2,387`, `27,880` ref words), `language="so"`, `task="transcribe"`, `max_new_tokens=225`, `normalize_qubee_asr`. Only the decoding strategy changed vs. Decision 11. Results: [sagalee_dev_beam_search.json](../artifacts/metrics/whisper/sagalee_dev_beam_search.json).

| Metric | Greedy (Decision 11) | `num_beams=4` | `num_beams=5` + `no_repeat_ngram_size=3` |
| :--- | :---: | :---: | :---: |
| WER | `32.14%` | **`29.57%`** | `30.90%` |
| CER / spaceless CER | `7.25%` / `6.92%` | **`6.44%` / `6.23%`** | `6.70%` / `6.48%` |
| Subs / Dels / Ins | `7,239` / `786` / `935` | `6,760` / `732` / `752` | `7,097` / `762` / `755` |
| 1-to-1 subs (total) | `3,428` | `3,437` | `3,527` |
| Vowel-length-only subs | `1,031` | `1,058` | `1,088` |
| `hin-` deletions | `39` | `40` | `37` |
| 3-gram repetition | — | `0.54%` | `0.04%` |
| `Giddugala/Shawaa-Tuulama` WER (`n=106`) | `46.86%` | `45.64%` | `45.90%` |
| Runtime (T4) | — | `1,017 s` | `1,217 s` |

- **Findings:**
  1. `num_beams=4` gives a free `-2.57` pt WER / `-0.81` pt CER gain. The gain comes from fewer insertions (`-183`) and fewer multi-word garbled spans, **not** from fixing word identity: 1-to-1 substitutions are unchanged (`3,428 -> 3,437`).
  2. **Decoding does not fix the meaning-critical errors.** Vowel-length slips (`1,031 -> 1,058`) and `hin-` deletions (`39 -> 40`) are flat, and the weakest dialect barely moves (`46.86% -> 45.64%`). These errors live in the model weights / decoder prior, not in the search.
  3. `num_beams=5 + no_repeat_ngram_size=3` is worse than `num_beams=4` despite near-zero repetition. Two variables changed at once, so the cause is unattributed (hypothesis: `no_repeat_ngram_size=3` blocks legitimate Oromo repetitions).
  4. Several top confusions are bidirectional or orthographic variants (`keessa ↔ keessaa`, `kun ↔ kuni`, `tahe -> ta'e`, `yookiin -> ykn`). Hypothesis (untested): part of this residual error is reference-spelling inconsistency in `Sagalee`, not model error.
- **Decision:** The current best configuration is **`checkpoint-2000` + `num_beams=4` (`29.57%` dev WER / `6.44%` CER)**. All future Whisper experiments are compared against this decoding baseline. Vowel length, `hin-` negation, and dialect variation require model-level changes (training / language-token experiments), not decoding changes.
- **Limitation:** Notebook 12 saved aggregate metrics only, not per-clip predictions, so beam-vs-greedy examples cannot be inspected without re-running.

---

## Decision 13: Stage 2 Summarization Audit — Task Mismatch & Input Truncation Are the Bottlenecks, Re-Check Decision 10
- **Scope:** Re-analysis of notebooks `06`–`10` plus new local measurements on the official `XL-Sum v2.0` Oromo files (same normalizers and `rouge_score` package as the notebooks; no model re-run). Full report with figures: [SUMMARIZATION_ANALYSIS.md](SUMMARIZATION_ANALYSIS.md). Data: [summarization_data_audit.json](../artifacts/metrics/mbart/summarization_data_audit.json).
- **Findings (`XL-Sum test`, `n=757`):**
  1. **Title-copy baseline beats every model:** title as summary = ROUGE-1/2/L **`24.23` / `10.21` / `22.15`** vs. `08` guarded `19.44` / `7.38` / `17.66`, although `08` receives the title as input. Lead-1 = `12.52`, Lead-2 = `13.62` (the model does beat lead copying). The published mT5 `18.70` used text-only input, so our "on par" comparison is not like-for-like. Broadcasts have no title; title-free performance is **untested**.
  2. **Truncation:** mBART-50 tokenizes Oromo at `2.79` tokens/word; median test input `876` tokens. **`86.1%`** of test inputs exceed `max_length=512` (train: `86.5%`); the model sees **`60%`** of an article on average (`88%` at `1024`).
  3. **Weak hallucination metric:** `ungrounded_cap_entity_pct` is a per-summary flag (≥1 capitalized non-initial word >3 letters absent verbatim from the source). Human references fail it **`58.4%`** of the time (`41.7%` with 5-letter prefix matching for suffixes); references average `42.8%` novel words. Our `08` model is far more extractive than its targets (high lead copy `55.2%` vs. references `0.8%`).
  4. **Invalid comparison:** `08` (`16.49`) vs. `10` (`16.19`) "simulated Whisper noise" scores come from different noise generators (notebook `09` vs. calibrated `10`) and are not comparable.
  5. **Output shape:** `88.0%` of references are one sentence (median `19` words). Sentence-to-bullet formatting (Decision 07) yields a single bullet.
- **Decision:**
  - Keep `08` + guarded decoding as the default summarizer for now.
  - Treat Decision 10's rejection of the noise-aware adapter as **provisional** until faithfulness is checked with a better method (manual audit of flagged cases or entity-level matching).
  - Rank Stage 2 bottlenecks as:
    1. Task/data mismatch: one-sentence, titled, written news vs. bulleted, untitled, spoken broadcast.
    2. Input truncation.
    3. Evaluation blind spots: only 10 of 757 predictions saved, weak faithfulness metric, no title-free or broadcast evaluation.
    4. Upstream ASR noise.
    5. Untested model choices (`sw_KE` proxy, LoRA capacity).

---

## Decision 14: Continued LoRA Training (`15_whisper_lora_continue`) — New Whisper Best `26.54%` Dev WER
- **Setup:** Resumed `checkpoint-2000` for `+1,000` steps (same LoRA `r=16` on `q/k/v/out_proj`, effective batch `32`, `2× T4`). The original checkpoint had no optimizer state, so the LR restarted at the value the original schedule had reached (`3.51e-4`, `50` warm-up steps) and decayed linearly to `0`. Checkpoints every `250` steps were scored with greedy decoding on a fixed `300`-clip dev subset (`150` seen + `150` unseen sentences, all `12` speakers). The best checkpoint (`checkpoint-1000`) was then scored on the full `Sagalee dev` set. Training took `2 h 10 min`. Results: [continued_dev_results.json](../artifacts/metrics/whisper/continued_dev_results.json), per-clip predictions: [continued_dev_predictions.csv](../artifacts/metrics/whisper/continued_dev_predictions.csv), per-clip comparison: [continued_vs_ckpt2000_per_clip.json](../artifacts/metrics/whisper/continued_vs_ckpt2000_per_clip.json), adapter: `artifacts/models/whisper_lora_om_continued/`.

| Full `Sagalee dev` WER | `checkpoint-2000` | Continued (`+1,000`) | Change |
| :--- | :--- | :--- | :--- |
| Overall, `num_beams=4` (`n=2,387`) | `29.57%` | **`26.54%`** | `-3.03` |
| Overall CER, `num_beams=4` | `6.44%` | **`5.75%`** | `-0.69` |
| Seen sentences, `num_beams=4` (`n=1,872`) | `28.27%` | `25.01%` | `-3.26` |
| Unseen sentences, `num_beams=4` (`n=503`) | `33.14%` | `30.73%` | `-2.41` |
| Overall, greedy | `32.14%` | `27.86%` | `-4.28` |
| `Giddugala/Shawaa-Tuulama`, `num_beams=4` (`n=106`) | `45.64%` | `41.97%` | `-3.67` |
| `Arsii-Baale`, `num_beams=4` (`n=26`) | `19.34%` | `19.89%` | `+0.55` (small sample) |
| Vowel-length-only substitutions, `num_beams=4` | `1,058` | `1,053` | flat |

![Continued training curves](figures/asr_research/fig5_continued_training_curves.png)
![Before vs after](figures/asr_research/fig6_continued_before_after.png)

- **Findings:**
  1. **The gain is generalization, not memorization.** Unseen-sentence WER fell `2.41` pts, close to the seen-sentence gain (`3.26`). Per clip (beam 4): `861` improved, `371` got worse, `1,155` unchanged.
  2. **Not converged.** Subset WER was still falling at the last checkpoint (`34.31 -> 30.63`), with LR already decayed to `0`. More training would likely help.
  3. **Vowel length is untouched by more training.** About `1,050` vowel-length-only slips in both runs. The gain came from fewer other lexical substitutions. Vowel length needs a different fix (model capacity, data, or an LM).
  4. Beam 4 still adds `~1.3` pts over greedy, less than before (`2.57`), as the model gets stronger.
- **Decision:** New Whisper best configuration is **continued `checkpoint-1000` + `num_beams=4` (`26.54%` dev WER / `5.75%` CER)**. This closes LoRA-on-attention work for this architecture. Full fine-tuning of `whisper-small` is the next ASR step, deferred until after the proposal ([ENGINEERING_STRATEGY.md](ENGINEERING_STRATEGY.md), item 8).
- **Limitation:** The step-0 subset WER (`34.31%`) differs from the full-dev number because it is a different, speaker-balanced subset; subset numbers are only for comparing checkpoints within this run. `Sagalee test` has not been re-scored with this adapter.
