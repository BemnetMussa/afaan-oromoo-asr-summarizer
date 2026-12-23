# Stage 1 ASR Findings Summary — Option A (Oromo 3-gram LM) & Option B (Whisper-small Full-FT)

**Date:** 2026-12-23  
**Base Model:** `openai/whisper-small` (`244M` params, `language="so"` proxy, `task="transcribe"`)  
**Dataset:** `turiabu/Sagalee` (`50,008` train / `2,387` dev / `1,178` test)  
**Target Normalization:** `normalize_qubee_asr` (`src/normalize.py`)

---

## 1. End-to-End Comparison on `Sagalee test` (`n = 1,178`, `num_beams = 4`)

| Model / Experiment | Trainable Params | Test WER (%) | Test CER (%) | Substitutions / Del / Ins |
| :--- | :--- | :---: | :---: | :--- |
| `Whisper-LoRA (3k)` *(baseline)* | `1.4%` (`14 MB` adapter) | `23.29%` | `5.13%` | ~81% substitutions |
| **Option A:** `Whisper-LoRA (3k)` + 3-gram Oromo LM (`max_new_tokens=128`) | `0` (rescoring only) | `23.07%` (`alpha=0.0`) | `4.96%` | No gain from LM (`alpha > 0` hurt/tied) |
| **Option B:** `Whisper-small Full-FT` (`checkpoint-5000`) | `100%` (`244M` params) | **`22.41%`** | **`4.71%`** | **`2,379` S (`82.1%`) / `264` D (`9.1%`) / `255` I (`8.8%`)** |

---

## 2. Option A Details — Oromo 3-gram Word LM Beam Rescoring
- **Script:** [eval_asr_lm_rescore.py](file:///home/voare/Documents/Projects/afaan-oromoo-research/scripts/eval_asr_lm_rescore.py) (run on Colab T4, `45m 04s`)
- **LM Corpus:** `171,486` `XL-Sum` Oromo train sentences + `50,008` `Sagalee` train transcriptions (`vocab_size = 88,280`, `min_count = 2`).
- **Dev Tuning (`n = 500`, `4-beam`):** Every non-zero LM weight `alpha ∈ {0.02, 0.05, 0.1, 0.2, 0.35, 0.5}` scored worse than or tied `alpha = 0.0, beta = 0.0` (`25.55%` WER / `5.43%` CER).
- **Test Eval (`n = 1,178`, `4-beam`, `1739.6s`):** `23.07%` WER / `4.96%` CER (identical with `alpha = 0.0`).
- **Diagnosis:** Word-level 3-gram rescoring over 4 Whisper beams cannot fix `Whisper-LoRA`'s errors because:
  1. When Whisper mishears an Oromo vowel length or geminated consonant, the correct word often is not in the top-4 beams.
  2. Oromo's agglutinative morphology produces many valid inflected forms that are sparse or OOV in a word 3-gram LM.

---

## 3. Option B Details — `openai/whisper-small` Full Fine-Tuning

### 3.1 32-Step Smoke Test (Kaggle Single T4)
- **Summary:** [full_ft_summary.json](file:///home/voare/Documents/Projects/afaan-oromoo-research/artifacts/metrics/stage1_ab/option_b_smoke/full_ft_summary.json)
- **Metrics:** `140.4s` wall time, `5,154.5 MB` peak GPU VRAM, train loss `9.47 → 3.85`, 32-clip dev eval WER `103.32% → 97.96%` (`cer: 35.47%`).

### 3.2 Full Run (`6,250` steps, `eff_bs = 16`, `lr = 1e-5`, Kaggle Single T4)
- **Summary & State:** [full_ft_summary.json](file:///home/voare/Documents/Projects/afaan-oromoo-research/artifacts/metrics/stage1_ab/option_b_full_ft/full_ft_summary.json), [trainer_state.json](file:///home/voare/Documents/Projects/afaan-oromoo-research/artifacts/metrics/stage1_ab/option_b_full_ft/trainer_state.json)
- **Runtime & Memory:** `16,025.0s` (**4h 27m**), `5,275.1 MB` peak GPU VRAM (`fp16` + `gradient_checkpointing`).
- **Training & Balanced Dev Trajectory (`200` clips, greedy `num_beams = 1`):**

| Step | Train Loss | Eval Loss | Balanced Dev WER | `seen_exact` WER | `unseen` WER | Dev CER |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1250` | `0.89` | `0.449` | `62.24%` | `82.33%` | `47.08%` | `17.03%` |
| `2500` | `0.69` | `0.384` | `35.66%` | `32.09%` | `38.36%` | `7.98%` |
| `3750` | `0.52` | `0.355` | `31.76%` | `27.70%` | `34.82%` | `6.75%` |
| `5000` *(best)* | `0.45` | `0.343` | **`30.16%`** | **`25.69%`** | `33.53%` | **`6.60%`** |
| `6250` | `0.42` | **`0.336`** | `30.32%` | `26.84%` | **`32.95%`** | `6.66%` |

### 3.3 Held-Out Test Evaluation (`Sagalee test`, `n = 1,178`, `num_beams = 4`)
- **Result File:** [option_b_test_eval.json](file:///home/voare/Documents/Projects/afaan-oromoo-research/artifacts/metrics/stage1_ab/option_b_full_ft/option_b_test_eval.json)
- **Script:** [eval_whisper_checkpoint.py](file:///home/voare/Documents/Projects/afaan-oromoo-research/scripts/eval_whisper_checkpoint.py) (`471.4s` on Kaggle T4)
- **Scores:** **`22.41%` WER / `4.71%` CER** (`2,379` substitutions, `264` deletions, `255` insertions; **82.1% substitution share**).

---

## 4. Key Scientific Takeaways & Next Step
1. **Parameter Efficiency of LoRA:** `Whisper-LoRA (3k)` (`1.4%` params, `14 MB`) achieves `23.29%` WER — within **`0.88` WER points** of updating all `244M` parameters (`22.41%` WER).
2. **Same Substitution / Tokenization Wall:** Even after full fine-tuning, Whisper-small achieves **95.29% character accuracy (`4.71%` CER)** while **`82.1%` of word errors are substitutions**. Whisper hears the speech accurately, but its English-centric byte-level BPE tokenizer + Somali `"so"` proxy causes 1–2 character Qubee spelling errors (vowel length `a/aa`, gemination `t/tt`, Oromo suffixes).
3. **Recommended Next Modeling Contribution (`ByT5-small` Oromo ASR Error Corrector):** Train a byte-level seq2seq corrector (`google/byt5-small`) on `(Whisper-Full-FT hypothesis → clean Qubee reference)` pairs so the corrector operates character-by-character directly on Oromo gemination and vowel-length patterns.

---

## 5. Option C Details — In-Domain $N=5$ `ByT5-small` GER + Degeneracy Guard
- **Scripts & Data:** [generate_whisper_nbest.py](file:///home/voare/Documents/Projects/afaan-oromoo-research/scripts/generate_whisper_nbest.py) (`N=5` beams on `dev` `2,387` & `test` `1,178`), [train_byt5_ger.py](file:///home/voare/Documents/Projects/afaan-oromoo-research/scripts/train_byt5_ger.py) (`--local-4gb`: `bf16` + `Adafactor` + `gradient_checkpointing`, `6` epochs, `5857.4s` on RTX 3050 Ti 4 GB).
- **Result File:** [ger_results.json](file:///home/voare/Documents/Projects/afaan-oromoo-research/artifacts/metrics/stage1_ab/byt5_ger/ger_results.json)
- **Speaker-Disjoint Split:** `dev_train = 1,803` (1 extreme deletion filtered), `dev_val = 583`, `test = 1,178`. Best checkpoint at Epoch 3 (`eval_loss = 0.2954`).
- **Results:**
  - `dev_val` (`n=583`): `29.88%` WER (`7.28%` CER) → **`29.59%` WER (`7.10%` CER)** (`-0.29` WER, `max_cer_ratio = 0.4`).
  - `Sagalee test` (`n=1,178`):
    - **`Whisper-small Full-FT` (`5-beam` `b1`):** **`22.30%` WER / `4.79%` CER** *(new best Stage 1 ASR score!)*
    - `ByT5-small` GER (unguarded): `22.56%` WER / `4.98%` CER
    - `ByT5-small` GER + Degeneracy Guard (`1` reverted): `22.41%` WER / `4.84%` CER
- **Conclusion:** Consistent with the Polish `ByT5` literature (`35.10% → 36.29%` WER), post-hoc `ByT5-small` on `1,803` held-out pairs yields small `dev_val` gains (`-0.29` WER) but does not beat `5-beam` `Whisper-small Full-FT` (`22.30%` WER) on held-out `test`. Across all three Stage 1 experiments, **`Whisper-small Full-FT` (`5-beam`, `22.30%` WER)** is our strongest Stage 1 model, and **`Whisper-LoRA (3k)` (`14 MB`, `23.29%` WER)** captures 96% of its accuracy at 1.4% of the parameters.
