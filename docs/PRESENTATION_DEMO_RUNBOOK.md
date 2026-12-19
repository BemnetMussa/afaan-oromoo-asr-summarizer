# Monday Presentation & Live Demo Runbook

Use this alongside [presentation.html](../presentation.html) (press **`N`** to toggle speaker notes, **Arrow keys** to navigate, **Print / Save PDF** for a backup PDF).

---

## 1. Pre-Presentation Checklist (30 Minutes Before)

1. **Open the Slide Deck:**
   - Open `presentation.html` in Chrome/Firefox (all figures load from `docs/figures/`).
   - Export a backup PDF via **Print / Save PDF** (`Ctrl+P` → Save as PDF) just in case.
2. **Prepare the Live Demo (`app.py`):**
   - **Option A — Local (with your Python venv that has `streamlit`, `torch`, `transformers`, `peft`):**
     ```bash
     streamlit run app.py
     ```
     *Note:* Pre-run one clip before presenting so `@st.cache_resource` already has Whisper + the summarizer loaded in memory!
   - **Option B — Kaggle 2×T4 + Pinggy Tunnel:**
     - Run [notebooks/21_streamlit_live_demo/21_streamlit_live_demo.ipynb](../notebooks/21_streamlit_live_demo/21_streamlit_live_demo.ipynb) and keep the Pinggy URL open in a browser tab.
3. **Prepare a Backup Audio Clip:**
   - Have at least one short Afaan Oromoo `.wav` or `.mp3` clip (15–45 seconds) ready on disk in case live microphone permissions or Wi-Fi act up.

---

## 2. Live Demo Script (2–3 Minutes)

1. **Show the Sidebar Configuration (`app.py`):**
   - Point out `artifacts/models/whisper_lora_om_continued` (14 MB LoRA adapter).
   - Show the **Summarizer backbone** selector: `mBART-50 Title-Free` vs. `AfriTeVa V2 Base (Oromo-Pretrained)`.
2. **Run Audio → Transcript + Summary:**
   - Upload or select your sample audio clip (or use live mic if tested).
   - Point out the **Qubee script-purity check** and **per-stage latency** (on T4, ~12.4 s ASR + 1.8 s summarization for 215 s audio).
   - Show the **deduplicated bulleted summary**.
3. **Show the Contrast (Optional if time allows):**
   - Toggle **Faithfulness beam reranking** / **Person/title prior penalty** in the sidebar to show how you actively addressed the entity-hallucination problem.
   - Switch to the **Evaluation Metrics** tab to show the Sagalee & XL-Sum tables and BPE fertility comparison inside the app.

---

## 3. Anticipated Q&A (Paper-Backed Answers)

**Q1: Why didn't you train Whisper and mBART end-to-end instead of a 2-stage cascade?**
> No public Afaan Oromoo dataset pairs broadcast audio with reference summaries. A cascade lets Stage 1 train on **Sagalee** (~100h speech) and Stage 2 train on **XL-Sum Oromo** (6,063 BBC article-summary pairs), while letting us audit and swap each stage independently (e.g., swapping `mBART-50` for `AfriTeVa V2 Base`).

**Q2: Why use Somali (`so`) as the Whisper language token and Swahili (`sw_KE`) for mBART-50?**
> Neither Whisper nor mBART-50 has an Oromo language code. Zero-shot Whisper without a Latin-script anchor outputs Arabic, Hebrew, or Sinhala scripts (124.01% WER on Sagalee dev). Somali is a related Cushitic language in Latin script, so `language="so"` steers decoding toward Latin characters while LoRA learns Oromo.

**Q3: Why is your Sagalee test WER (23.29%) higher than Sagalee's published Whisper-large-v3 (10.82%)?**
> Sagalee's 10.82% result fully fine-tunes Whisper-large-v3 (**1.55B parameters**) for 15 epochs. Our `Whisper-LoRA (3k)` adapts Whisper-small (244M) by updating only **1.4% of weights (3.5M params)** for ~2 passes on free 2×T4 GPUs—and still beats published full fine-tuning of Whisper-small on WAXAL (24.6% WER).

**Q4: What is the #1 remaining error in ASR, and why didn't beam search fix it?**
> **Phonemic vowel-length slips** (*keessa* vs. *keessaa*) account for **31.6%** (1,053 / 3,333) of 1-to-1 dev substitutions, alongside **50 *hin-* negation deletions**. Neither 4-beam decoding nor +1,000 LoRA steps reduced the vowel-length share, and native letter-level `MMS-1B` also has 26.3% vowel-length slips—proving the bottleneck is acoustic-subword modeling, not search.

**Q5: Why did `mBART-50 (Title-trained)` drop from 19.46 to 11.32 ROUGE-1 when you removed titles?**
> With titles present, `mBART-50` leaned on the title (a trivial "copy the title" baseline gets 24.23 ROUGE-1). Real radio broadcasts have **no titles**. Without them, title-trained `mBART-50` fell back to copying the article's opening sentence **55.5%** of the time. Extending context from 512 to 1,024 tokens left ROUGE-1 flat (11.35 vs. 11.32), confirming title dependence—not truncation—was the cause.

**Q6: Why did `AfriTeVa V2 Base` beat `mBART-50` without titles, and what's still missing?**
> `AfriTeVa V2 Base` is pretrained on African languages including Oromo, whereas `mBART-50` is not. Under the exact same title-free LoRA setup, `AfriTeVa V2 Base` jumped untitled ROUGE-1 from 11.75 to **15.01** and cut opening copying to **3.4%**, beating Lead-1 (12.52) and Lead-2 (13.62). The remaining bottleneck is **entity grounding** (31.2% unsupported-entity flags on bullets), which we target with faithfulness-constrained decoding.
