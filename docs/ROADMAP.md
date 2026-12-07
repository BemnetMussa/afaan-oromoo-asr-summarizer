# Project Execution Roadmap

**Policy:** Every step below is designed to satisfy [REQUIREMENTS.md](file:///home/voare/Documents/Projects/afaan-oromoo-asr-summarizer/docs/REQUIREMENTS.md) cleanly and on schedule.

---

## Locked 6-Step Plan

| Step | Focus | Key Output | Demo Artifact |
| :--- | :--- | :--- | :--- |
| **1. Data Inspection & Collection** | Inspect `google/fleurs` (`om_et`), `turiabu/Sagalee`, `csebuetnlp/xlsum` (`oromo`) + collect 3–5 BBC/VOA broadcast clips | Verified data loaders & local sample cache | — |
| **2. Qubee Normalization & Audio Prep** | `src/normalize.py` (*hudhaa*, noise/HTML stripping, gemination/long vowel preservation) + `src/audio.py` (16 kHz mono, $\le 30\text{s}$ chunks) | Clean corpus & audio chunks | **Demo #1:** Raw vs. normalized text comparison |
| **3. Subword Tokenization** | `src/tokenizer.py` — train custom Afaan Oromoo BPE tokenizer (`tokenizers`) & compare fertility vs. Whisper/mBART | Custom BPE tokenizer + fertility report | **Demo #2:** Token split visualization |
| **4. Zero-Shot Baselines** | Evaluate zero-shot `whisper-small` (WER/CER) and `mbart-large-50` (ROUGE/BLEU/chrF++) locally | Baseline benchmark numbers | — |
| **5. LoRA Fine-Tuning & Evaluation** | Fine-tune Whisper & mBART with PEFT/LoRA on Colab/Kaggle (16 GB T4), log TensorBoard, run post-training & morphological error analysis | LoRA adapters + evaluation report | **Demo #3 & #4:** TensorBoard curves + Before/After metrics |
| **6. Streamlit Dashboard** | `app.py` — interactive UI for audio upload/selection, live transcription, Qubee normalization diff, bulleted summary, & tokenizer view | Working web app | **Demo #5:** Live instructor testing UI |
