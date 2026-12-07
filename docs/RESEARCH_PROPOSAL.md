# Group 7 Research Proposal: Speech-to-Text & Automatic Transcript Summarizer for Afaan Oromoo Broadcasts

## 1. Problem Statement & Objective
Afaan Oromoo is a widely spoken Cushitic language written in the Latin-based **Qubee** orthography, yet it remains severely low-resource in end-to-end speech-to-summary systems. Radio and news broadcasts (e.g., BBC Afaan Oromoo, VOA, OBN) produce hours of daily spoken content with no automated transcription or summarization tooling.

**Objective:** Build and evaluate an end-to-end pipeline that:
1. Transcribes Afaan Oromoo broadcast audio into normalized Qubee text using a fine-tuned **Whisper** ASR model.
2. Summarizes the transcript into concise bulleted points using a fine-tuned **mBART** sequence-to-sequence model.
3. Quantifies how **Qubee normalization**, **subword tokenization**, and **ASR errors** affect downstream summarization quality, delivered via an interactive **Streamlit** dashboard.

## 2. Benchmarks & Datasets
| Stage | Dataset | Purpose |
| :--- | :--- | :--- |
| **ASR Training / Adaptation** | `turiabu/Sagalee` (~100h crowdsourced Oromo speech) | Domain & acoustic adaptation (published Whisper baseline: **10.82% WER**) |
| **ASR Standard Benchmark** | `google/fleurs` (`om_et`) | Standardized zero-shot vs. fine-tuned WER / CER evaluation |
| **Summarization** | `csebuetnlp/xlsum` (`oromo`, ~5.7k BBC pairs) | Fine-tuning & evaluating abstractive news summarization (ROUGE / chrF++) |
| **Broadcast Validation** | Real radio/news audio clips (BBC / VOA Afaan Oromoo) | Out-of-domain live demo & qualitative error analysis |

## 3. System Architecture
```
[Broadcast Audio (.wav/.mp3)]
        │
        ▼
[1. Audio Preprocessing (Torchaudio)]
   • Resample to 16 kHz mono, segment long audio into ≤30s chunks
        │
        ▼
[2. Speech-to-Text (Whisper + PEFT/LoRA, language="om")]
   • Raw Afaan Oromoo transcript
        │
        ▼
[3. Qubee Text Normalization]
   • Standardize hudhaa apostrophes (' / ’ / `), strip broadcast noise,
     preserve gemination (bb, dd, ...) & long vowels (aa, ee, ...)
        │
        ▼
[4. Abstractive Summarization (mBART)]
   • Generate concise bulleted summary
        │
        ▼
[5. Streamlit Dashboard]
   • Live audio transcription & summarization + tokenizer & training metrics
```

## 4. Methodology & Pipeline Stages
1. **Data Collection:** Load `google/fleurs` (`om_et`), `csebuetnlp/xlsum` (`oromo`), and `turiabu/Sagalee` via Hugging Face `datasets`.
2. **Qubee Normalization & Cleaning:** Standardize glottal stop (`hudhaa`) characters, normalize whitespace/punctuation, preserve phonemic vowel/consonant length, and clean broadcast artifacts.
3. **Subword Tokenization:** Train a custom Afaan Oromoo BPE tokenizer (`tokenizers`) and compare **token fertility** (tokens/word) against Whisper and mBART tokenizers on agglutinative words.
4. **Model Adaptation (Week 2):** LoRA fine-tuning of `openai/whisper-small` (ASR) and `facebook/mbart-large-50-many-to-many-mmt` (summarization) using Hugging Face `Trainer`, logging to TensorBoard.
5. **Evaluation & Ablation:**
   - **ASR:** WER & CER (Zero-Shot Whisper vs. Fine-Tuned Whisper).
   - **Summarization:** ROUGE-1, ROUGE-2, ROUGE-L, chrF++.
   - **Cascade Error Analysis:** Compare Oracle (clean text) vs. Zero-Shot ASR vs. Fine-Tuned ASR summaries, plus qualitative morphological error analysis.
6. **System Deployment:** Interactive **Streamlit** UI for live audio upload, transcription, bulleted summarization, and tokenizer inspection.
