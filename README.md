# Afaan Oromoo Broadcast ASR & Summarizer

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/🤗-Transformers%20%7C%20PEFT-yellow.svg)](https://huggingface.co/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end **Speech-to-Text (ASR) and Abstractive Summarization** pipeline for **Afaan Oromoo** radio and news broadcasts. The system transcribes broadcast audio with a LoRA-adapted **Whisper** model, applies **Qubee** orthographic normalization, and generates concise bulleted summaries using **mBART-50**, served through an interactive **Streamlit** dashboard.

---

## Architecture

```text
Broadcast Audio (.wav / .mp3)
       │
       ▼
[1. Audio Preprocessing — src/audio.py]
   • Resample (24/48 kHz → 16 kHz mono), peak-normalize, chunk ≤30s
       │
       ▼
[2. Speech-to-Text — Whisper-small + PEFT/LoRA]
   • Adapted on turiabu/Sagalee (~100h multi-dialect Oromo speech)
       │
       ▼
[3. Qubee Text Normalization — src/normalize.py]
   • Unify hudhaa apostrophes (' / ’ / ` / ʼ → ')
   • Preserve phonemic vowel length (aa, ee, ii, oo, uu) & gemination
   • Strip URLs, HTML, and non-speech broadcast tags
       │
       ▼
[4. Abstractive Summarization — mBART-50 + PEFT/LoRA]
   • Fine-tuned on csebuetnlp/xlsum (oromo) → concise bulleted summaries
       │
       ▼
[5. Interactive Dashboard — Streamlit]
   • Live transcription, raw vs. normalized diff, bulleted summary & tokenizer view
```

---

## Repository Structure

```text
afaan-oromoo-asr-summarizer/
├── artifacts/
│   └── tokenizers/
│       └── afaan_oromoo_bpe_12k.json   # Custom 12k-vocab Afaan Oromoo BPE tokenizer
├── docs/
│   ├── DECISIONS.md                    # Empirical findings & engineering decision log
│   ├── RESEARCH_PROPOSAL.md            # Methodology, benchmarks & evaluation design
│   ├── REQUIREMENTS.md                 # Project specification & delivery checklist
│   └── ROADMAP.md                      # 6-step execution plan
├── notebooks/
│   ├── 01_asr_eda/                     # Audio duration, splits & character audit
│   ├── 02_asr_data_prep/               # Anomaly audit & Qubee cleaning verification
│   ├── 03_bpe_tokenizer/               # Custom BPE training & token fertility analysis
│   └── 04_whisper_baseline/            # Zero-shot Whisper WER/CER evaluation
├── src/
│   ├── __init__.py
│   ├── audio.py                        # 16 kHz mono resampling & ≤30s chunking
│   └── normalize.py                    # Qubee normalizer (text & ASR scoring modes)
├── LICENSE
├── README.md
└── requirements.txt
```

---

## Datasets & Benchmarks

| Stage | Dataset | Split Sizes | Role |
| :--- | :--- | :--- | :--- |
| **ASR Training** | [`turiabu/Sagalee`](https://huggingface.co/datasets/turiabu/Sagalee) | 50,008 train / 2,387 dev / 1,178 test | Domain & acoustic adaptation (~100h, 24 kHz → 16 kHz) |
| **ASR External Eval** | [`google/fleurs`](https://huggingface.co/datasets/google/fleurs) (`om_et`) | 1,701 train / 19 val / 41 test | Standardized zero-shot vs. fine-tuned WER / CER |
| **Summarization** | [`csebuetnlp/xlsum`](https://huggingface.co/datasets/csebuetnlp/xlsum) (`oromo`) | 6,063 train / 757 val / 757 test | BBC Afaan Oromoo abstractive news summarization |

### Evaluation Results *(In Progress)*

| Model / Stage | Dataset | Metric | Score |
| :--- | :--- | :--- | :--- |
| Whisper-small (Zero-Shot) | `Sagalee` test (`n=1,178`) | WER / CER | **236.00%** / **102.84%** *(script mismatch)* |
| Whisper-small (Zero-Shot) | `FLEURS` `om_et` test (`n=41`) | WER / CER | **150.42%** / **86.62%** *(script mismatch)* |
| Whisper-small + LoRA (`ckpt-2000`) | `Sagalee` test (`n=1,178`) | WER / CER | **27.77%** / **5.99%** |
| Whisper-small + LoRA (`ckpt-2000`) | `FLEURS` `om_et` test (`n=41`) | WER / CER | **68.68%** / **19.66%** |
| mBART-50 (Zero-Shot, Clean) | `XL-Sum` `oromo` test (`n=757`) | ROUGE-1 / ROUGE-L / chrF++ | 0.55 / 0.54 / 8.73 |
| mBART-50 + LoRA (Clean) | `XL-Sum` `oromo` test (`n=757`) | ROUGE-1 / ROUGE-L / chrF++ | **18.04** / **16.32** / **23.53** |
| mBART-50 + LoRA (ASR-Style) | `XL-Sum` `oromo` test (`n=757`) | ROUGE-1 / ROUGE-L / chrF++ | **16.83** / **14.83** / **23.68** |

---

## Quickstart

```bash
git clone https://github.com/BemnetMussa/afaan-oromoo-asr-summarizer.git
cd afaan-oromoo-asr-summarizer
pip install -r requirements.txt
```

### Example: Qubee Normalization

```python
from src.normalize import normalize_qubee_text, normalize_qubee_asr

raw = "Ka’uun fi dandaʼan: [muuziqaa] https://bbc.com/afaanoromoo ‘addunyaa’"
print(normalize_qubee_text(raw))
# -> Ka'uun fi danda'an: 'addunyaa'

print(normalize_qubee_asr(raw))
# -> ka'uun fi danda'an addunyaa
```
