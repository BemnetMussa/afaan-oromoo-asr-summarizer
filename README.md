# Group 7: Speech-to-Text & Automatic Transcript Summarizer for Afaan Oromoo Broadcasts

NLP Course Final Practical Project (Academic Year 2026)

## Specification (from `docs/NLP_Group_Project_Assignments.docx`)

- **Group:** Group 07
- **Language Focus:** Afaan Oromoo
- **Project Objective:** Build a speech recognition and summarization pipeline that transcribes audio clips from radio/news broadcasts and produces concise bulleted text summaries.
- **Required Stack & Methods:** Whisper (fine-tuned), mBART, PyTorch, Torchaudio, Streamlit dashboard.

## Required End-to-End Pipeline Stages

1. **Data Collection:** Scrape news archives, audio broadcasts, Telegram channels, or official repositories; source local benchmarks from EthioNLP / Hugging Face.
2. **Normalization & Cleaning:** Latin Qubee normalization for Afaan Oromoo, noise stripping, code-switching handling, and text/audio formatting.
3. **Tokenization:** Train a custom BPE / WordPiece tokenizer or extend/analyze vocabulary of pre-trained backbones.
4. **Fine-Tuning & Adaptation:** Parameter-Efficient Fine-Tuning (PEFT/LoRA) or seq2seq/ASR fine-tuning using Hugging Face Trainer or PyTorch.
5. **Evaluation:** Quantitative evaluation (WER/CER for ASR; ROUGE, BLEU, chrF++ for summarization) + qualitative error analysis on morphological failure cases.
6. **System Deployment:** Interactive Streamlit dashboard (optionally backed by FastAPI or hosted on Hugging Face Spaces).

## Milestones

- **Week 1 — Research Proposal Presentation:** Objectives, methodology, benchmarks, and system architecture.
- **Week 2 — System Deployment & Live Demo:** Working end-to-end pipeline, training logs, tokenizer visualization, and live Streamlit UI.
