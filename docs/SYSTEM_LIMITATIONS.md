# System Limitations & Error-Propagation Analysis

Before optimizing further or building the Streamlit dashboard, this document records the **empirical limitations** observed across Stage 1 (`Whisper-small + LoRA`) and Stage 2 (`mBART-50 + LoRA`), and defines how we will evaluate the **complete audio-to-summary system**.

---

## 1. Missing End-to-End Evaluation Benchmark
- **Observation:** Stage 1 was evaluated on `turiabu/Sagalee` (`audio + transcript`, no summaries) and `google/fleurs` (`audio + transcript`, no summaries). Stage 2 was evaluated on `csebuetnlp/xlsum` (`article + summary`, no audio).
- **Limitation:** We have **no ground-truth measurement** of `Real Broadcast Audio → Whisper → Qubee Normalizer → mBART → Summary` yet. Component metrics (`27.77% WER` and `18.04 ROUGE-1`) do not guarantee faithful summaries on real broadcasts.

## 2. Domain, Length & Named-Entity Mismatch (ASR Bottleneck)
- **Observation:** `Sagalee` consists of short, single-utterance read clips (`1.82s–24.04s`, median `9.22s`). On out-of-domain `FLEURS` (`om_et`), Whisper's WER jumped from **27.77% $\rightarrow$ 68.68%** (`19.66% CER`), driven heavily by **unfamiliar proper nouns and foreign names** (e.g., `Kaarpanedon`, `Saagitaariyaas`).
- **Limitation:** Real Afaan Oromoo radio/news broadcasts (BBC, VOA, OBN) are **1–5 minute multi-sentence segments** with faster speech, studio noise, and dense **named entities** (politicians, cities, institutions, numbers). If Whisper mangles a key entity or negation (`hin`), mBART cannot recover it.

## 3. Cascade Error Propagation & Hallucination Risk (Summarizer Bottleneck)
- **Observation (`08_mbart_lora_finetune`):**
  1. `mBART-50` (`num_beams=2`, no repetition penalty) produced **n-gram repetition loops** (e.g., `misaayelootni to'annoo to'annoo...`) on ASR-style inputs.
  2. When fed noisy/truncated or unpunctuated inputs, `mBART` occasionally **hallucinated entities** not present in the source (e.g., injecting `Dr. Yinnaagar Dassee` or `Guyyaa Walabummaa Ameerikaa`).
  3. **Input truncation:** `62.4%` of `XL-Sum` articles exceed `mBART`'s `1,024` token limit (and training used `512` tokens). Long broadcast transcripts risk losing facts past the 512-token cutoff.
- **Limitation:** Unfaithful summaries (hallucinated entities or distorted facts) are worse than slightly higher WER.

## 4. Missing Sentence Boundaries Between ASR and Summarizer
- **Observation:** `Whisper` (`normalize_qubee_asr`) outputs **lowercased, unpunctuated** text. Concatenating multiple 30s audio chunks produces a continuous run-on string with no sentence boundaries.
- **Limitation:** Without chunking/punctuation restoration or silence-aware segmentation, `mBART` struggles to separate distinct news claims into clean, faithful bullet points.

---

## Next Action: Establish End-to-End Evaluation First
1. Assemble a **real Afaan Oromoo broadcast evaluation set** `(Audio + Human-Verified Transcript + Reference Summary)` from real BBC / VOA Afaan Oromoo reports.
2. Run our current pipeline end-to-end (`Audio → Whisper → Normalizer → mBART`) and measure:
   - **Oracle Summary** (human transcript $\rightarrow$ mBART) vs. **Cascade Summary** (Whisper transcript $\rightarrow$ mBART)
   - **ROUGE / chrF++** + **Entity & Faithfulness Error Audit**
3. Target the highest-impact bottleneck revealed by the cascade audit, and verify every change against the **final end-to-end summary quality**.
