# Afaan Oromoo ASR Research Analysis & Architecture-Selection Report

> [!NOTE]
> **Scope & Epistemic Standard:** This report is strictly analytical (no repository files modified, no training launched). Every local metric, curve, and example is drawn directly from project artifacts. External benchmarks are cited with their exact dataset and evaluation protocol, and **measured**, **published (non-comparable protocol)**, and **hypothesized** claims are explicitly separated.

---

## 1. Current System Overview

### 1.1 Pipeline & Architecture
The Stage 1 ASR subsystem converts Afaan Oromoo speech into normalized Qubee text for downstream mBART-50 summarization:

`Broadcast Audio -> src/audio.py (16 kHz mono, <=30s chunks) -> openai/whisper-small + LoRA -> src/normalize.py (normalize_qubee_asr) -> Transcript`

- **Base Model:** `openai/whisper-small` (`244M` parameters, 12 encoder + 12 decoder transformer layers, 80-bin log-Mel spectrogram input, byte-level BPE tokenizer).
- **Why `whisper-small` was chosen ([DECISIONS.md](./DECISIONS.md)):**
  1. End-to-end encoder-decoder ASR that natively handles punctuation, casing, and 30-second audio windows without requiring an external KenLM language model.
  2. Fits comfortably on Kaggle's free GPU (`16 GB` T4) for LoRA fine-tuning and runs locally on an `RTX 3050 Ti (4 GB VRAM)` for Streamlit inference.
  3. **Known limitation at selection time:** Whisper has **no native Afaan Oromoo (`om`) language token** (`native_oromo_token: false` in [baseline_metrics.json](../artifacts/metrics/whisper/baseline_metrics.json)). We conditioned the decoder with `language="so"` (Somali, a related Cushitic Latin-script language) to suppress non-Latin script hallucinations.

### 1.2 Audio Preprocessing & Qubee Normalization
- **[src/audio.py](../src/audio.py):** Converts stereo to mono, resamples (`24 kHz -> 16 kHz` for `Sagalee`), peak-normalizes to `[-1, 1]`, and chunks audio into `<= 30s` segments (`0.5s` overlap).
- **[src/normalize.py](../src/normalize.py) (`normalize_qubee_asr`):** Applies Unicode `NFKC`, strips URLs/HTML/non-speech tags (`[music]`, `[muuziqaa]`, etc.), standardizes *hudhaa* variants (`’`, `‘`, `` ` ``, `ʼ`, `ʻ` $\rightarrow$ `'`), converts `''` quotes, lowercases, and strips punctuation while **preserving internal *hudhaa* (`ka'uun`, `danda'an`) and phonemic vowel/consonant length**.

### 1.3 Training Configuration & Datasets
From [05_whisper_lora_finetune.ipynb](../notebooks/05_whisper_lora_finetune/05_whisper_lora_finetune.ipynb), [adapter_config.json](../artifacts/models/whisper_lora_om/adapter_config.json), and [trainer_state.json](../artifacts/models/whisper_lora_om/trainer_state.json):

| Parameter | Value |
| :--- | :--- |
| **Adapter** | PEFT LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `bias="none"`) |
| **Target Modules** | `["q_proj", "k_proj", "v_proj", "out_proj"]` (attention projections only; no MLP `fc1`/`fc2`) |
| **Decoder Conditioning** | `language="so"`, `task="transcribe"` (`forced_decoder_ids`) |
| **Optimizer / Schedule** | `lr=1e-3`, `warmup_steps=150`, linear decay, `fp16=True` |
| **Batching / Steps** | `per_device_train_batch_size=8`, `grad_accum=2` (effective `32` on 2× T4), `max_steps=3000` (stopped at **`step=2000`**, `~1.15 epochs`) |
| **Training Dataset** | `turiabu/Sagalee` `train` (`50,008` clips, streamed, `24 kHz -> 16 kHz`) |
| **Validation Slice** | `turiabu/Sagalee` `dev` (first `250` clips of `2,387` total) |
| **Test Benchmarks** | `turiabu/Sagalee` `test` (`1,178` clips) and `google/fleurs` `om_et` `test` (`41` clips) |

---

## 2. Existing Experiments and Results

| Notebook | Experiment | Key Measured Outcome | Decision |
| :--- | :--- | :--- | :--- |
| [01_asr_eda](../notebooks/01_asr_eda/01_asr_eda.ipynb) & [02_asr_data_prep](../notebooks/02_asr_data_prep/02_asr_data_prep.ipynb) | Corpus & audio audit | `Sagalee` is `24 kHz`; `[...]` holds real spoken words; `''` used as quotes; curly *hudhaa* | **Decision 04 & 05:** Mandatory 16 kHz resample + data-driven Qubee rules; keep `Sagalee` & `FLEURS` separate |
| [04_whisper_baseline](../notebooks/04_whisper_baseline/04_whisper_baseline.ipynb) | Zero-shot `whisper-small` (`lang="so"`) | `Sagalee test`: **`236.00%` WER / `102.84%` CER**; `FLEURS test`: **`150.42%` WER / `86.62%` CER** | Baseline unusable due to cross-script hallucinations (Arabic, Sinhala, Hebrew) |
| [05_whisper_lora_finetune](../notebooks/05_whisper_lora_finetune/05_whisper_lora_finetune.ipynb) & [05b_whisper_eval](../notebooks/05b_whisper_eval/05b_whisper_eval.ipynb) | LoRA fine-tuning (`ckpt-2000`) | `Sagalee test`: **`27.77%` WER / `5.99%` CER**; `FLEURS test`: **`68.68%` WER / `19.66%` CER** | **Decision 06:** Lock `checkpoint-2000` for Stage 1 & move to Stage 2 |
| [09_error_and_cascade_audit](../notebooks/09_error_and_cascade_audit/09_error_and_cascade_audit.ipynb) | Whisper + mBART cascade audit | `81.9%` of Whisper errors are substitutions (`30.4%` vowel-length, `hin-` drops); Whisper noise drops mBART ROUGE-1 by `-1.97` pts | **Decision 09:** Run Experiment 1 on mBART; identify Whisper substitutions |
| [10_mbart_noise_aware](../notebooks/10_mbart_noise_aware/10_mbart_noise_aware.ipynb) | Noise-aware mBART (`1/3` clean/ASR/noisy) | Clean/ASR ROUGE-1 improved (`+0.42`/`+0.75`), repetition $\rightarrow 0\%$, **but** ungrounded entities nearly doubled (`12.02% -> 25.50%`) | **Decision 10:** Retain baseline `08` mBART; **fix ASR at the source (Priority 1)** |

---

## 3. Quantitative Performance Analysis

### 3.1 Baseline vs. Fine-Tuned WER & CER
![Whisper WER and CER Comparison](figures/asr_research/fig1_whisper_wer_cer_comparison.png)

**What this visualization tells us:**
1. **Script collapse eliminated, large WER gap remains:** LoRA fine-tuning reduced `Sagalee test` WER by **`-208.23` points** (`236.00% -> 27.77%`) and CER by **`-96.85` points** (`102.84% -> 5.99%`).
2. **Low CER (`5.99%`) vs. High WER (`27.77%`):** Nearly `4.6×` ratio between WER and CER confirms that Whisper usually hears the approximate phonetic skeleton of a word, but misses 1–2 characters (often vowel length or affixes), causing whole-word mismatches.
3. **Spaceless CER (`5.81%`) vs. CER (`5.99%`):** Only a **`0.18%`** gap, proving that word-boundary/clitic spacing is a minor factor compared to character-level substitutions.
4. **Domain/Quality gap on `FLEURS om_et` (`68.68%` WER / `19.66%` CER):** Much worse than `Sagalee`, which aligns with external human-evaluation findings on `FLEURS` Oromo (Section 5).

### 3.2 Training, Validation, and Learning-Rate Curves
![Whisper Training Curves](figures/asr_research/fig2_whisper_training_curves.png)

**What this visualization tells us (from [trainer_state.json](../artifacts/models/whisper_lora_om/trainer_state.json)):**
1. **Training stopped early & unconverged:** Although `max_steps=3000`, the run terminated at **`step=2000`** (`epoch=1.1457`).
2. **Validation metrics were still improving sharply at `step=2000`:**
   - `step=500`: `eval_loss=0.5260`, `eval_wer=46.57%`, `eval_cer=10.39%`
   - `step=1000`: `eval_loss=0.4426`, `eval_wer=42.35%`, `eval_cer=9.09%`
   - `step=1500`: `eval_loss=0.3917`, `eval_wer=32.56%`, `eval_cer=6.75%`
   - `step=2000`: `eval_loss=0.3576`, `eval_wer=29.50%`, `eval_cer=6.05%`
   There is **zero overfitting** and no plateau — `checkpoint-2000` was locked simply because it was the last checkpoint saved before the run ended.
3. **Epoch boundary effect:** Between `step=1550` (`epoch 0.517`) and `step=1600` (`epoch 1.012`), `Sagalee` streaming completed Epoch 1 (`~1,563` steps) and began Epoch 2, coinciding with the steepest drop in `eval_wer` (`42.35% -> 32.56%`).
4. **Learning rate (`1e-3`) & gradient norm:** Peak LR of `1e-3` is aggressive for seq2seq LoRA (often `1e-4` to `3e-4` is used), yet `grad_norm` remained bounded (`2.88–6.01`).

---

## 4. Detailed Error Analysis

### 4.1 Word-Level Error Composition & Substitution Breakdown
![Whisper Error Breakdown](figures/asr_research/fig3_whisper_error_breakdown.png)

On `Sagalee test` (`1,178` clips, `12,931` reference words, `9,733` hits, `3,591` total errors):
- **Substitutions:** `2,942` (**`81.9%`** of all errors)
- **Insertions:** `393` (**`10.9%`** of all errors)
- **Deletions:** `256` (**`7.1%`** of all errors)

Within the `1,597` aligned **1-to-1 word substitutions**:
- **Other Lexical / Morphological Substitutions:** `1,042` (**`65.2%`**)
- **Pure Vowel-Length Slips:** `485` (**`30.4%`**)
- **Pure Gemination Slips:** `62` (**`3.9%`**)
- **Pure *Hudhaa* (`'`) Slips:** `8` (**`0.5%`**)

### 4.2 Top 20 Substitutions & Semantic Impact
![Top 20 Substitutions](figures/asr_research/fig4_top_substitutions_and_impact.png)

### 4.3 Representative Reference vs. Prediction Examples
From [baseline_samples.csv](../artifacts/metrics/whisper/baseline_samples.csv) and [finetuned_samples.csv](../artifacts/metrics/whisper/finetuned_samples.csv):

| Dataset | Reference (`normalize_qubee_asr`) | Prediction | Error Category & Impact |
| :--- | :--- | :--- | :--- |
| `Sagalee` (Zero-shot) | `xiqqo deemanii harmee isaaniitti...` | `අප න න න න...` (Sinhala loop) | **Script collapse** (`language="so"` insufficient zero-shot) |
| `Sagalee` (Zero-shot) | `namoota hin qaroomnerraa...` | `נמוטה אינג קרום...` (Hebrew) | **Script collapse** (decoder prior failure) |
| `Sagalee` (`ckpt-2000`) | `caalaa irraa fayyadamna jedhan ambaasaaddar umar` | `caalaa irraa fayyadamna jedhan ambaasaaddar umar` | **Exact match** (clear read speech + known names) |
| `Sagalee` (`ckpt-2000`) | `namoota hin qaroomnerraa barachuun qaroomina malee nama hanbisa` | `namoota hin qaroomne irraa barachuun qaroomi na malee nama hambisa` | **Clitic split + orthographic** (`qaroomnerraa -> qaroomne irraa`, `hanbisa -> hambisa`, `qaroomi na`); meaning preserved |
| `Sagalee` (`ckpt-2000`) | `yeroo afur shan mariin gaggeeffamee jira...` | `yeroo afur shammariin gaggeeffamee jira...` | **Clitic merge + lexical/gemination** (`shan mariin -> shammariin`); distorts "five meetings" |
| `Sagalee` (`ckpt-2000`) | `yoo na bira geessu... hiddi dhiiga addashee ka'ee ijaajjeera` | `yoo na bara geessu... hidhi dhiiga addashee ka'ee ijaajjira` | **Lexical + gemination + vowel** (`bira -> bara`, `hiddi -> hidhi`, `ijaajjeera -> ijaajjira`) |
| `Sagalee` (Audit top-20) | `hintaane` / `hinjiru` | `taane` (4×) / `jiru` (3×) | **Critical polarity flip** (`hin-` negation deleted: "did not become" $\rightarrow$ "became") |
| `FLEURS` (`ckpt-2000`) | `...kaarpanedon dorgommiiwwan dhuunfaa lamaa shaampiyoonaa...` | `...qarbadeen naan dogoo miwaan duun faan lammaa shaamp yoo na...` | **OOD proper noun + phonetic drift** (foreign name `Kaarpanedon` & `shaampiyoonaa` fractured) |

### 4.4 Meaning-Critical vs. Primarily Orthographic Errors
- **High Semantic Impact (Fixes Required):**
  1. **Negation-prefix deletion (`hin-`):** `hintaane -> taane`, `hinjiru -> jiru` reverses truth polarity in summaries.
  2. **Phonemic vowel-length slips (`30.4%` of 1-to-1 subs):** In Afaan Oromoo, vowel length is phonemic and grammatical (e.g., *laafaa* "soft" vs. *lafaa* "of land"; *keessa* "inside" vs. *keessaa* "from inside"; *irra* "on" vs. *irraa* "from").
  3. **OOD proper nouns & numbers:** Foreign names/entities (`Kaarpanedon`, `Saagitaariyaas`) fracture into nonsense syllables, causing mBART to drop or hallucinate entities.
- **Primarily Orthographic / Low Semantic Impact:**
  - `tahe -> ta'e` (6×), `tahu -> ta'u` (3×), `yookiin -> ykn` (4×), `hanbisa -> hambisa`, and simple clitic splits (`qaroomnerraa -> qaroomne irraa`).

---

## 5. Alternative ASR Architecture Investigation

> [!IMPORTANT]
> **Benchmark Comparability Warning:** Published WERs below were measured on **different datasets** (`Sagalee`, `WAXAL`, `FLEURS`) and **different protocols** (model sizes, LMs, text normalizers). They **cannot** be treated as direct apples-to-apples rankings against our `Whisper-small` (`Sagalee test`) numbers.

### 5.1 `Whisper-large-v3` / `Whisper-medium` (Encoder-Decoder, 1.55B / 769M)
- **Architecture:** Same Transformer encoder-decoder family as `Whisper-small`, scaled capacity.
- **Afaan Oromoo Support:** No native `om` token (`language="so"` or multilingual).
- **Published Benchmark:** `turiabu/Sagalee` authors ([arXiv:2502.00421](https://arxiv.org/abs/2502.00421), ICASSP 2025) fine-tuned **`Whisper-large-v3`** on `Sagalee` and achieved **`10.82%` WER**.
- **Feasibility & Trade-offs:** Fits on 16 GB T4 for QLoRA/LoRA training, but `1.55B` (`~3–6 GB` fp16/int8) is tight on our local `4 GB VRAM` RTX 3050 Ti for Streamlit deployment.

### 5.2 Meta MMS (`facebook/mms-1b-all`, 1B Wav2Vec2 + Language Adapters)
- **Architecture:** Self-supervised `Wav2Vec 2.0` (1B) backbone + lightweight language-specific CTC adapter + linear head (`~2M` trainable params per language).
- **Afaan Oromoo Support:** **Native Oromo (`orm`) adapter included out-of-the-box** ([Hugging Face `facebook/mms-1b-all`](https://huggingface.co/facebook/mms-1b-all); [Pratap et al., JMLR 2024](https://jmlr.org/)).
- **Published Benchmarks:** On the **WAXAL** Oromo test set (`Ethio-ASR` benchmarks), `MMS-1B` achieved **`23.69%` WER** (`MMS-300M`: **`26.41%` WER**).
- **Strengths vs. Whisper:** Native Oromo character/phonetic inventory (no Somali `language="so"` bias!), fast non-autoregressive CTC inference, low-resource adapter fine-tuning fits easily on 16 GB T4.
- **Limitations:** Pure CTC outputs lowercased characters **without punctuation or casing** (though `normalize_qubee_asr` already lowercases/strips punctuation, long broadcasts need VAD segmentation + optional KenLM/beam decoding for best WER).

### 5.3 `W2V-BERT 2.0` (`facebook/w2v-bert-2.0`, 600M Conformer-BERT) & `Ethio-ASR`
- **Architecture:** 600M-parameter Conformer-based self-supervised speech encoder pre-trained on 4.5M hours of multilingual audio (including Cushitic/Ethiopian speech), paired with a CTC head.
- **Afaan Oromoo Support:** Fine-tuned checkpoints exist under **`Ethio-ASR`** (trained on WAXAL across Amharic, Tigrinya, Oromo, Sidaama, Wolaytta).
- **Published Benchmarks (`WAXAL` Oromo test):** **`24.29%` WER** (monolingual SFT) / **`24.44%` WER** (multilingual Ethio-ASR).
- **Critical `FLEURS om_et` Finding:** When `Ethio-ASR` evaluated out-of-domain on `FLEURS` Oromo (`om_et`), WER exceeded `70%`. Native-speaker human evaluation revealed that **`36.1%` of `FLEURS` Oromo audio recordings were unintelligible or low quality** — proving `FLEURS om_et` is a noisy/flawed benchmark rather than a clean measure of acoustic generalization.
- **Strengths vs. Whisper:** Strong acoustic representation (`600M`), no Somali language-token bias, faster CTC inference. **Limitations:** Requires CTC fine-tuning on `Sagalee`; lacks built-in punctuation/30s seq2seq conditioning.

### 5.4 `XLS-R` (`facebook/wav2vec2-xls-r-300m` / `1b`)
- **Architecture:** Cross-lingual `Wav2Vec 2.0` pre-trained on 436K hours across 128 languages.
- **Afaan Oromoo Support:** Not natively pre-trained on Oromo; requires full CTC fine-tuning on `Sagalee`. Generally superseded for Oromo by `MMS-1B` (native `orm`) and `W2V-BERT 2.0`.

### 5.5 Conformer Trained from Scratch (`turiabu/Sagalee` Baseline)
- **Published Benchmarks (`Sagalee`, arXiv:2502.00421):** **`15.32%` WER** (hybrid CTC+AED) and **`18.74%` WER** (pure CTC) trained from scratch on `Sagalee` (`~100h`).
- **Trade-off:** Strong in-domain accuracy on `Sagalee`, but training from scratch lacks multilingual pre-training for out-of-domain broadcast speakers and foreign named entities.

---

## 6. Comparative Evaluation Framework

*Legend:* **[M]** = Measured in our repo | **[P]** = Published (different dataset/protocol) | **[H]** = Engineering Hypothesis

| Dimension | `Whisper-small + LoRA` (Current) | `Whisper-large-v3 + LoRA` | `Meta MMS-1B (orm)` + CTC SFT | `W2V-BERT 2.0` + CTC SFT | `XLS-R 300M` + CTC SFT |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Sagalee WER / CER** | **[M]** `27.77%` / `5.99%` (`ckpt-2000`) | **[P]** `10.82%` WER | **[H]** ~`14%–22%` WER (needs eval) | **[H]** ~`14%–22%` WER (needs eval) | **[H]** ~`20%–30%` WER |
| **WAXAL Oromo WER** | *Not tested* | *Not tested* | **[P]** `23.69%` WER (`Ethio-ASR`) | **[P]** `24.29%–24.44%` WER | *Not tested* |
| **Oromo Linguistic Accuracy** | **[M]** Weak on `hin-` & vowel length (`lang="so"` bias) | **[H]** Better lexical prior, still `lang="so"` | **[H]** Native `orm` adapter; character-level CTC | **[H]** No `so` bias; character-level CTC | **[H]** No Oromo pretraining |
| **Long-Form Broadcast Robustness** | **[H]** Native 30s chunking + acoustic noise robustness | **[H]** Strongest acoustic robustness | **[H]** Requires VAD chunking; CTC sensitive to noise | **[H]** Requires VAD chunking | **[H]** Sensitive to studio noise |
| **Training Cost (16 GB T4)** | **[M]** ~2–3h for 2k–3k steps (LoRA `4.7M` params) | **[H]** High (QLoRA/grad-ckpt needed) | **[H]** Low–Medium (adapter + CTC head) | **[H]** Medium (600M CTC SFT) | **[H]** Low–Medium |
| **Inference Speed & Local 4 GB VRAM** | **[M]** Fast, fits easily in `4 GB` VRAM | **[H]** Tight/slow on `4 GB` VRAM (needs int8) | **[H]** Very fast (non-autoregressive CTC); `~2 GB` fp16 | **[H]** Fast CTC; `~1.2 GB` fp16 | **[H]** Fast CTC; `<1 GB` fp16 |
| **Practical Feasibility** | **[M]** Ready & integrated | **[H]** High Kaggle cost, tight local VRAM | **[H]** High (native `orm` HF checkpoint) | **[H]** High (HF checkpoint) | **[H]** Medium (superseded by MMS) |

---

## 7. Research Gaps

1. **Unconverged Training (`step=2000 / 3000`):** `eval_wer` was still dropping steeply (`46.57% -> 42.35% -> 32.56% -> 29.50%`) when training stopped at `1.15` epochs.
2. **Decoder Language-Token Bias (`language="so"`):** We have not tested whether forcing Somali (`so`) actively causes vowel-length/lexical substitutions (`meethaa`, `taane`) compared to unforced multilingual prompting or prompt-free fine-tuning.
3. **LoRA Capacity & Learning Rate (`r=16`, attention-only, `lr=1e-3`):** MLP layers (`fc1`, `fc2`) — which store lexical/morphological knowledge — were frozen, and `lr=1e-3` may be too high for fine-grained vowel-length discrimination.
4. **Greedy Decoding (`num_beams=1`):** Both `05b` and `09` used greedy decoding; beam search (`num_beams=4/5`) has never been tested on `Sagalee dev`.
5. **No Matched Broadcast Evaluation:** Neither `Sagalee` (short read/crowdsourced clips) nor `FLEURS om_et` (`36.1%` low-quality audio) measures real 1–5 min BBC/VOA broadcast performance (chunking, VAD, named entities, negation preservation).

---

## 8. Proposed Experiment Roadmap (Pending Approval)

> [!CAUTION]
> **Strict Discipline:** All Whisper tuning uses **`Sagalee dev` (`n=2,387`)** only (`Sagalee test` `n=1,178` is preserved untouched for final validation). **No execution until approved.**

| ID | Research Question | Hypothesis | Controlled Variables | Evaluation & Metrics |
| :--- | :--- | :--- | :--- | :--- |
| **W-Exp 1** | Does beam search (`num_beams=4/5`, `length_penalty`) reduce `hin-` drops & substitutions on `checkpoint-2000` with **zero retraining**? | Beam search will recover dropped `hin-` prefixes and reduce lexical substitutions by `1–3%` WER. | Same `checkpoint-2000` weights, `Sagalee dev` (`n=2,387`), `lang="so"`. | `Sagalee dev`: WER, CER, 1-to-1 sub breakdown, `hin-` deletion count, inference latency. |
| **W-Exp 2** | Does `language="so"` bias Whisper toward Somali vowel/lexical patterns? | Training/evaluating without forced `so` (or comparing `lang="so"` vs. `lang=None` / `sw` / `am`) will reveal whether `so` helps or hurts Oromo morphology. | Same `Whisper-small` + LoRA (`r=16`), `Sagalee train`, `2,000` steps, `seed=42`. | `Sagalee dev`: WER, CER, `vowel_length_only`, `hin-` deletion count. |
| **W-Exp 3** | Does full convergence (`3–4 epochs`), lower LR (`3e-4` cosine), and wider LoRA (`r=32` + MLP `fc1/fc2`) close the gap toward `10–15%` WER? | Since `ckpt-2000` was unconverged (`29.50%` dev WER), `3–4` epochs + MLP LoRA will substantially cut substitutions. | Same `Sagalee train`, best decoding & lang config from W-Exp 1/2. | `Sagalee dev`: WER, CER, error breakdown, convergence curve. |
| **W-Exp 4** | How does our best `Whisper-small` compare head-to-head against **`Meta MMS-1B (orm)`** (zero-shot & CTC-fine-tuned) on `Sagalee dev` + BBC/VOA broadcasts? | `MMS-1B (orm)` may show lower vowel-length/`hin-` substitution error on read speech (`Sagalee`), while `Whisper` may generalize better on noisy/long-form broadcasts. | Identical `Sagalee dev` (`n=2,387`) + identical 5–10 BBC/VOA broadcast clips (`normalize_qubee_asr`). | `Sagalee dev` + Broadcast set: WER, CER, `hin-` & entity accuracy, Oracle vs. Cascade mBART summary ROUGE/chrF++/faithfulness. |

---

## 9. Evidence-Based Architecture-Selection Strategy

We will **not** assume `Whisper-small` is optimal, nor switch architectures without head-to-head evidence on the same evaluation splits:

### Criteria to **Keep `Whisper-small + LoRA`**
Keep Whisper as the production ASR backbone if, after W-Exp 1–4:
1. Converged `Whisper-small + LoRA` achieves **$\le 18\%$ WER** on `Sagalee` (closing the unconverged `ckpt-2000` gap) **and** matches or beats `MMS-1B (orm)` on the **5–10 BBC/VOA broadcast clips** (especially on named entities, `hin-` negation preservation, and downstream Cascade summary faithfulness).
2. Its native 30s chunking + `4 GB VRAM` footprint remains simpler and more reliable for Streamlit deployment than CTC + external VAD/LM.

### Criteria to **Switch to `MMS-1B (orm)` or `W2V-BERT 2.0`**
Switch the ASR backbone if, in head-to-head evaluation (W-Exp 4):
1. `MMS-1B (orm)` or `W2V-BERT 2.0` outperforms converged `Whisper-small + LoRA` by **$\ge 3$ WER points** on `Sagalee dev` **and** delivers **higher Cascade summary faithfulness** (fewer `hin-` negation flips and entity errors) on the BBC/VOA broadcast evaluation set.
2. Inference latency and `4 GB VRAM` memory usage remain practical for the Streamlit demo.

### Criteria for **`Whisper-large-v3` (Fallback / High-Accuracy Option)**
Consider `Whisper-large-v3` (QLoRA/int8) **only** if both `Whisper-small` and `MMS-1B` fail to preserve broadcast entities/negations, and int8 inference fits cleanly within the deployment hardware budget.
