# Phase 6 — Grounding-Aware Fine-Tuning Design (`AfriTeVa V2 Base`, 1024 Tokens)

**Objective:** Design a controlled `1024`-token, grounding-aware LoRA fine-tuning experiment for `castorini/afriteva_v2_base` so the model learns to ground summaries in the source article rather than memorize `XL-Sum` news-lead priors.

---

## 1. Phase 6.3 Balanced Grounding Filter (`n = 6,062` Deduplicated `XL-Sum` Oromo Train)

Using `src.summary_metrics.filter_grounding_balanced` against `body_1024` (normalized with `normalize_qubee_text`, tokenized with `castorini/afriteva_v2_base` at `max_length=1024`, `add_special_tokens=True`) on the `6,062` leak-free training examples:

- **`clean` (`3,275`, `54.0%`):** All reference entities pass entity-type-aware grounding in `body_1024` (locations require all non-generic place tokens; organizations allow core tokens, span acronyms, or dynamic initialisms; people require full name match).
- **`ambiguous` (`925`, `15.3%`):** Partial person-name matches (e.g., surname-only in source) or partial multi-word org/other matches. **Kept separate for now** in `splits.json` (excluded from primary training runs).
- **`excluded` (`1,862`, `30.7%`):** Reference introduces ungrounded entities (title-only, external priors, generic-only location spans such as `Naannoo Amaaraa Godina Kaaba Walloo` without `Walloo` in source, or entities appearing only beyond `1024` tokens).

### Reconciling the Earlier `4,316`-Example Plan (Phase 6.1) vs. Phase 6.3

| Filter Version | Function | Clean / Kept | Ambiguous | Excluded | Key Difference |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Phase 6.1 (Old)** | `unsupported_entities(..., canonical_equiv=True)` | `4,316` (`71.2%`) | — | `1,746` (`28.8%`) | No entity-type rules; generic words (`Naannoo`, `Godina`) could falsely ground multi-word spans; no `ambiguous` bucket. |
| **Phase 6.3 (Current)** | `filter_grounding_balanced` | `3,275` (`54.0%`) | `925` (`15.3%`) | `1,862` (`30.7%`) | Type-aware (`location` / `org` / `person`), strips acronym clitics & domain variants, blocks generic-only grounding, isolates partial matches into `ambiguous`. |

---

## 2. Deterministic Split Manifest & Dataset Integrity Audit

All three groups are preserved separately with sorted, deterministic `XL-Sum` example IDs in `artifacts/data/phase6_grounding/splits.json`.

### Split Integrity & Leakage Verification (`csebuetnlp/xlsum` `oromo`)

- **Raw split counts:** `train = 6,063`, `validation = 757`, `test = 757`.
- **Train-to-Val/Test leakage removal:** Removed `1` training row (`oduu-40998982`) whose article text matched validation row `oduu-41851388`, yielding `6,062` unique training examples.
- **Post-dedup overlap checks:**
  - `id` overlap (`train` vs `validation` / `test`): `0` / `0`
  - `url` overlap (`train` vs `validation` / `test`): `0` / `0`
  - Exact article `text` overlap (`train` vs `validation` / `test`): `0` / `0`
  - Note: `2` training articles (`oduu-48278182`, `oduu-42266026`) have distinct article bodies from `validation`/`test` but share a short generic BBC boilerplate summary (`oduu-48277850` in val, `oduu-42200140` in test); both fall in `clean` and do not leak source text.

### Group Profiles (`body_1024`, `castorini/afriteva_v2_base` tokenizer)

| Group | Examples (`n`) | Share | Mean Words | Median Words | P90 Words | `>512` tok | `>1024` tok | Categories (`oduu` / `other` / `isportii`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All train (unfiltered)** | `6,062` | `100.0%` | `414.7` | `336.0` | `770` | `67.8%` | `27.1%` | `5,724` / `311` / `27` |
| **`clean` (Used in C)** | `3,275` | `54.0%` | `424.5` | `351.0` | `777` | `70.7%` | `28.5%` | `3,102` / `161` / `12` |
| **`ambiguous` (Held separate)** | `925` | `15.3%` | `390.9` | `302.0` | `748` | `62.5%` | `23.1%` | `874` / `47` / `4` |
| **`excluded`** | `1,862` | `30.7%` | `409.5` | `323.5` | `776` | `65.4%` | `26.5%` | `1,748` / `103` / `11` |

- **Original dataset untouched:** Filtering and manifest lookup are applied in-memory during training split construction.

---

## 3. Controlled Experiment Design

| Condition | Context (`MAX_INPUT_TOKENS`) | Training Data | Budget (eff. bs `16`) | Isolates |
| :--- | :---: | :--- | :--- | :--- |
| **A (Baseline)** | `512` (existing `afriteva_title_free_om`) | `6,062` (unfiltered) | Existing baseline | Existing `512`-token baseline |
| **B (`1024` Unfiltered)** | `1024` | `6,062` (unfiltered) | `4` epochs (`~1,516` steps) | Effect of `1024`-token fine-tuning alone |
| **C-4ep (`1024` Clean, 4-epoch control)** | `1024` | `3,275` (`clean` IDs) | `4` epochs (`~820` steps) | Effect of grounding filter at fixed epoch count |
| **C-step (`1024` Clean, step-matched)** | `1024` | `3,275` (`clean` IDs) | `max_steps=1,516` (`~7.4` epochs) | Effect of grounding filter at matched optimizer updates vs. **B** |

- **Fixed across B, C-4ep, and C-step:** `castorini/afriteva_v2_base`, seed `42`, `50%` clean Qubee + `50%` ASR-style inputs, identical LoRA config, identical effective batch size (`16`), `lr=5e-4`, `warmup_steps=50`, and identical validation/test splits (`overlap = 0`).
- **Ambiguous (`925`) & Excluded (`1,862`):** Kept separate and unused in **B**, **C-4ep**, and **C-step**.

### Overfitting Risks of Repeatedly Sampling `clean` (`n = 3,275`)
- **Memorization & surface-template collapse:** Matching **B**'s `~1,516` optimizer steps on `3,275` examples exposes each `clean` article `~7.4` times (vs. `4.0` in **B** and **C-4ep**). With `lr=5e-4` and LoRA adapters, repeated passes increase the risk of memorizing `clean` article-specific phrasing and `XL-Sum` lead templates rather than learning generalizable grounding.
- **ROUGE–faithfulness divergence:** Extra passes may continue improving training loss or validation ROUGE-L while hurting generalization, lexical diversity (`repeat_3gram_pct`), or entity faithfulness on unseen articles.
- **Control & mitigation:** Keeping **C-4ep** (`~820` steps) alongside **C-step** (`1,516` steps) directly measures whether additional passes over `clean` help or overfit. Saving checkpoints every epoch and auditing both ROUGE and faithfulness on validation prevents silently selecting an overfitted late checkpoint.

---

## 4. T4 (16 GB) Training Feasibility Plan

- **LoRA config (unchanged):** `r=16`, `lora_alpha=32`, `target_modules=["q", "k", "v", "o"]`, `lora_dropout=0.05`, `bias="none"`.
- **Precision & Memory:** `fp16=False` (`fp32`, required to avoid T5/AfriTeVa overflow on T4). Because `1024`-token encoder self-attention uses `4×` activation memory vs. `512`:
  - Set `per_device_train_batch_size=2` (fallback `1` if needed), `gradient_accumulation_steps=8` (fallback `16`) → preserves **effective batch size** `16`.
  - Enable `gradient_checkpointing=True` with `model.enable_input_require_grads()` and `use_cache=False` during training.
- **Checkpointing & Validation-Only Selection:**
  - `eval_strategy="epoch"`, `save_strategy="epoch"`, `save_total_limit=4` (or keep all epoch checkpoints for validation audit).
  - **Checkpoint selection uses validation data only** (`XL-Sum` Oromo `validation`, `n = 757` / `200`-doc subset), **never** test data.
  - **Do not rely on `ROUGE-L` alone:** Because ungrounded `XL-Sum` references can reward hallucinated priors, checkpoint selection and model comparison report ROUGE and factuality metrics separately and select the best checkpoint using both validation ROUGE and validation faithfulness (unsupported-entity rate and person/title prior hits).
  - Preflight 1-epoch / 64-sample smoke test first to verify T4 peak VRAM and step time before launching full runs.

---

## 5. Evaluation Protocol (Validation Selection → Untouched Test Evaluation)

1. **Validation Selection (`XL-Sum` Oromo `validation`):** Compare **A**, **B**, **C-4ep**, and **C-step** (and epoch checkpoints) at inference (`512` and `1024` single-pass, standard 4-beam, `faithfulness_rerank=True`, `entity_guard=True`, `source_entity_suppression=False`).
2. **Untouched Held-Out Test (`XL-Sum` Oromo `test`, `n = 757`):** Preserved strictly untouched during training, hyperparameter tuning, and checkpoint selection; evaluated once at the end on the finalized checkpoints.
3. **Metrics Reported Separately (never collapsed into ROUGE-L alone):**
   - **Quality:** ROUGE-1 / ROUGE-2 / ROUGE-L.
   - **Factuality / Faithfulness (original & `canonical_equiv=True`):** `entity_precision_source_pct`, `entities_unsupported`, `pct_summaries_with_unsupported_entity`, `person_title_prior_hits`, `pct_summaries_with_person_title_prior`, ungrounded `Manni`/`Itoophiyaa` openings, and `5`-char source overlap.
   - **Fluency & Efficiency:** `repeat_3gram_pct`, `mean_words`, training wall time, inference `s/doc`, and `peak_gpu_mb`.

---

## 6. Pre-Training Verification Status

- **Unit tests:** `26/26` passing in `/home/voare/Documents/AI/zero/.venv` (`torch 2.14.1+cu130`, `transformers 5.26.0`).
- **Split manifest:** Generated and verified at `artifacts/data/phase6_grounding/splits.json` (`3,275 + 925 + 1,862 = 6,062`).
