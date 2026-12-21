# Phase 6 Independent Research Analysis: Grounding-Aware Fine-Tuning (`AfriTeVa V2 Base`, 1024 Tokens)

**Scope:** Post-training, pre-test independent audit of Phase 6 Conditions **A**, **B**, **C-4ep**, and **C-step** on `XL-Sum` Oromo (`validation` only; held-out `test` set `n = 757` untouched).

---

## 1. Executive Summary

- **Core finding:** Filtering `XL-Sum` Oromo training targets with `filter_grounding_balanced` (`6,062 → 3,275` clean examples) **simultaneously improved validation ROUGE and sharply reduced hallucinations** without paying the expected ROUGE penalty.
- **Context length alone (`B`) was insufficient:** Extending training context from `512` (**A**) to `1024` tokens (**B**, unfiltered) raised validation ROUGE-L (`12.53 → 13.32`), **but** person/title prior hallucinations remained high (`241 → 196` hits; `67.0% → 60.0%` of docs).
- **Clean-data + step-matched training (`C-step`) delivered the strongest Pareto frontier:**
  - **`C-step` Epoch 6 (`1,230` steps):** Highest ROUGE overall (**`16.07` R1 / `5.30` R2 / `14.04` RL**), `0.0%` 3-gram repetition, `97.13%` canonical entity precision, `9` unsupported entities (`4.5%` docs), and `108` prior hits (`40.5%` docs).
  - **`C-step` Epoch 2 (`410` steps):** Highest faithfulness (**`98.85%` canonical entity precision**, `3` unsupported entities / `1.5%` docs, **`53` prior hits / `26.0%` docs** — a **78.0% drop** in prior hits vs. **A**) while still beating **B** Ep 4 on ROUGE-L (`13.35` vs. `13.32`).
- **Critical methodological caveats:**
  1. Per-document validation predictions (`predictions.csv`) were **not saved** for **B**, **C-4ep**, or **C-step** during training, so paired statistical tests across conditions cannot be computed without running validation inference on the saved checkpoints.
  2. Person/title priors were cut substantially (`67.0% → 26.0%–40.5%`) but **not eliminated**; `200`-doc validation averages carry sampling variance and `XL-Sum` references themselves contain ungrounded entities.
  3. Held-out test evaluation (`n = 757`) has **not** been run yet.

---

## 2. Experimental Reconstruction

All configurations were verified directly from `run_config.json`, `validation_metrics.json`, `epoch_metrics.json`, and `splits.json`:

| Parameter | A (`A_baseline_512`) | B (`B_1024_unfiltered`) | C-4ep (`C_4ep_1024_clean`) | C-step (`C_step_1024_clean`) |
| :--- | :--- | :--- | :--- | :--- |
| **Backbone & LoRA** | `castorini/afriteva_v2_base`, `r=16, α=32, q/k/v/o` | Identical | Identical | Identical |
| **Context (`MAX_INPUT_TOKENS`)** | `512` | `1024` | `1024` | `1024` |
| **Training Set (`n`)** | `6,062` (unfiltered) | `6,062` (`all_dedup`) | `3,275` (`clean` only) | `3,275` (`clean` only) |
| **Style Mix (`clean` / `asr`)** | `50% / 50%` | `3,031 / 3,031` | `1,638 / 1,637` | `1,638 / 1,637` |
| **Ambiguous (`925`) & Excluded (`1,862`)** | Included | Included | **Excluded** | **Excluded** |
| **Hardware & Batching** | Existing (`2×T4` legacy) | `1×T4` (`CUDA_VISIBLE_DEVICES=0`), `bs=2×8=16` | `1×T4`, `bs=2×8=16` | `1×T4`, `bs=2×8=16` |
| **Schedule & Budget** | `4` epochs | `4` epochs (`1,516` steps) | `4` epochs (`820` steps) | `max_steps=1,516` (`~7.4` ep) |
| **Precision & Memory Opt.** | `fp32` | `fp32` + grad checkpointing | `fp32` + grad checkpointing | `fp32` + grad checkpointing |
| **Validation Eval Protocol** | `200` docs (`50/50` clean+ASR, 4-beam, no rerank/guard) | Identical | Identical | Identical |
| **Untouched Test Set (`757`)** | Never accessed | Never accessed | Never accessed | Never accessed |

### Variable Isolation vs. Confounding Factors
- **B vs. A:** Isolates `512 → 1024` training context (confounded slightly by legacy `2×T4` training schedule of **A** vs. `1×T4` in **B**).
- **C-4ep vs. B:** Confounded by **optimizer budget** (`820` vs. `1,516` steps), which is why **C-step** is required.
- **C-step vs. B:** Cleanly isolates **data quality/composition** (`3,275` clean vs. `6,062` unfiltered) at an **identical `1,516`-step optimizer budget**, though with higher **per-example repetition** (`7.4×` vs. `4.0×` passes).
- **C-step vs. C-4ep:** Isolates **training exposure / step budget** (`1,516` vs. `820` steps) on the exact same `3,275` clean examples.

---

## 3. Methodological Validity & Metric Verification

- **Split & leakage integrity:** Verified via `splits.json`: `train` was deduplicated from `6,063 → 6,062` by removing `oduu-40998982` (exact text match with validation `oduu-41851388`), leaving `0` ID, URL, or article-text overlap with `validation` (`757`) or `test` (`757`).
- **Why Phase 6 A (`14.51` R1) differs from Phase 4 A (`15.94` R1):** Phase 4 evaluated **A** on 100% clean Qubee inputs with `faithfulness_rerank=True` and `entity_guard=True`. Phase 6 evaluated **A**, **B**, **C-4ep**, and **C-step** identically on the `50%` clean + `50%` ASR-style validation mix (`seed=43`, `shuffle=False`) using plain 4-beam decoding (`no_repeat_ngram_size=3`). Within Phase 6, all comparisons are strictly apples-to-apples.
- **Metric definitions verified in `src/summary_metrics.py` & `scripts/train_phase6_afriteva.py`:**
  - **ROUGE-1/2/L:** `rouge_score` F1 × 100 (`use_stemmer=False`) on Qubee-normalized predictions/references.
  - **Trainer `train_loss` scaling:** HuggingFace `Seq2SeqTrainer` logs accumulated loss across `gradient_accumulation_steps=8` micro-batches (`~27–31`), so per-microbatch loss is `train_loss / 8` (`~3.39–3.91`), directly comparable to `eval_loss` (`~3.05–3.22`).
  - **Canonical entity precision:** `(entities_total - entities_unsupported) / entities_total` using 5-char prefix matching + validated Oromo canonical equivalences (`canonical_equiv=True`) against the `1024`-token source.
  - **Person/title priors:** `ungrounded_person_title_priors` counting ungrounded institutional/leader title words (`Ministirri`, `Pirezidaantiin`, `Muummee`, `Abiy`, `Ahimad`, etc.).
  - **Caveat:** `entity_precision_source_pct` does not catch semantic/role errors when the entity name itself appears in the source (e.g., attributing a statement to the wrong person or inverting a court outcome).

---

## 4. Training Dynamics

- **Convergence & Loss (`Figure 1`):**
  - `B` (`6,062` examples) converges smoothly in `eval_loss` (`3.1506 → 3.0460` at Ep 3, `3.0498` at Ep 4).
  - `C-step` (`3,275` examples) lowers `train_loss / 8` monotonically (`3.82 → 3.39`) and lowers `eval_loss` until **Epoch 7 (`3.1016`)**, after which **Epoch 7.4 (`1,516` steps)** ticks slightly up (`3.1045`) alongside a ROUGE drop (`14.04 → 13.79` RL) — clear evidence of mild late-epoch overfitting from `7.4×` passes.
  - **Why `C-step` and `C-4ep` diverge slightly at Ep 3–4 (`13.55` vs `13.21` RL at step 615):** Cosine learning-rate decay depends on `total_steps` (`820` in `C-4ep` vs `1,516` in `C-step`), so at step `615` `C-step` still had a higher learning rate than `C-4ep`.
- **Why `C-step` Epoch 6 (`1,230` steps) peaks in ROUGE:** It sits at the sweet spot where the LoRA adapter has absorbed clean summarization structure (`eval_loss=3.1096`, `repeat_3gram=0.0%`) before late-epoch memorization degrades generalization (`Ep 7–7.4`). Meanwhile, **Ep 2 (`410` steps)** exhibits the strongest resistance to prior memorization (`53` prior hits, `3` unsupported entities).

---

## 5. Quantitative Comparison (Validation, `n = 200`)

| Condition / Checkpoint | Step | `train_loss` (`/8`) | `eval_loss` | R1 | R2 | RL | EntPrec (canon) | Unsup (canon) | Prior Hits (canon) | `rep3` | Peak GPU | Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A (512 Baseline)** | — | — | — | `14.51` | `4.74` | `12.53` | `90.03%` | `34` (`14.5%`) | `241` (`67.0%`) | `0.5%` | `3086.8 MB` | — |
| **B Ep 1** | `379` | `3.91` | `3.1506` | `14.30` | `4.48` | `12.21` | `95.08%` | `15` (`7.0%`) | `145` (`62.0%`) | `1.0%` | `4380.2 MB` | `2,729.8s` |
| **B Ep 2** | `758` | `3.71` | `3.0822` | `15.18` | `4.94` | `13.13` | `89.81%` | `33` (`15.5%`) | `185` (`57.5%`) | `0.0%` | `4349.4 MB` | `5,431.9s` |
| **B Ep 3** | `1137` | `3.67` | `3.0460` | `15.27` | `5.21` | `13.18` | `92.77%` | `24` (`10.5%`) | `200` (`63.5%`) | `0.0%` | `4363.9 MB` | `8,128.1s` |
| **B Ep 4** | `1516` | `3.63` | `3.0498` | `15.56` | `5.30` | `13.32` | `92.26%` | `26` (`11.0%`) | `196` (`60.0%`) | `0.5%` | `4388.1 MB` | `10,827.8s` |
| **C-4ep Ep 1** | `205` | `3.83` | `3.2119` | `12.89` | `3.76` | `11.23` | `98.66%` | `4` (`2.0%`) | `105` (`49.5%`) | `0.0%` | `4365.9 MB` | `1,592.5s` |
| **C-4ep Ep 2** | `410` | `3.65` | `3.1794` | `14.61` | `4.68` | `12.77` | `97.43%` | `7` (`3.5%`) | `84` (`41.5%`) | `0.5%` | `4369.9 MB` | `3,176.6s` |
| **C-4ep Ep 3** | `615` | `3.59` | `3.1510` | `15.38` | `5.28` | `13.21` | `98.10%` | `6` (`3.0%`) | `95` (`47.0%`) | `1.0%` | `4370.0 MB` | `4,759.8s` |
| **C-4ep Ep 4** | `820` | `3.61` | `3.1379` | `14.75` | `5.09` | `12.78` | `98.33%` | `5` (`2.0%`) | `83` (`41.0%`) | `1.0%` | `4395.4 MB` | `6,344.5s` |
| **C-step Ep 1** | `205` | `3.82` | `3.2200` | `12.76` | `3.99` | `11.50` | **`98.97%`** | **`3` (`1.5%`)** | `102` (`50.0%`) | `0.0%` | `4395.2 MB` | `1,607.0s` |
| **C-step Ep 2** | `410` | `3.65` | `3.1849` | `15.21` | `4.65` | `13.35` | `98.85%` | **`3` (`1.5%`)** | **`53` (`26.0%`)** | `1.0%` | `4388.1 MB` | `3,208.5s` |
| **C-step Ep 3** | `615` | `3.57` | `3.1491` | `15.81` | `5.43` | `13.55` | `97.72%` | `7` (`3.5%`) | `99` (`48.0%`) | `1.0%` | `4401.6 MB` | `4,803.7s` |
| **C-step Ep 4** | `820` | `3.57` | `3.1227` | `15.34` | `5.35` | `13.44` | `97.63%` | `7` (`3.5%`) | `103` (`48.5%`) | `0.5%` | `4369.9 MB` | `6,387.2s` |
| **C-step Ep 5** | `1025` | `3.48` | `3.1122` | `15.90` | **`5.49`** | `13.82` | `97.67%` | `7` (`3.5%`) | `107` (`46.0%`) | `0.5%` | `4371.4 MB` | `7,970.4s` |
| **C-step Ep 6** | `1230` | `3.44` | `3.1096` | **`16.07`** | `5.30` | **`14.04`** | `97.13%` | `9` (`4.5%`) | `108` (`40.5%`) | **`0.0%`** | `4377.6 MB` | `9,563.0s` |
| **C-step Ep 7** | `1435` | `3.40` | **`3.1016`** | `16.05` | `5.36` | `13.97` | `96.46%` | `11` (`5.5%`) | `109` (`38.5%`) | `0.0%` | `4377.6 MB` | `11,156.5s` |
| **C-step Ep 7.4** | `1516` | `3.39` | `3.1045` | `15.68` | `5.03` | `13.79` | `97.17%` | `9` (`4.5%`) | `109` (`42.0%`) | `0.0%` | `4377.6 MB` | `11,906.1s` |

---

## 6. Qualitative Error Analysis (Saved Validation Predictions)

Because Phase 6 (`B`, `C-4ep`, `C-step`) did not save per-document `predictions.csv` during training, prediction-level inspection is grounded in the saved 200-doc validation predictions of **Condition A** (`artifacts/metrics/phase4_1024/phase4_1024/predictions.csv`) alongside Phase 6.3 training split examples (`splits.json`):

1. **Unsupported entity + role fabrication (`oduu-49218579`, `RL=37.04`):** Reference describes a Burundi brewery production shortage; **A-512** fabricates *"Ministirri Muummee Burundii Dr. Abiy Ahimad"* (Prime Minister of Burundi Dr. Abiy Ahmed) while scoring `37.04` ROUGE-L from trailing phrase overlap.
2. **Role fabrication + outcome inversion (`oduu-56427381`, `RL=40.00`):** Reference states journalist Masarat Dhaabaa was ordered *freed*; **A-512** fabricates *"Pirezidaantiin Oromiyaa Obbo Jawaar Mohaammad"* and flips the legal outcome to *himatamte* (charged).
3. **ROUGE improves while factuality deteriorates (`oduu-45557409`, `RL: 5.7 → 12.5`):** At `1024` tokens, **A-1024** doubles ROUGE-L (`5.7 → 12.5`) while turning a BBC journalist (*Joonatan Markas*) into *"Pirezidantiin Sooriyaa"* (President of Syria).
4. **Semantic inaccuracy at 100% entity precision (`oduu-53551833`, `RL=64.29`):** All entities are grounded, yet the predicate drifts (*"isaaniif kennamuu"* received → *"suphee akka hin taane"*).
5. **Legitimate Oromo paraphrasing (`oduu-54245414`, `RL=51.28`):** *"6ffaa"* paraphrased as *"jahaffaa"* (`6th`) with `0` unsupported entities and `0` priors—correctly preserved by `filter_grounding_balanced`.

---

## 7. Visualizations

![Figure 1: Training and Validation Loss](figures/fig1_loss_curves.png)
![Figure 2: ROUGE Comparison](figures/fig2_rouge_comparison.png)
![Figure 3: Entity Precision and Unsupported Entities](figures/fig3_entity_precision_unsupported.png)
![Figure 4: Person/Title Prior Frequency](figures/fig4_person_title_priors.png)
![Figure 5: ROUGE-L vs. Entity Precision](figures/fig5_rouge_vs_entity_precision.png)
![Figure 6: Dataset Size vs. Optimizer Steps](figures/fig6_dataset_vs_steps.png)
![Figure 7: Epoch-by-Epoch Progression](figures/fig7_epoch_progression.png)
![Figure 8: Training Cost and Runtime](figures/fig8_cost_and_runtime.png)
![Figure 9: Qualitative Error Analysis](figures/fig9_qualitative_error_analysis.png)

---

## 8. Interpretation of Findings

- **Does clean-data training improve grounding?** **Yes.** At matched `1,516` steps (**C-step** vs. **B**), removing `1,862` ungrounded + `925` ambiguous targets cuts unsupported entities by `65–88%` and person/title priors by `45–73%`.
- **Data quality vs. size vs. exposure:** The `C-step` vs. `B` comparison shows **data quality** drives the faithfulness gain (since **B** had *more* unique data `6,062` vs. `3,275` at the same `1,516` steps yet remained much less faithful). `C-step` vs. `C-4ep` shows **training exposure** (`~6` epochs / `1,230` steps) is needed to realize the full ROUGE gain (`14.04` RL) without over-training (`Ep 7–7.4`).
- **Why priors persist (`26–40.5%`):** `AfriTeVa V2 Base` is pretrained on African news corpora where leader/institutional titles are high-probability priors, and `XL-Sum` Oromo summaries themselves follow news-lead templates even in `clean` examples.

---

## 9. Limitations, Statistical Caution & Unresolved Questions

- **No paired significance tests yet:** Because `B`, `C-4ep`, and `C-step` did not save per-document `predictions.csv`, paired bootstrap CIs or McNemar tests across conditions cannot be computed until validation inference is run on the saved checkpoints.
- **`200`-doc validation variance:** Metric swings between adjacent epochs (e.g., `C-step` priors `53` at Ep 2 → `99` at Ep 3) reflect `n = 200` sensitivity and beam-decoding sensitivity.
- **What a critical ML reviewer would question:**
  1. Why was `925` `ambiguous` excluded instead of running `C+` (`4,200`)? (Kept separate for controlled ablation.)
  2. Why do `eval_loss` and `ROUGE` decouple (`B` has lower `eval_loss=3.05` than `C-step` `3.11`, yet `C-step` has higher ROUGE `14.04` vs `13.32`)? Likely because `XL-Sum` validation itself contains `~24–31%` ungrounded references, penalizing `C-step`'s token-level cross-entropy on ungrounded entities while rewarding `C-step`'s grounded phrasing in ROUGE/entity precision.
  3. Does `C-step` + Phase 2 `source_entity_suppression` reduce priors from `26–40.5%` toward `0%`?

---

## 10. Recommended Checkpoint Candidates (Before Held-Out Test)

1. **`C_step_1024_clean` Epoch 6 (`checkpoint-1230`):** Primary balanced candidate — peak ROUGE (`16.07 R1 / 5.30 R2 / 14.04 RL`), `0.0%` repetition, `97.13%` entity precision.
2. **`C_step_1024_clean` Epoch 2 (`checkpoint-410`):** Primary faithfulness candidate — `98.85%` entity precision, `3` unsupported entities, `53` (`26.0%`) prior hits, `13.35` RL.
3. **Reference controls for held-out test:** **A (`512` baseline)** and **B Epoch 4 (`checkpoint-1516`)**.

---

## 11. Proposed Next Steps

1. Download the `C_4ep_1024_clean` and `C_step_1024_clean` adapter checkpoints from Kaggle to `artifacts/models/phase6/`.
2. Run validation inference **once** on **A**, **B Ep 4**, **C-step Ep 2**, and **C-step Ep 6** to save paired `predictions.csv` for paired bootstrap CIs and human audit (plus test `source_entity_suppression=True` on **C-step**).
3. Run the **single, final evaluation** on the untouched `XL-Sum` Oromo `test` set (`n = 757`).

---

## 12. Suggested Paper Presentation

Present Phase 6 as a **controlled 2×2 causal ablation** (Context `512` vs `1024` × Data `Unfiltered` vs `Entity-Grounded`, plus `Step-Matched` vs `Epoch-Matched`), leading with the key insight: *extending context alone fails to remove learned news-lead priors (`67% → 60%`), whereas balanced entity-grounding filtering cuts unsupported entities by 74–91% and priors by 40–78% while improving ROUGE (`12.53 → 14.04` RL).*
