# Phase 7 — Validation Prediction Export Integrity Report

- **Documents:** `200` unique `XL-Sum` Oromo validation documents (`100` clean Qubee + `100` ASR-style, `seed=43`, `shuffle=False`).
- **Alignment:** Verified identical `doc_id` order, `source`, and `reference` across **A**, **B**, **C-Ep2**, and **C-Ep6** (`0` duplicates, `0` missing).
- **Generation settings:** `num_beams=4`, `no_repeat_ngram_size=3`, `max_new_tokens=96`, `length_penalty=1.0`, `early_stopping=True`, `entity_guard=False`, `source_entity_suppression=False`, `faithfulness_rerank=False`.
- **Device / Batch Size:** `cuda` (`batch_size=2`).
- **Held-out test set (`757`):** Untouched (`false`).

## Checkpoint Verification & Metric Reproduction vs. Phase 6 Logs

| Model | Checkpoint (`global_step`) | `max_input` | Reproduced R1 / R2 / RL | Phase 6 R1 / R2 / RL | Reproduced EntPrec / PriorHits | Phase 6 EntPrec / PriorHits |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **A** | `afriteva_title_free_om` (`None`) | `512` | `14.51 / 4.74 / 12.53` | `14.51 / 4.74 / 12.53` | `90.03% / 241` | `90.03% / 241` |
| **B** | `B_1024_unfiltered/checkpoint-1516` (`1516`) | `1024` | `15.56 / 5.3 / 13.32` | `15.56 / 5.3 / 13.32` | `92.26% / 196` | `92.26% / 196` |
| **C-Ep2** | `C_step_1024_clean/checkpoint-410` (`410`) | `1024` | `15.21 / 4.65 / 13.35` | `15.21 / 4.65 / 13.35` | `98.85% / 53` | `98.85% / 53` |
| **C-Ep6** | `C_step_1024_clean/checkpoint-1230` (`1230`) | `1024` | `16.07 / 5.3 / 14.04` | `16.07 / 5.3 / 14.04` | `97.13% / 108` | `97.13% / 108` |
