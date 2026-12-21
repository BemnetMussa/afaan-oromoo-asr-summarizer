# Phase 6 Findings Summary (`AfriTeVa V2 Base`, 1024 Tokens)

**Status:** Validation-only analysis complete (`n = 200`, `50%` clean Qubee + `50%` ASR-style). Held-out `test` set (`n = 757`) untouched.

## Bottom Line
Filtering `XL-Sum` Oromo training data to `3,275` entity-grounded examples (**C-step**) **simultaneously improved ROUGE and cut entity hallucinations**, outperforming both the `512` baseline (**A**) and `1024`-token unfiltered training (**B**).

| Condition | Context & Data | ROUGE-1 / 2 / L | Entity Prec. (canon) | Unsupported Entities | Person/Title Priors |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **A (Baseline)** | `512`, `6,062` unfilt. | `14.51 / 4.74 / 12.53` | `90.03%` | `34` (`14.5%` docs) | `241` (`67.0%` docs) |
| **B (Ep 4)** | `1024`, `6,062` unfilt. | `15.56 / 5.30 / 13.32` | `92.26%` | `26` (`11.0%` docs) | `196` (`60.0%` docs) |
| **C-step (Ep 2)** | `1024`, `3,275` clean | `15.21 / 4.65 / 13.35` | **`98.85%`** | **`3` (`1.5%` docs)** | **`53` (`26.0%` docs)** |
| **C-step (Ep 6)** | `1024`, `3,275` clean | **`16.07 / 5.30 / 14.04`** | `97.13%` | `9` (`4.5%` docs) | `108` (`40.5%` docs) |

## What Worked, What Didn't, and What's Next
- **Worked:** Data quality (`filter_grounding_balanced`) + matched optimizer budget (`C-step` Ep 6) beat **B** on ROUGE (`+0.72` RL) while cutting unsupported entities by `65–88%` and priors by `45–73%`.
- **Didn't work alone:** `1024` context without data filtering (**B**) left `60%` of summaries with person/title priors; training past Ep 6 on `3,275` examples (`Ep 7–7.4`) caused mild overfitting (`14.04 → 13.79` RL).
- **Caveats:** Per-doc predictions for **B**/**C** were not saved during training (so paired significance tests await validation inference), and `26–40.5%` of summaries still trigger priors.
- **Recommended candidates for final test:** **C-step Ep 6 (`checkpoint-1230`)** (best balance) and **C-step Ep 2 (`checkpoint-410`)** (peak faithfulness), alongside **A** and **B Ep 4**.
