# Agent handoff: run Afaan Oromoo MMS zero-shot eval on Kaggle

**For:** a teammate (or their coding agent) with a working Kaggle account + GPU quota  
**Owner:** Bemnet / Group 07 — repo `BemnetMussa/afaan-oromoo-asr-summarizer`  
**Goal:** Run **one** notebook end-to-end on Kaggle GPU, then send Bemnet the two output files.  
**Do not** start any other training job. Do not change the notebook code unless the run fails.

---

## What this experiment is (1 paragraph)

We already have a Whisper-small + LoRA speech-to-text model at **26.54% WER** on Sagalee **dev**. This run scores Meta’s **MMS-1B** model with its built-in Oromo adapter (`orm`), **with no training on Sagalee**, on the **same** Sagalee **dev** set (`n=2,387`), same text normalizer, same metrics. It answers: “Does a different architecture with native Oromo support beat or approach our Whisper baseline without fine-tuning?” Expected wall time: **15–40 minutes** on one T4.

---

## Prerequisites (agent must verify)

1. Kaggle API credentials exist: `~/.kaggle/kaggle.json` (or `KAGGLE_USERNAME` + `KAGGLE_KEY` env vars).
2. `kaggle` CLI works: `kaggle --version`.
3. Account has **GPU** quota left and can run a GPU notebook.
4. Internet is allowed for the kernel (needed to download `facebook/mms-1b-all` and Sagalee).

If any of these fail, stop and tell the human. Do not invent credentials.

---

## Exact steps (do in order)

### 1. Get the notebook folder

```bash
git clone https://github.com/BemnetMussa/afaan-oromoo-asr-summarizer.git
cd afaan-oromoo-asr-summarizer/notebooks/18_mms_zero_shot_eval
```

Confirm these two files exist:

- `18_mms_zero_shot_eval.ipynb`
- `kernel-metadata.json`

### 2. Point the kernel at THIS teammate’s Kaggle username

Open `kernel-metadata.json`. Replace **only** the username part of `id` (keep the slug):

**Before (Bemnet’s account):**
```json
"id": "bemnetmussa/afaan-oromoo-mms-zero-shot-eval"
```

**After (teammate’s account):**
```json
"id": "<TEAMMATE_KAGGLE_USERNAME>/afaan-oromoo-mms-zero-shot-eval"
```

Also set / keep:

```json
"title": "afaan-oromoo-mms-zero-shot-eval",
"code_file": "18_mms_zero_shot_eval.ipynb",
"language": "python",
"kernel_type": "notebook",
"is_private": true,
"enable_gpu": true,
"enable_tpu": false,
"enable_internet": true,
"dataset_sources": [],
"competition_sources": [],
"kernel_sources": [],
"model_sources": []
```

**Do not** attach Whisper datasets. This notebook needs **internet only** (downloads MMS + Sagalee itself).

### 3. Push and run

```bash
kaggle kernels push -p .
```

Expected message: kernel successfully pushed, with a URL like  
`https://www.kaggle.com/code/<TEAMMATE_KAGGLE_USERNAME>/afaan-oromoo-mms-zero-shot-eval`

### 4. Poll until finished

```bash
kaggle kernels status <TEAMMATE_KAGGLE_USERNAME>/afaan-oromoo-mms-zero-shot-eval
```

Keep checking every 1–2 minutes until status is one of:

| Status | Meaning | Action |
| :--- | :--- | :--- |
| `RUNNING` / `QUEUED` | Still going | Wait |
| `COMPLETE` | Success | Go to step 5 |
| `ERROR` / `CANCELLED` | Failed | Download the `.log`, do **not** silently retry more than once; report the error to Bemnet |

Hard timeout: if still running after **90 minutes**, stop polling and report.

### 5. Download the results

```bash
mkdir -p ~/mms_out
kaggle kernels output <TEAMMATE_KAGGLE_USERNAME>/afaan-oromoo-mms-zero-shot-eval -p ~/mms_out
ls -la ~/mms_out
```

**Required files to send Bemnet** (must exist):

1. `mms_zero_shot_dev.json` — metrics (WER/CER, buckets, error breakdown)
2. `mms_zero_shot_dev_predictions.csv` — per-clip transcripts

Optional but useful: the kernel `.log` file.

### 6. Quick sanity check before sending

In the log or JSON, confirm:

- Overall WER printed for MMS (any number is fine; it should not be empty).
- Bucket counts roughly: many `seen_exact`, some `unseen` (dev has 1872 seen / 503 unseen).
- No Python traceback at the end of the log.

Compare reference (our Whisper, same set): **26.54% WER** with 4-beam decoding. MMS may be better or worse; either result is useful.

### 7. Send back to Bemnet

Send a zip or the two files above, plus:

- Teammate Kaggle username
- Kernel URL
- Wall time / whether status was `COMPLETE`
- The printed overall WER line from the log (copy-paste)

---

## Success criteria (definition of done)

- [ ] Kernel status `COMPLETE`
- [ ] `mms_zero_shot_dev.json` downloaded
- [ ] `mms_zero_shot_dev_predictions.csv` downloaded
- [ ] Files delivered to Bemnet

---

## Out of scope (do not do)

- Do **not** start Whisper full fine-tuning.
- Do **not** re-run notebooks 15–17 unless asked.
- Do **not** make the kernel public unless asked.
- Do **not** commit secrets (`kaggle.json`) to git.
- Do **not** change evaluation code to “improve” the score.

---

## If Bemnet already started it on his account

First check: https://www.kaggle.com/code/bemnetmussa/afaan-oromoo-mms-zero-shot-eval  

- If **COMPLETE**: download outputs from that kernel instead; no need to re-run.  
- If **ERROR** or teammate was asked to take over: follow Option steps 1–7 above on the teammate account.
