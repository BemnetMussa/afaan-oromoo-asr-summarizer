"""Generate Kaggle notebooks for Phase 6 grounding-aware AfriTeVa V2 Base training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def md_cell(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code_cell(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source.splitlines(keepends=True)}


def build_notebook(condition: str, smoke_test: bool, eval_baseline_a: bool) -> dict:
    cells = [
        md_cell(
            """# Phase 6 — Grounding-Aware Fine-Tuning (`AfriTeVa V2 Base`, 1024 Tokens)

Controlled Kaggle T4 (`16 GB`) notebook for `scripts/train_phase6_afriteva.py`:
- **A (`A_baseline_512`):** Existing `artifacts/models/afriteva_title_free_om` (validation-only eval, untouched).
- **B (`B_1024_unfiltered`):** `1024`-token LoRA on `6,062` unfiltered leak-free train examples (`4` epochs, `~1,516` steps).
- **C-4ep (`C_4ep_1024_clean`):** `1024`-token LoRA on `3,275` balanced-clean examples (`4` epochs, `~820` steps).
- **C-step (`C_step_1024_clean`):** `1024`-token LoRA on `3,275` balanced-clean examples (`1,516` steps, step-matched to **B**).

**Safeguards:**
- `925` `ambiguous` and `1,862` `excluded` examples are excluded from **C-4ep** and **C-step**.
- Every epoch checkpoint is saved (`save_total_limit=None`, `load_best_model_at_end=False`).
- Validation ROUGE and factuality metrics are logged separately on `validation` only; held-out `test` (`n = 757`) is untouched."""
        ),
        md_cell("## 1. Environment & Repository Setup"),
        code_cell(
            """import os, subprocess, sys
from pathlib import Path

REPO_URL = "https://github.com/BemnetMussa/afaan-oromoo-asr-summarizer.git"
BRANCH = "research/phase1-diverse-decoding"

if not Path("scripts/train_phase6_afriteva.py").exists():
    repo_dir = Path("/tmp/afaan-oromoo-research")
    if not repo_dir.exists():
        for attempt in range(2):
            try:
                subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO_URL, str(repo_dir)], check=True)
                break
            except subprocess.CalledProcessError:
                if attempt == 1:
                    raise
                subprocess.run(["rm", "-rf", str(repo_dir)], check=False)
    os.chdir(repo_dir)

subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rouge-score", "evaluate", "datasets==3.6.0"], check=True)
print("Working directory:", os.getcwd())"""
        ),
        md_cell("## 2. Select Condition & Smoke-Test Guard"),
        code_cell(
            f"""import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # Single T4: bs=2 * grad_accum=8 = exact effective batch size 16

# Choose one of: "B_1024_unfiltered", "C_4ep_1024_clean", "C_step_1024_clean"
CONDITION = {condition!r}
SMOKE_TEST = {smoke_test!r}  # Keep True for 64-example 1-epoch preflight; set False for full run
OUTPUT_ROOT = "/kaggle/working/phase6_outputs"
EVAL_BASELINE_A = {eval_baseline_a!r}  # Set True to also evaluate existing Condition A on validation only"""
        ),
        md_cell("## 3. Preflight Dry-Run (Deterministic Splits & Zero-Leakage Check)"),
        code_cell(
            """import subprocess, sys

cmd = [
    sys.executable,
    "scripts/train_phase6_afriteva.py",
    "--condition", CONDITION,
    "--output-root", OUTPUT_ROOT,
    "--dry-run",
]
if SMOKE_TEST:
    cmd.append("--smoke-test")
subprocess.run(cmd, check=True)"""
        ),
        md_cell("## 4. Run Training (Saves Every Epoch & Logs ROUGE + Factuality Separately)"),
        code_cell(
            """import subprocess, sys

cmd = [
    sys.executable,
    "scripts/train_phase6_afriteva.py",
    "--condition", CONDITION,
    "--output-root", OUTPUT_ROOT,
    "--batch-size", "2",
    "--grad-accum", "8",
    "--eval-batch-size", "8",
]
if SMOKE_TEST:
    cmd.append("--smoke-test")
subprocess.run(cmd, check=True)

if EVAL_BASELINE_A:
    subprocess.run(
        [
            sys.executable,
            "scripts/train_phase6_afriteva.py",
            "--eval-baseline-a",
            "--output-root", OUTPUT_ROOT,
            "--max-val-samples", "200",
        ],
        check=True,
    )"""
        ),
        md_cell("## 5. Review Validation Epoch Metrics (ROUGE & Factuality Reported Separately)"),
        code_cell(
            """import pandas as pd
from pathlib import Path

sub = Path(OUTPUT_ROOT) / ("smoke_test" if SMOKE_TEST else "") / CONDITION / "epoch_metrics.csv"
if sub.exists():
    display(pd.read_csv(sub))
else:
    print("No epoch_metrics.csv found at", sub)"""
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase 6 Kaggle notebook.")
    parser.add_argument("--condition", default="C_4ep_1024_clean")
    parser.add_argument("--out-dir", type=Path, default=Path("notebooks/28_phase6_grounding_train"))
    parser.add_argument("--nb-name", default=None)
    parser.add_argument("--kernel-id", default="bemnetmussa/afaan-oromoo-phase6-grounding")
    parser.add_argument("--title", default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--eval-baseline-a", action="store_true")
    args = parser.parse_args()

    nb_name = args.nb_name or f"{args.out_dir.name}.ipynb"
    nb_path = args.out_dir / nb_name
    meta_path = args.out_dir / "kernel-metadata.json"
    title = args.title or args.kernel_id.split("/")[-1]

    notebook = build_notebook(args.condition, args.smoke_test, args.eval_baseline_a)
    kernel_metadata = {
        "id": args.kernel_id,
        "title": title,
        "code_file": nb_path.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    nb_path.write_text(json.dumps(notebook, indent=2) + "\n", encoding="utf-8")
    meta_path.write_text(json.dumps(kernel_metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Created {nb_path} ({len(notebook['cells'])} cells) and {meta_path}")


if __name__ == "__main__":
    main()

