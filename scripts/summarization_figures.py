"""Figures for the honest summarizer evaluation (notebook 16).

Reads only saved artifacts:
  artifacts/metrics/mbart/honest_eval_results.json
  artifacts/metrics/mbart/honest_eval_predictions.csv
  artifacts/metrics/mbart/summarization_data_audit.json   (lead / title baselines)

Usage: python scripts/summarization_figures.py [OUT_DIR]
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "artifacts/metrics/mbart"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs/figures/summarization"

# Published XL-Sum Oromo test results (article text only as input).
PUBLISHED = [
    ("mT5-base\nHasan 2021", 18.70, 6.17, 16.19),
    ("AfriTeVa V2\nbase, 2023", 18.5, 6.1, 16.0),
    ("AfriTeVa V2\nLarge, 2024", 22.1, 7.9, 19.0),
]

BLUE, TEAL, ORANGE, GREY, GREEN, RED = "#2563eb", "#0d9488", "#ea580c", "#94a3b8", "#16a34a", "#dc2626"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def load():
    res = json.load(open(METRICS / "honest_eval_results.json"))["results"]
    base = json.load(open(METRICS / "summarization_data_audit.json"))["baselines_test"]
    with open(METRICS / "honest_eval_predictions.csv", newline="") as f:
        bullets = [len([b for b in row["E_08_asr_bullets"].split(" || ") if b.strip()]) for row in csv.DictReader(f)]
    return res, base, bullets


def bar_labels(ax, bars, fmt="{:.2f}", pad=0.3):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + pad, fmt.format(b.get_height()),
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")


def fig_fair_comparison(res, base):
    """ROUGE-1/2/L for every system that sees the article only, plus the title-fed scores for contrast."""
    rows = [
        ("Ours 08\narticle only", res["B_08_text_512"], BLUE),
        ("Ours 08\nASR-style text", res["D_08_asr_text_512"], BLUE),
        ("Ours 08\nbullets", res["E_08_asr_bullets"], BLUE),
        ("Lead-1\n(first sentence)", base["lead1_first_sentence"], GREY),
        ("Lead-2\n(first 2 sentences)", base["lead2_first_two_sentences"], GREY),
    ]
    rows += [(n, {"rouge1": r1, "rouge2": r2, "rougeL": rl}, GREEN) for n, r1, r2, rl in PUBLISHED]
    rows += [
        ("Ours 08\ntitle + article", res["A_08_title_text_512"], "#93c5fd"),
        ("Title copied\nas summary", base["title_as_summary"], ORANGE),
    ]

    fig, ax = plt.subplots(figsize=(13, 4.8))
    w = 0.27
    for i, (name, r, color) in enumerate(rows):
        bars = ax.bar([i - w, i, i + w], [r["rouge1"], r["rouge2"], r["rougeL"]], w,
                      color=color, alpha=1.0, edgecolor="white")
        bars[1].set_alpha(0.75)
        bars[2].set_alpha(0.5)
        bar_labels(ax, bars[:1])
    ax.axvspan(7.5, 9.5, color="#f1f5f9", zorder=0)
    ax.text(8.5, 29.6, "Model also receives the title\n(not available in broadcasts)", ha="center", fontsize=8.5, color="#475569")
    ax.axvspan(-0.5, 7.5, color="#ffffff", zorder=0)
    ax.text(3.5, 30.6, "Article text only (fair comparison, and what a broadcast transcript gives us)",
            ha="center", fontsize=8.5, color="#475569")
    ax.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=8.5)
    ax.set_ylim(0, 32)
    ax.set_ylabel("Score (F1 x 100, higher is better)")
    ax.set_title("XL-Sum Oromo test (n=757): on article text alone our summarizer scores below copying the first sentence",
                 fontweight="bold", fontsize=11)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#334155", alpha=a, label=l) for a, l in ((1, "ROUGE-1"), (0.75, "ROUGE-2"), (0.5, "ROUGE-L"))]
              + [Patch(color=BLUE, label="Ours (08 adapter)"), Patch(color=GREY, label="Trivial baseline"),
                 Patch(color=GREEN, label="Published (article only)"), Patch(color=ORANGE, label="Title-copy baseline")],
              loc="upper left", fontsize=8, ncol=2, frameon=False, bbox_to_anchor=(0.0, 0.92))
    fig.tight_layout()
    fig.savefig(OUT / "fig6_fair_comparison.png", dpi=160)
    plt.close(fig)


def fig_title_dependence(res):
    """What happens when the title is removed: score falls and the model starts copying the opening."""
    names = [("A_08_title_text_512", "Title +\narticle"), ("B_08_text_512", "Article\n512 tok"),
             ("C_08_text_1024", "Article\n1024 tok"), ("D_08_asr_text_512", "ASR-style\ntext"),
             ("E_08_asr_bullets", "Bullets"), ("A10_noise_aware_title_text_512", "Noise-aware\n10, title")]
    colors = ["#93c5fd", BLUE, BLUE, BLUE, BLUE, TEAL]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    panels = [("rouge1", "ROUGE-1", "Score drops by 8 points without the title"),
              ("lead_copy_pct", "% of summaries copying the opening*", "...because the model falls back to copying"),
              ("pred_words_mean", "Words per summary", "Bullets give longer summaries (2.6 per article)")]
    for ax, (key, ylabel, title) in zip(axes, panels):
        vals = [res[k][key] for k, _ in names]
        bars = ax.bar(range(len(names)), vals, color=colors, edgecolor="white")
        bar_labels(ax, bars, "{:.1f}", pad=max(vals) * 0.01)
        ax.set_xticks(range(len(names)), [n for _, n in names], fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylim(0, max(vals) * 1.18)
    axes[1].text(5.45, axes[1].get_ylim()[1] * 0.95, "human references: 0%", color=RED, fontsize=8.5, ha="right", va="top")
    axes[2].axhline(res["reference_summaries"]["pred_words_mean"], color=RED, ls="--", lw=1)
    axes[2].text(-0.45, res["reference_summaries"]["pred_words_mean"] + 0.8, "human references: 19.3",
                 color=RED, fontsize=8, ha="left")
    fig.text(0.5, 0.005, "*more than 80% of the summary's words come from the first 300 characters of the source "
             "(for bullets: of any chunk of the source). n=757 XL-Sum Oromo test articles.", ha="center", fontsize=8, color="#475569")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "fig7_title_dependence.png", dpi=160)
    plt.close(fig)


def fig_bullets_and_faithfulness(res, bullets):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.4]})
    counts = Counter(bullets)
    xs = sorted(counts)
    bars = axes[0].bar(xs, [counts[x] for x in xs], color=BLUE, edgecolor="white")
    bar_labels(axes[0], bars, "{:.0f}", pad=4)
    axes[0].set_xlabel("Bullets per article")
    axes[0].set_ylabel("Articles")
    axes[0].set_title(f"Chunk-then-summarize: {sum(bullets) / len(bullets):.2f} bullets per article on average",
                      fontsize=10, fontweight="bold")
    axes[0].set_xticks(xs)

    names = [("reference_summaries", "Human\nreferences", RED), ("A_08_title_text_512", "08 title +\narticle", "#93c5fd"),
             ("B_08_text_512", "08 article\nonly", BLUE), ("D_08_asr_text_512", "08 ASR-style\ntext", BLUE),
             ("E_08_asr_bullets", "08\nbullets", BLUE), ("A10_noise_aware_title_text_512", "Noise-aware 10\ntitle + article", TEAL)]
    vals = [res[k]["pct_summaries_with_unsupported_entity"] for k, _, _ in names]
    bars = axes[1].bar(range(len(names)), vals, color=[c for *_, c in names], edgecolor="white")
    bar_labels(axes[1], bars, "{:.1f}%", pad=0.3)
    axes[1].set_xticks(range(len(names)), [n for _, n, _ in names], fontsize=8)
    axes[1].set_ylabel("% of summaries with a name\nnot found in the source")
    axes[1].set_title("Invented names are rare, mostly because the model copies", fontsize=10, fontweight="bold")
    axes[1].set_ylim(0, max(vals) * 1.2)
    fig.text(0.5, 0.005, "Name = run of capitalised words; supported if any word shares a 5-letter prefix with a source word. "
             "Lowercase ASR-style output hides some names, so its rate is a lower bound.", ha="center", fontsize=8, color="#475569")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "fig8_bullets_and_faithfulness.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    res, base, bullets = load()
    fig_fair_comparison(res, base)
    fig_title_dependence(res)
    fig_bullets_and_faithfulness(res, bullets)
    print("wrote", *sorted(p.name for p in OUT.glob("fig[678]_*.png")))
