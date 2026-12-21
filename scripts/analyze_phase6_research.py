"""Generate publication-quality Phase 6 research figures from verified artifact files."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PHASE6_DIR = Path("artifacts/models/phase6")
OUT_DIR = PHASE6_DIR / "analysis" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Consistent publication-style rcParams
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.titlesize": 13,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    }
)

COLORS = {
    "A": "#64748b",       # Slate gray
    "B": "#d97706",       # Amber/orange
    "C4": "#2563eb",      # Blue
    "Cs": "#059669",      # Emerald green
    "bad": "#dc2626",     # Red
    "amb": "#eab308",     # Yellow
}


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def load_data() -> dict:
    a = json.loads((PHASE6_DIR / "A_baseline_512" / "validation_metrics.json").read_text())
    b_ep = json.loads((PHASE6_DIR / "B_1024_unfiltered" / "epoch_metrics.json").read_text())
    c4_ep = json.loads((PHASE6_DIR / "C_4ep_1024_clean" / "epoch_metrics.json").read_text())
    cs_ep = json.loads((PHASE6_DIR / "C_step_1024_clean" / "epoch_metrics.json").read_text())
    b_ts = json.loads((PHASE6_DIR / "B_1024_unfiltered" / "checkpoint-1516" / "trainer_state.json").read_text())
    splits = json.loads(Path("artifacts/data/phase6_grounding/splits.json").read_text())
    return {"A": a, "B": b_ep, "C4": c4_ep, "Cs": cs_ep, "B_ts": b_ts, "splits": splits}


def fig1_loss_curves(d: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    for key, label, col, mk in [
        ("B", "B (1024 unfiltered, 4 ep)", COLORS["B"], "s"),
        ("C4", "C-4ep (1024 clean, 4 ep)", COLORS["C4"], "^"),
        ("Cs", "C-step (1024 clean, 1516 steps)", COLORS["Cs"], "o"),
    ]:
        rows = d[key]
        steps = [r["global_step"] for r in rows]
        # HuggingFace Trainer accumulates loss over grad_accum=8 micro-batches
        tloss_norm = [r["train_loss"] / 8.0 for r in rows]
        eloss = [r["eval_loss"] for r in rows]
        ax1.plot(steps, tloss_norm, marker=mk, color=col, lw=2, label=label)
        ax2.plot(steps, eloss, marker=mk, color=col, lw=2, label=label)

    # Also plot B's 50-step trajectory from trainer_state.json
    b_steps = [x["step"] for x in d["B_ts"]["log_history"] if "loss" in x]
    b_loss = [x["loss"] / 8.0 for x in d["B_ts"]["log_history"] if "loss" in x]
    ax1.plot(b_steps, b_loss, color=COLORS["B"], alpha=0.35, lw=1.2, ls=":", label="B 50-step train loss")

    ax1.set_title("Normalized Training Loss (train_loss / 8)")
    ax1.set_xlabel("Optimizer Step")
    ax1.set_ylabel("Per-Microbatch Cross-Entropy Loss")
    ax1.legend(loc="upper right")

    ax2.set_title("Validation Loss (757 Val Examples)")
    ax2.set_xlabel("Optimizer Step")
    ax2.set_ylabel("Validation Cross-Entropy Loss")
    ax2.annotate(
        "C-step Ep 7–7.4\nloss plateaus (3.102→3.105)",
        xy=(1435, 3.1016),
        xytext=(920, 3.165),
        arrowprops=dict(arrowstyle="->", color=COLORS["Cs"], lw=1.2),
        fontsize=8.5,
        color=COLORS["Cs"],
        fontweight="bold",
    )
    ax2.legend(loc="upper right")
    fig.suptitle("Figure 1: Training and Validation Loss Dynamics Across Optimizer Steps")
    fig.tight_layout()
    save_fig(fig, "fig1_loss_curves")


def fig2_rouge_comparison(d: dict) -> None:
    labels = [
        "A\n(512 Base)",
        "B Ep 4\n(1024 Unfilt.)",
        "C-4ep Ep 3\n(Clean Peak RL)",
        "C-4ep Ep 4\n(Clean Final)",
        "C-step Ep 2\n(Clean Faith.)",
        "C-step Ep 6\n(Clean Peak RL)",
        "C-step Ep 7.4\n(Clean Final)",
    ]
    entries = [
        d["A"]["rouge"],
        d["B"][3]["rouge"],
        d["C4"][2]["rouge"],
        d["C4"][3]["rouge"],
        d["Cs"][1]["rouge"],
        d["Cs"][5]["rouge"],
        d["Cs"][7]["rouge"],
    ]
    r1 = [e["rouge1"] for e in entries]
    r2 = [e["rouge2"] for e in entries]
    rl = [e["rougeL"] for e in entries]

    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(11, 4.5))
    b1 = ax.bar(x - w, r1, w, label="ROUGE-1", color="#1d4ed8")
    b2 = ax.bar(x, r2, w, label="ROUGE-2", color="#0ea5e9")
    b3 = ax.bar(x + w, rl, w, label="ROUGE-L", color="#10b981")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.2, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 18.8)
    ax.set_ylabel("ROUGE F1 Score (0–100)")
    ax.set_title("Figure 2: Validation ROUGE-1 / 2 / L Across Experimental Conditions (n = 200, 50/50 Clean+ASR)")
    ax.legend(loc="upper left", ncol=3)
    fig.tight_layout()
    save_fig(fig, "fig2_rouge_comparison")


def fig3_entity_precision_unsupported(d: dict) -> None:
    labels = [
        "A (512)",
        "B Ep 1",
        "B Ep 4",
        "C-4ep Ep 3",
        "C-4ep Ep 4",
        "C-step Ep 2",
        "C-step Ep 6",
        "C-step Ep 7.4",
    ]
    rows = [
        ("A", d["A"]["factuality_canonical"]),
        ("B", d["B"][0]["factuality_canonical"]),
        ("B", d["B"][3]["factuality_canonical"]),
        ("C4", d["C4"][2]["factuality_canonical"]),
        ("C4", d["C4"][3]["factuality_canonical"]),
        ("Cs", d["Cs"][1]["factuality_canonical"]),
        ("Cs", d["Cs"][5]["factuality_canonical"]),
        ("Cs", d["Cs"][7]["factuality_canonical"]),
    ]
    prec = [r[1]["entity_precision_source_pct"] for r in rows]
    unsup = [r[1]["entities_unsupported"] for r in rows]
    cols = [COLORS[r[0]] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    x = np.arange(len(labels))
    bars1 = ax1.bar(x, prec, color=cols, width=0.6)
    for bar, v in zip(bars1, prec):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.25, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    ax1.set_ylim(85, 101)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=25, ha="right")
    ax1.set_ylabel("Canonical Entity Precision (%)")
    ax1.set_title("Source Entity Precision (Higher is Better)")

    bars2 = ax2.bar(x, unsup, color=cols, width=0.6)
    for bar, v in zip(bars2, unsup):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v}", ha="center", va="bottom", fontsize=8.5)
    ax2.set_ylim(0, 40)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=25, ha="right")
    ax2.set_ylabel("Unsupported Entity Count (200 Docs)")
    ax2.set_title("Unsupported Entities (Lower is Better)")

    fig.suptitle("Figure 3: Canonical Entity Precision and Unsupported Entity Counts (Validation, n = 200)")
    fig.tight_layout()
    save_fig(fig, "fig3_entity_precision_unsupported")


def fig4_person_title_priors(d: dict) -> None:
    labels = [
        "A (512)",
        "B Ep 1",
        "B Ep 4",
        "C-4ep Ep 3",
        "C-4ep Ep 4",
        "C-step Ep 2",
        "C-step Ep 6",
        "C-step Ep 7.4",
    ]
    rows = [
        ("A", d["A"]["factuality_canonical"]),
        ("B", d["B"][0]["factuality_canonical"]),
        ("B", d["B"][3]["factuality_canonical"]),
        ("C4", d["C4"][2]["factuality_canonical"]),
        ("C4", d["C4"][3]["factuality_canonical"]),
        ("Cs", d["Cs"][1]["factuality_canonical"]),
        ("Cs", d["Cs"][5]["factuality_canonical"]),
        ("Cs", d["Cs"][7]["factuality_canonical"]),
    ]
    hits = [r[1]["person_title_prior_hits"] for r in rows]
    pcts = [r[1]["pct_summaries_with_person_title_prior"] for r in rows]
    cols = [COLORS[r[0]] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    x = np.arange(len(labels))
    b1 = ax1.bar(x, hits, color=cols, width=0.6)
    for bar, v in zip(b1, hits):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 4, f"{v}", ha="center", va="bottom", fontsize=8.5)
    ax1.set_ylim(0, 275)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=25, ha="right")
    ax1.set_ylabel("Person/Title Prior Hits (Canonical)")
    ax1.set_title("Total Person/Title Prior Hits (200 Docs)")

    b2 = ax2.bar(x, pcts, color=cols, width=0.6)
    for bar, v in zip(b2, pcts):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    ax2.set_ylim(0, 78)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=25, ha="right")
    ax2.set_ylabel("Summaries with >=1 Prior Hit (%)")
    ax2.set_title("Share of Summaries Affected by Priors")

    fig.suptitle("Figure 4: Person/Title Prior Hallucination Frequency (Canonical, Validation n = 200)")
    fig.tight_layout()
    save_fig(fig, "fig4_person_title_priors")


def fig5_rouge_vs_entity_precision(d: dict) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 5.4))

    # Plot A
    a_rl = d["A"]["rouge"]["rougeL"]
    a_ep = d["A"]["factuality_canonical"]["entity_precision_source_pct"]
    ax.scatter(a_ep, a_rl, s=110, color=COLORS["A"], marker="D", zorder=5, label="A (512 Baseline)")
    ax.annotate("A (512)", (a_ep, a_rl), xytext=(a_ep + 0.25, a_rl - 0.12), fontsize=8.5, fontweight="bold", color=COLORS["A"])

    for key, label, col, mk in [
        ("B", "B (1024 Unfiltered)", COLORS["B"], "s"),
        ("C4", "C-4ep (1024 Clean)", COLORS["C4"], "^"),
        ("Cs", "C-step (1024 Clean)", COLORS["Cs"], "o"),
    ]:
        rows = d[key]
        xs = [r["factuality_canonical"]["entity_precision_source_pct"] for r in rows]
        ys = [r["rouge"]["rougeL"] for r in rows]
        ax.plot(xs, ys, color=col, alpha=0.35, lw=1.3, ls="-")
        ax.scatter(xs, ys, s=75, color=col, marker=mk, zorder=4, label=label)
        for r, x, y in zip(rows, xs, ys):
            ep_str = f"Ep{int(r['epoch']) if r['epoch'].is_integer() else r['epoch']}"
            dx, dy = 0.14, 0.04
            if key == "Cs":
                offsets = {
                    1.0: (0.14, 0.02),
                    2.0: (0.14, -0.08),
                    3.0: (0.14, 0.05),
                    4.0: (0.14, -0.14),
                    5.0: (0.14, 0.04),
                    6.0: (-0.85, 0.12),
                    7.0: (-0.95, -0.10),
                    7.4: (0.14, -0.12),
                }
                dx, dy = offsets.get(r["epoch"], (0.14, 0.04))
            elif key == "C4":
                offsets = {
                    1.0: (0.14, 0.03),
                    2.0: (-1.05, -0.14),
                    3.0: (0.14, 0.04),
                    4.0: (-1.05, -0.12),
                }
                dx, dy = offsets.get(r["epoch"], (0.14, 0.04))
            elif key == "B" and r["epoch"] == 4.0:
                dx, dy = 0.14, 0.07
            ax.annotate(f"{key} {ep_str}", (x, y), xytext=(x + dx, y + dy), fontsize=7.6, color=col)

    ax.set_xlim(89.0, 99.8)
    ax.set_ylim(11.0, 14.45)
    ax.set_xlabel("Canonical Source Entity Precision (%)")
    ax.set_ylabel("Validation ROUGE-L (F1)")
    ax.set_title("Figure 5: ROUGE-L vs. Canonical Entity Precision Across All Checkpoints")
    ax.legend(loc="lower left")
    fig.tight_layout()
    save_fig(fig, "fig5_rouge_vs_entity_precision")


def fig6_dataset_vs_steps(d: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    # Left: Dataset composition
    conds = ["A (512)", "B (1024)", "C-4ep (1024)", "C-step (1024)"]
    clean_n = [3275, 3275, 3275, 3275]
    amb_n = [925, 925, 0, 0]
    exc_n = [1862, 1862, 0, 0]
    x = np.arange(len(conds))
    ax1.bar(x, clean_n, width=0.55, label="Clean Grounded (3,275)", color=COLORS["Cs"])
    ax1.bar(x, amb_n, width=0.55, bottom=clean_n, label="Ambiguous (925)", color=COLORS["amb"])
    ax1.bar(x, exc_n, width=0.55, bottom=np.array(clean_n) + np.array(amb_n), label="Excluded Ungrounded (1,862)", color=COLORS["bad"])
    for i in range(len(conds)):
        tot = clean_n[i] + amb_n[i] + exc_n[i]
        ax1.text(i, tot + 120, f"n={tot:,}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(conds)
    ax1.set_ylim(0, 6900)
    ax1.set_ylabel("Training Examples")
    ax1.set_title("Training Data Composition (Phase 6.3 Audit)")
    ax1.legend(loc="upper right", fontsize=8)

    # Right: Optimizer steps & passes per example
    train_conds = ["B (Unfiltered)", "C-4ep (Control)", "C-step (Matched)"]
    steps = [1516, 820, 1516]
    passes = [4.0, 4.0, 7.4]
    cols = [COLORS["B"], COLORS["C4"], COLORS["Cs"]]
    x2 = np.arange(len(train_conds))
    bars = ax2.bar(x2, steps, width=0.5, color=cols)
    for bar, s, p in zip(bars, steps, passes):
        ax2.text(bar.get_x() + bar.get_width() / 2, s + 35, f"{s:,} steps\n({p:.1f}× passes)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(train_conds)
    ax2.set_ylim(0, 1850)
    ax2.set_ylabel("Total Optimizer Updates (eff. bs = 16)")
    ax2.set_title("Optimizer-Step Budget vs. Data Exposure")

    fig.suptitle("Figure 6: Dataset Size, Grounding Composition, and Optimizer-Step Budget")
    fig.tight_layout()
    save_fig(fig, "fig6_dataset_vs_steps")


def fig7_epoch_progression(d: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    metrics = [
        ("ROUGE-L (F1)", lambda r: r["rouge"]["rougeL"], (10.8, 14.5)),
        ("Canonical Entity Precision (%)", lambda r: r["factuality_canonical"]["entity_precision_source_pct"], (89.0, 99.6)),
        ("Person/Title Prior Hits", lambda r: r["factuality_canonical"]["person_title_prior_hits"], (40, 230)),
    ]
    for ax, (title, fn, ylim) in zip(axes, metrics):
        for key, label, col, mk in [
            ("B", "B (Unfiltered)", COLORS["B"], "s"),
            ("C4", "C-4ep (Clean)", COLORS["C4"], "^"),
            ("Cs", "C-step (Clean)", COLORS["Cs"], "o"),
        ]:
            rows = d[key]
            eps = [r["epoch"] for r in rows]
            vals = [fn(r) for r in rows]
            ax.plot(eps, vals, marker=mk, color=col, lw=2, label=label)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylim(*ylim)
        ax.legend(loc="best", fontsize=8)

    axes[0].annotate("Ep 6 Peak\n(14.04)", xy=(6.0, 14.04), xytext=(4.8, 14.18), fontsize=8, color=COLORS["Cs"], fontweight="bold")
    axes[2].annotate("Ep 2 Low\n(53 hits)", xy=(2.0, 53), xytext=(2.4, 48), arrowprops=dict(arrowstyle="->", color=COLORS["Cs"]), fontsize=8, color=COLORS["Cs"], fontweight="bold")
    fig.suptitle("Figure 7: Epoch-by-Epoch Quality and Factuality Progression")
    fig.tight_layout()
    save_fig(fig, "fig7_epoch_progression")


def fig8_cost_and_runtime(d: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))

    conds = ["B (1024, 4 ep)", "C-4ep (1024, 4 ep)", "C-step (1024, 7.4 ep)"]
    hours = [
        d["B"][-1]["train_wall_s"] / 3600.0,
        d["C4"][-1]["train_wall_s"] / 3600.0,
        d["Cs"][-1]["train_wall_s"] / 3600.0,
    ]
    cols = [COLORS["B"], COLORS["C4"], COLORS["Cs"]]
    x = np.arange(len(conds))
    b1 = ax1.bar(x, hours, width=0.5, color=cols)
    for bar, h in zip(b1, hours):
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f} h", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(conds)
    ax1.set_ylim(0, 3.9)
    ax1.set_ylabel("Total Wall Time (Hours, incl. Val Evals)")
    ax1.set_title("Training & Validation Wall Time (Single T4)")

    mem_labels = ["A (512 Eval)", "B (1024 Train)", "C-4ep (1024 Train)", "C-step (1024 Train)"]
    mems = [
        d["A"]["peak_gpu_mb"],
        max(r["peak_gpu_mb"] for r in d["B"]),
        max(r["peak_gpu_mb"] for r in d["C4"]),
        max(r["peak_gpu_mb"] for r in d["Cs"]),
    ]
    mcols = [COLORS["A"], COLORS["B"], COLORS["C4"], COLORS["Cs"]]
    x2 = np.arange(len(mem_labels))
    b2 = ax2.bar(x2, mems, width=0.52, color=mcols)
    for bar, m in zip(b2, mems):
        ax2.text(bar.get_x() + bar.get_width() / 2, m + 90, f"{m:.0f} MB", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax2.axhline(16384, color=COLORS["bad"], ls="--", lw=1.2, label="T4 16 GB Limit")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(mem_labels, rotation=15, ha="right")
    ax2.set_ylim(0, 17500)
    ax2.set_ylabel("Peak GPU Memory (MB)")
    ax2.set_title("Peak T4 Memory Usage (fp32 + Grad. Checkpointing)")
    ax2.legend(loc="upper left")

    fig.suptitle("Figure 8: Compute Cost, Wall Time, and T4 Memory Footprint")
    fig.tight_layout()
    save_fig(fig, "fig8_cost_and_runtime")


def fig9_qualitative_error_analysis() -> None:
    """Verified qualitative examples from saved Phase 4 (Condition A) validation predictions."""
    import textwrap

    cases = [
        (
            "1. Unsupported Entity + Role Fabrication (oduu-49218579 | RL = 37.04)",
            "Ref: Warshaan biiraa Burundii tokko hir'ina omishaa uumameef maamiltootasaa itti-aafatamtoota taasise.",
            "Pred (A-512): [UNSUPPORTED ROLE+PERSON: Ministirri Muummee Burundii Dr. Abiy Ahimad] hir'ina omishaa uumameef rakkinni guddaa ta'eera jedheera.",
            "High ROUGE-L (37.04) from trailing phrase overlap masks a fabricated Prime Minister of Burundi.",
            "#fef2f2",
            "#dc2626",
        ),
        (
            "2. Role Fabrication + Outcome Inversion (oduu-56427381 | RL = 40.00)",
            "Ref: Gaazexeessituu Masarat Dhaabaa bilisaan mana hidhaatii akka gadhiifamtu manni murtii aanaa magaalaa Galaan ajaje.",
            "Pred (A-512): [UNSUPPORTED ROLE: Pirezidaantiin Oromiyaa] Obbo Jawaar Mohaammad fi Gaazexeessituu Masarat Dhaabaa ... [INVERTED: himatamte (charged)].",
            "Fabricates 'President of Oromia' and flips the court outcome from 'freed' to 'charged'.",
            "#fff7ed",
            "#d97706",
        ),
        (
            "3. ROUGE Up While Factuality Deteriorates (oduu-45557409 | RL: 5.7 -> 12.5)",
            "Ref: Raashiyaan xiyyarashee rukutamtee buuteef Sooriyaa komattetti... Israa'eeliinis himatetti.",
            "Pred (A-1024): [UNSUPPORTED ROLE: Pirezidantiin Sooriyaa] Joonatan Markas Aariin xiyyaara waraanaa Israa'el irratti rukutuu ishee ibse.",
            "1024-token inference doubled ROUGE-L (5.7->12.5) while turning a BBC reporter into the President of Syria.",
            "#fefce8",
            "#ca8a04",
        ),
        (
            "4. Legitimate Oromo Paraphrasing — NOT Hallucination (oduu-54245414 | RL = 51.28)",
            "Ref: Manni Maree Bakka Bu'oota Ummataa ... filannoon Biyyaalessaa 6ffaa ... akka taasifamu murteesse.",
            "Pred (A-512): Manni Maree Bakka Bu'oota Ummataa Itoophiyaa filannoo biyyaalessaa [PARAPHRASE: jahaffaa = 6th] akka taasifamu murteesse.",
            "Faithful paraphrase ('6ffaa' -> 'jahaffaa'); 0 unsupported entities, 0 person/title priors.",
            "#ecfdf5",
            "#059669",
        ),
    ]

    fig, ax = plt.subplots(figsize=(12, 8.2))
    ax.axis("off")
    y = 0.96
    for title, ref, pred, note, bg, edge in cases:
        box_h = 0.21
        rect = plt.Rectangle((0.015, y - box_h), 0.97, box_h, facecolor=bg, edgecolor=edge, lw=1.5, transform=ax.transAxes)
        ax.add_patch(rect)
        ax.text(0.03, y - 0.028, title, transform=ax.transAxes, fontsize=9.8, fontweight="bold", color=edge)
        ax.text(0.03, y - 0.068, textwrap.fill(ref, 118), transform=ax.transAxes, fontsize=8.4, color="#1f2937", va="top")
        ax.text(0.03, y - 0.115, textwrap.fill(pred, 108), transform=ax.transAxes, fontsize=8.4, color="#111827", fontweight="bold", va="top")
        ax.text(0.03, y - 0.178, f"Analysis: {note}", transform=ax.transAxes, fontsize=8.2, style="italic", color="#374151")
        y -= 0.235

    ax.text(
        0.5,
        0.01,
        "Source: artifacts/metrics/phase4_1024/phase4_1024/predictions.csv (Condition A validation; B/C per-doc predictions were not saved during training).",
        ha="center",
        transform=ax.transAxes,
        fontsize=8,
        color="#4b5563",
    )
    fig.suptitle("Figure 9: Qualitative Error Analysis — Supported Paraphrasing vs. Unsupported Claims", y=0.99)
    save_fig(fig, "fig9_qualitative_error_analysis")


def main() -> None:
    d = load_data()
    fig1_loss_curves(d)
    fig2_rouge_comparison(d)
    fig3_entity_precision_unsupported(d)
    fig4_person_title_priors(d)
    fig5_rouge_vs_entity_precision(d)
    fig6_dataset_vs_steps(d)
    fig7_epoch_progression(d)
    fig8_cost_and_runtime(d)
    fig9_qualitative_error_analysis()
    print("Generated 9 figures (PNG + PDF) in", OUT_DIR)


if __name__ == "__main__":
    main()
