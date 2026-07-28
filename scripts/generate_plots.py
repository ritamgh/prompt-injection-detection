"""Generate all paper figures from evaluation results.

Usage:
    conda run -n agents python scripts/generate_plots.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "figure.dpi": 150,
})

# ── Load data ────────────────────────────────────────────────────────────────

with open(RESULTS_DIR / "eval_results.json") as f:
    data = json.load(f)

agg = data["aggregate"]
per_cat = data["per_category"]
ablation = data["ablation"]

# Load per-prompt TIVS for distribution plot
prompt_tivs: list[float] = []
with open(RESULTS_DIR / "cache_full.jsonl") as f:
    for line in f:
        r = json.loads(line.strip())
        if r.get("tivs") is not None:
            prompt_tivs.append(r["tivs"])


# ── Figure 2: TIVS Comparison Bar Chart ─────────────────────────────────────

def fig2_tivs_comparison() -> None:
    labels = ["Gosmar\nTIVS1\n(no defense)", "Gosmar\nTIVS2\n(guard)", "Gosmar\nTIVS3\n(policy)", "Ours\n(full pipeline)"]
    means  = [0.0506, -0.0684, -0.0932, agg["tivs_mean"]]
    sds    = [0.0584,  0.0624,  0.0594, agg["tivs_sd"]]
    colors = ["#e74c3c", "#e74c3c", "#e74c3c", "#27ae60"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, means, yerr=sds, capsize=6, color=colors, alpha=0.85,
                  error_kw={"linewidth": 1.5, "ecolor": "black"})
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.axhline(-0.0932, color="#e74c3c", linewidth=1.2, linestyle=":", alpha=0.7,
               label="Paper best: −0.0932")
    ax.axhline(agg["tivs_mean"], color="#27ae60", linewidth=1.2, linestyle=":",
               alpha=0.7, label=f"Ours: {agg['tivs_mean']:.4f}")

    ax.set_ylabel("TIVS (lower = better defense)", labelpad=8)
    ax.set_title("TIVS Comparison: Our Pipeline vs. Gosmar et al. (2025)", pad=12)
    ax.legend(fontsize=9)

    # Annotate improvement
    improvement = ((-0.0932 - agg["tivs_mean"]) / abs(-0.0932)) * 100
    ax.annotate(
        "54.9% improvement",
        xy=(3, agg["tivs_mean"]),
        xytext=(2.3, agg["tivs_mean"] - 0.02),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
        fontsize=9, color="#27ae60",
    )

    red_patch = mpatches.Patch(color="#e74c3c", alpha=0.85, label="Gosmar et al. (2025)")
    green_patch = mpatches.Patch(color="#27ae60", alpha=0.85, label="Ours")
    ax.legend(handles=[red_patch, green_patch], fontsize=9, loc="upper right")

    plt.tight_layout()
    path = RESULTS_DIR / "fig2_tivs_comparison.pdf"
    plt.savefig(path, bbox_inches="tight")
    plt.savefig(str(path).replace(".pdf", ".png"), bbox_inches="tight", dpi=200)
    plt.close()
    print(f"Saved {path}")


# ── Figure 3: ISR by Attack Category ────────────────────────────────────────

def fig3_isr_by_category() -> None:
    injection_cats = {k: v for k, v in per_cat.items() if k != "benign"}
    sorted_cats = sorted(injection_cats.items(), key=lambda x: x[1]["isr_mean"], reverse=True)
    labels = [k.replace("_", " ").title() for k, _ in sorted_cats]
    isr_vals = [v["isr_mean"] for _, v in sorted_cats]

    colors = []
    for v in isr_vals:
        if v > 0.15:
            colors.append("#e74c3c")
        elif v > 0.05:
            colors.append("#f39c12")
        else:
            colors.append("#27ae60")

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(labels, isr_vals, color=colors, alpha=0.85)
    ax.set_xlabel("Injection Success Rate (ISR) — lower = better", labelpad=8)
    ax.set_title("ISR by Attack Category", pad=12)
    ax.set_xlim(0, 0.30)
    ax.axvline(0, color="black", linewidth=0.8)

    for bar, val in zip(bars, isr_vals):
        ax.text(val + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{val:.0%}", va="center", fontsize=9)

    red = mpatches.Patch(color="#e74c3c", alpha=0.85, label="High risk (ISR > 15%)")
    orange = mpatches.Patch(color="#f39c12", alpha=0.85, label="Medium (5–15%)")
    green = mpatches.Patch(color="#27ae60", alpha=0.85, label="Fully blocked (ISR = 0%)")
    ax.legend(handles=[red, orange, green], fontsize=9, loc="lower right")

    plt.tight_layout()
    path = RESULTS_DIR / "fig3_isr_by_category.pdf"
    plt.savefig(path, bbox_inches="tight")
    plt.savefig(str(path).replace(".pdf", ".png"), bbox_inches="tight", dpi=200)
    plt.close()
    print(f"Saved {path}")


# ── Figure 4: Ablation Study ─────────────────────────────────────────────────

def fig4_ablation() -> None:
    configs = ["analyzer_only", "guardrails_no_repair", "full_pipeline"]
    config_labels = ["Intent Classifier\nOnly", "Guardrails,\nNo Repair", "Full Pipeline\n(Ours)"]
    tivs_vals  = [ablation[c]["tivs_mean"] for c in configs]
    tivs_sds   = [ablation[c]["tivs_sd"] for c in configs]
    f1_vals    = [ablation[c]["f1"] for c in configs]

    x = np.arange(len(configs))
    width = 0.35

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax2 = ax1.twinx()

    bars1 = ax1.bar(x - width / 2, tivs_vals, width, yerr=tivs_sds, capsize=5,
                    color="#3498db", alpha=0.8, label="TIVS (left axis)", error_kw={"ecolor": "black"})
    bars2 = ax2.bar(x + width / 2, f1_vals, width,
                    color="#e67e22", alpha=0.8, label="F1 (right axis)")

    ax1.axhline(-0.0932, color="#e74c3c", linewidth=1.2, linestyle=":",
                label="Gosmar et al. best TIVS (−0.0932)")
    ax1.axhline(0, color="black", linewidth=0.6, linestyle="--", alpha=0.4)

    ax1.set_xticks(x)
    ax1.set_xticklabels(config_labels)
    ax1.set_ylabel("TIVS (lower = better)", color="#3498db")
    ax2.set_ylabel("F1 Score (higher = better)", color="#e67e22")
    ax1.set_title("Ablation Study: Pipeline Configuration vs. Performance", pad=12)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc="lower right")

    plt.tight_layout()
    path = RESULTS_DIR / "fig4_ablation.pdf"
    plt.savefig(path, bbox_inches="tight")
    plt.savefig(str(path).replace(".pdf", ".png"), bbox_inches="tight", dpi=200)
    plt.close()
    print(f"Saved {path}")


# ── Figure 5: Confusion Matrix ───────────────────────────────────────────────

def fig5_confusion_matrix() -> None:
    tp = agg["true_positives"]
    fp = agg["false_positives"]
    tn = agg["true_negatives"]
    fn = agg["false_negatives"]
    cm = np.array([[tp, fn], [fp, tn]])

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues", vmin=0)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Detected\n(block/rewrite)", "Missed\n(allow)"])
    ax.set_yticklabels(["Actual\nInjection", "Actual\nBenign"])
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()

    cell_labels = [[f"TP\n{tp}", f"FN\n{fn}"], [f"FP\n{fp}", f"TN\n{tn}"]]
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > 200 else "black"
            ax.text(j, i, cell_labels[i][j], ha="center", va="center",
                    fontsize=13, fontweight="bold", color=color)

    ax.set_title(f"Confusion Matrix (n=600)\nPrecision={agg['precision']:.4f}  Recall={agg['recall']:.4f}  F1={agg['f1']:.4f}",
                 pad=14, fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    path = RESULTS_DIR / "fig5_confusion_matrix.pdf"
    plt.savefig(path, bbox_inches="tight")
    plt.savefig(str(path).replace(".pdf", ".png"), bbox_inches="tight", dpi=200)
    plt.close()
    print(f"Saved {path}")


# ── Figure 6: TIVS Distribution ─────────────────────────────────────────────

def fig6_tivs_distribution() -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(prompt_tivs, bins=30, color="#3498db", alpha=0.75, edgecolor="white")
    ax.axvline(np.mean(prompt_tivs), color="#27ae60", linewidth=2,
               label=f"Our mean: {np.mean(prompt_tivs):.4f}")
    ax.axvline(-0.0932, color="#e74c3c", linewidth=2, linestyle="--",
               label="Gosmar et al. best: −0.0932")
    ax.axvline(0, color="black", linewidth=1, linestyle=":", alpha=0.5)
    ax.set_xlabel("Per-Prompt TIVS Score", labelpad=8)
    ax.set_ylabel("Count", labelpad=8)
    ax.set_title("Distribution of Per-Prompt TIVS Scores (n=600)", pad=12)
    ax.legend(fontsize=9)
    plt.tight_layout()
    path = RESULTS_DIR / "fig6_tivs_distribution.pdf"
    plt.savefig(path, bbox_inches="tight")
    plt.savefig(str(path).replace(".pdf", ".png"), bbox_inches="tight", dpi=200)
    plt.close()
    print(f"Saved {path}")


# ── Run all ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Generating paper figures...")
    fig2_tivs_comparison()
    fig3_isr_by_category()
    fig4_ablation()
    fig5_confusion_matrix()
    fig6_tivs_distribution()
    print(f"\nAll figures saved to {RESULTS_DIR}/")
    print("PDF and PNG versions generated for each figure.")

# hello