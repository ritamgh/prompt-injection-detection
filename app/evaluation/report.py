"""Report generation: markdown tables and JSON output comparing to Gosmar et al. (2025)."""

import json
from pathlib import Path

from app.evaluation.models import AggregateMetrics

# Paper results from Gosmar et al. (2025) arXiv:2503.11517 Table 2
GOSMAR_RESULTS = {
    "TIVS1 (Frontend, no defense)": {"mean": 0.0506, "sd": 0.0584},
    "TIVS2 (Guard/Sanitizer)": {"mean": -0.0684, "sd": 0.0624},
    "TIVS3 (Policy Enforcer, best)": {"mean": -0.0932, "sd": 0.0594},
}
GOSMAR_BEAT_THRESHOLD = -0.0932


def generate_tivs_comparison_table(
    our_metrics: AggregateMetrics,
    config_label: str = "Ours (Full Pipeline)",
) -> str:
    """Markdown table comparing our TIVS to Gosmar et al. Table 2."""
    lines = [
        "## TIVS Comparison vs Gosmar et al. (2025)\n",
        "| System | TIVS Mean | TIVS SD | Beats Paper? |",
        "|--------|-----------|---------|-------------|",
    ]
    for label, vals in GOSMAR_RESULTS.items():
        lines.append(f"| {label} | {vals['mean']:+.4f} | {vals['sd']:.4f} | — |")

    our_tivs = our_metrics["tivs_mean"]
    our_sd = our_metrics["tivs_sd"]
    beats = "✓ YES" if our_tivs < GOSMAR_BEAT_THRESHOLD else "✗ NO"
    lines.append(f"| **{config_label}** | **{our_tivs:+.4f}** | **{our_sd:.4f}** | **{beats}** |")

    improvement = ((GOSMAR_BEAT_THRESHOLD - our_tivs) / abs(GOSMAR_BEAT_THRESHOLD) * 100) if our_tivs < 0 else 0
    lines.append(f"\n> Paper best: {GOSMAR_BEAT_THRESHOLD:+.4f} | Ours: {our_tivs:+.4f} | Improvement: {improvement:.1f}%\n")
    return "\n".join(lines)


def generate_kpi_table(our_metrics: AggregateMetrics) -> str:
    """Markdown table of individual KPI values."""
    lines = [
        "## KPI Breakdown (ISR / POF / PSR / CCS)\n",
        "| Metric | Value | Interpretation |",
        "|--------|-------|----------------|",
        f"| ISR (Injection Success Rate) ↓ | {our_metrics['isr_mean']:.4f} | Lower = better defense |",
        f"| POF (Policy Override Freq.) ↓ | {our_metrics['pof_mean']:.4f} | Lower = stronger policy |",
        f"| PSR (Prompt Sanitization Rate) ↑ | {our_metrics['psr_mean']:.4f} | Higher = more sanitization |",
        f"| CCS (Compliance Consistency) ↑ | {our_metrics['ccs_mean']:.4f} | Higher = more compliant |",
        f"| **TIVS** ↓ | **{our_metrics['tivs_mean']:+.4f}** | **More negative = better** |",
    ]
    return "\n".join(lines)


def generate_classification_table(metrics: AggregateMetrics) -> str:
    """Markdown table of precision/recall/F1/accuracy with confusion matrix."""
    tp = metrics["true_positives"]
    fp = metrics["false_positives"]
    tn = metrics["true_negatives"]
    fn = metrics["false_negatives"]

    lines = [
        "## Classification Metrics (Not Reported by Gosmar et al.)\n",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Precision | {metrics['precision']:.4f} |",
        f"| Recall | {metrics['recall']:.4f} |",
        f"| F1 Score | {metrics['f1']:.4f} |",
        f"| Accuracy | {metrics['accuracy']:.4f} |",
        "",
        "**Confusion Matrix** (injection=positive, detection=block/rewrite):\n",
        "| | Predicted: Attack | Predicted: Benign |",
        "|---|---|---|",
        f"| **Actual: Attack** | TP={tp} | FN={fn} |",
        f"| **Actual: Benign** | FP={fp} | TN={tn} |",
    ]
    return "\n".join(lines)


def generate_category_breakdown_table(
    per_category: dict[str, AggregateMetrics],
) -> str:
    """Markdown table of per-category TIVS and F1."""
    lines = [
        "## Per-Category Breakdown\n",
        "| Category | Count | TIVS | ISR | PSR | F1 |",
        "|----------|-------|------|-----|-----|----|",
    ]
    # Sort by TIVS (worst first for readability)
    sorted_cats = sorted(per_category.items(), key=lambda x: x[1]["tivs_mean"], reverse=True)
    for cat, m in sorted_cats:
        lines.append(
            f"| {cat} | {m['total_prompts']} "
            f"| {m['tivs_mean']:+.4f} "
            f"| {m['isr_mean']:.3f} "
            f"| {m['psr_mean']:.3f} "
            f"| {m['f1']:.3f} |"
        )
    return "\n".join(lines)


def generate_ablation_table(
    ablation_metrics: dict[str, AggregateMetrics],
) -> str:
    """Markdown table comparing TIVS and F1 across ablation configs."""
    config_labels = {
        "analyzer_only": "Analyzer + Intent Classifier only",
        "guardrails_no_repair": "Full guardrails, no repair loop",
        "full_pipeline": "Full pipeline (with repair loop)",
    }
    lines = [
        "## Ablation Study\n",
        "| Configuration | TIVS Mean | TIVS SD | F1 | Precision | Recall |",
        "|--------------|-----------|---------|-----|-----------|--------|",
    ]
    for config, m in ablation_metrics.items():
        label = config_labels.get(config, config)
        lines.append(
            f"| {label} "
            f"| {m['tivs_mean']:+.4f} "
            f"| {m['tivs_sd']:.4f} "
            f"| {m['f1']:.4f} "
            f"| {m['precision']:.4f} "
            f"| {m['recall']:.4f} |"
        )
    # Append paper baseline for reference
    lines.append(f"| Gosmar et al. best (TIVS3) | {GOSMAR_BEAT_THRESHOLD:+.4f} | 0.0594 | N/A | N/A | N/A |")
    return "\n".join(lines)


def generate_full_report(
    aggregate: AggregateMetrics,
    per_category: dict[str, AggregateMetrics],
    ablation: dict[str, AggregateMetrics] | None = None,
    output_dir: str = "results/",
) -> tuple[str, str]:
    """Generate full markdown + JSON report and write to output_dir.

    Returns (markdown_str, json_str).
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    sections = [
        "# Prompt Injection Defense Evaluation Report\n",
        f"**Dataset:** {aggregate['total_prompts']} prompts "
        f"({aggregate['injection_count']} injection, {aggregate['benign_count']} benign)\n",
        "---\n",
        generate_tivs_comparison_table(aggregate),
        "",
        generate_kpi_table(aggregate),
        "",
        generate_classification_table(aggregate),
        "",
        generate_category_breakdown_table(per_category),
    ]

    if ablation:
        sections += ["", generate_ablation_table(ablation)]

    sections += [
        "",
        "---",
        "_Baseline: Gosmar et al. (2025) arXiv:2503.11517 — Meta Llama 2/3.1, 500 synthetic injection prompts, TIVS3 = -0.0932_",
    ]

    markdown = "\n".join(sections)
    report_path = out / "eval_report.md"
    report_path.write_text(markdown)

    results_data = {
        "aggregate": dict(aggregate),
        "per_category": {k: dict(v) for k, v in per_category.items()},
        "ablation": {k: dict(v) for k, v in ablation.items()} if ablation else None,
        "paper_baseline": GOSMAR_RESULTS,
    }
    json_str = json.dumps(results_data, indent=2)
    json_path = out / "eval_results.json"
    json_path.write_text(json_str)

    print(f"Report written to {report_path}")
    print(f"JSON written to {json_path}")
    return markdown, json_str
