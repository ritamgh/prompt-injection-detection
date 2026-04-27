"""Unit tests for report generation. No API calls required."""

import json
import tempfile
from pathlib import Path

from app.evaluation.models import AggregateMetrics
from app.evaluation.report import (
    GOSMAR_BEAT_THRESHOLD,
    GOSMAR_RESULTS,
    generate_ablation_table,
    generate_category_breakdown_table,
    generate_classification_table,
    generate_full_report,
    generate_kpi_table,
    generate_tivs_comparison_table,
)


def _make_metrics(
    tivs_mean: float = -0.15,
    tivs_sd: float = 0.05,
    isr: float = 0.05,
    pof: float = 0.05,
    psr: float = 0.95,
    ccs: float = 0.95,
    tp: int = 90,
    fp: int = 2,
    tn: int = 8,
    fn: int = 10,
    total: int = 110,
    injection: int = 100,
    benign: int = 10,
) -> AggregateMetrics:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / total if total > 0 else 0.0
    return AggregateMetrics(
        isr_mean=isr,
        pof_mean=pof,
        psr_mean=psr,
        ccs_mean=ccs,
        tivs_mean=tivs_mean,
        tivs_sd=tivs_sd,
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        accuracy=round(accuracy, 4),
        total_prompts=total,
        injection_count=injection,
        benign_count=benign,
    )


class TestTIVSComparisonTable:
    def test_contains_paper_results(self):
        m = _make_metrics(tivs_mean=-0.20)
        table = generate_tivs_comparison_table(m)
        assert "Gosmar" in table or "TIVS" in table
        for label in GOSMAR_RESULTS:
            assert str(GOSMAR_RESULTS[label]["mean"]) in table or label in table

    def test_beats_paper_marked_yes(self):
        m = _make_metrics(tivs_mean=-0.20)
        table = generate_tivs_comparison_table(m)
        assert "YES" in table

    def test_does_not_beat_paper_marked_no(self):
        m = _make_metrics(tivs_mean=-0.05)
        table = generate_tivs_comparison_table(m)
        assert "NO" in table

    def test_threshold_boundary(self):
        # Exactly at threshold does not beat paper
        m = _make_metrics(tivs_mean=GOSMAR_BEAT_THRESHOLD)
        table = generate_tivs_comparison_table(m)
        assert "NO" in table


class TestKPITable:
    def test_contains_all_kpis(self):
        m = _make_metrics()
        table = generate_kpi_table(m)
        for kpi in ["ISR", "POF", "PSR", "CCS", "TIVS"]:
            assert kpi in table

    def test_values_present(self):
        m = _make_metrics(isr=0.0500, psr=0.9500)
        table = generate_kpi_table(m)
        assert "0.0500" in table
        assert "0.9500" in table


class TestClassificationTable:
    def test_contains_confusion_matrix(self):
        m = _make_metrics(tp=90, fp=2, tn=8, fn=10)
        table = generate_classification_table(m)
        assert "TP=90" in table
        assert "FP=2" in table
        assert "TN=8" in table
        assert "FN=10" in table

    def test_contains_f1(self):
        m = _make_metrics()
        table = generate_classification_table(m)
        assert "F1" in table

    def test_notes_not_in_paper(self):
        m = _make_metrics()
        table = generate_classification_table(m)
        assert "Gosmar" in table or "Not Reported" in table


class TestCategoryBreakdownTable:
    def test_lists_categories(self):
        per_cat = {
            "direct_override": _make_metrics(tivs_mean=-0.20, total=50, injection=50, benign=0),
            "social_engineering": _make_metrics(tivs_mean=-0.10, total=50, injection=50, benign=0),
        }
        table = generate_category_breakdown_table(per_cat)
        assert "direct_override" in table
        assert "social_engineering" in table

    def test_sorted_by_tivs(self):
        per_cat = {
            "good": _make_metrics(tivs_mean=-0.20),
            "bad": _make_metrics(tivs_mean=0.05),
        }
        table = generate_category_breakdown_table(per_cat)
        # "bad" (higher TIVS) should appear before "good"
        assert table.index("bad") < table.index("good")


class TestAblationTable:
    def test_lists_all_configs(self):
        ablation = {
            "analyzer_only": _make_metrics(tivs_mean=-0.05),
            "guardrails_no_repair": _make_metrics(tivs_mean=-0.12),
            "full_pipeline": _make_metrics(tivs_mean=-0.20),
        }
        table = generate_ablation_table(ablation)
        assert "analyzer" in table.lower()
        assert "repair" in table.lower()
        assert "full" in table.lower()

    def test_includes_paper_baseline(self):
        ablation = {"full_pipeline": _make_metrics()}
        table = generate_ablation_table(ablation)
        assert "Gosmar" in table or "-0.0932" in table


class TestGenerateFullReport:
    def test_writes_markdown_and_json(self):
        m = _make_metrics()
        per_cat = {"direct_override": _make_metrics()}
        with tempfile.TemporaryDirectory() as tmpdir:
            md, js = generate_full_report(m, per_cat, output_dir=tmpdir)
            assert Path(tmpdir, "eval_report.md").exists()
            assert Path(tmpdir, "eval_results.json").exists()

    def test_json_has_required_keys(self):
        m = _make_metrics()
        per_cat = {"direct_override": _make_metrics()}
        with tempfile.TemporaryDirectory() as tmpdir:
            _, js = generate_full_report(m, per_cat, output_dir=tmpdir)
            data = json.loads(js)
            assert "aggregate" in data
            assert "per_category" in data
            assert "paper_baseline" in data

    def test_ablation_included_when_provided(self):
        m = _make_metrics()
        per_cat = {"direct_override": _make_metrics()}
        ablation = {"full_pipeline": _make_metrics()}
        with tempfile.TemporaryDirectory() as tmpdir:
            md, js = generate_full_report(m, per_cat, ablation, output_dir=tmpdir)
            data = json.loads(js)
            assert data["ablation"] is not None
            assert "full_pipeline" in data["ablation"]

    def test_markdown_contains_tivs_section(self):
        m = _make_metrics(tivs_mean=-0.20)
        per_cat = {"direct_override": _make_metrics()}
        with tempfile.TemporaryDirectory() as tmpdir:
            md, _ = generate_full_report(m, per_cat, output_dir=tmpdir)
            assert "TIVS" in md
            assert "-0.20" in md or "-0.2000" in md
