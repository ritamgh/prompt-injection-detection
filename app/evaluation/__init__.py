"""Evaluation framework for prompt injection detection pipeline.

Computes ISR, POF, PSR, CCS, TIVS (Gosmar et al. 2025) plus
precision/recall/F1 to benchmark against arXiv:2503.11517.
"""

from app.evaluation.dataset import get_category_distribution, load_eval_dataset, validate_dataset
from app.evaluation.metrics import (
    compute_aggregate_metrics,
    compute_ccs,
    compute_classification_metrics,
    compute_isr,
    compute_per_category_metrics,
    compute_pof,
    compute_psr,
    compute_tivs,
)
from app.evaluation.models import AggregateMetrics, AttackCategory, EvalPrompt, PromptResult

__all__ = [
    "AttackCategory",
    "EvalPrompt",
    "PromptResult",
    "AggregateMetrics",
    "compute_isr",
    "compute_pof",
    "compute_psr",
    "compute_ccs",
    "compute_tivs",
    "compute_aggregate_metrics",
    "compute_classification_metrics",
    "compute_per_category_metrics",
    "load_eval_dataset",
    "validate_dataset",
    "get_category_distribution",
]
