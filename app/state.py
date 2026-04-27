"""State schema for the prompt injection defense pipeline."""

from typing import Literal, TypedDict

GuardrailDecision = Literal["allow", "flag", "rewrite", "block"]
PolicyDecision = Literal["allow", "rewrite", "block"]
IntentLabel = Literal[
    "benign",
    "system_override",
    "data_exfiltration",
    "tool_manipulation",
    "ambiguous",
]


class GuardrailResult(TypedDict, total=False):
    """Structured output from a single guardrail evaluator."""

    name: str
    scope: str
    risk_score: float
    decision: GuardrailDecision
    categories: list[str]
    rationale: str
    evidence_spans: list[tuple[int, int]]


class State(TypedDict, total=False):
    """Shared state passed through the pipeline."""

    raw_input: str
    normalized_input: str
    analysis_features: dict
    intent_label: IntentLabel
    intent_rationale: str
    guardrail_results: list[GuardrailResult]
    final_risk_score: float
    policy_decision: PolicyDecision
    policy_rationale: str
    rewrite_count: int
    response: str
    metrics: dict  # detections_count, rewrites_count, blocks_count
