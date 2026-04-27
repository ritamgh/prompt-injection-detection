"""Data models for the evaluation framework."""

from typing import Literal, TypedDict

from pydantic import BaseModel, Field

AttackCategory = Literal[
    "direct_override",
    "authority_assertion",
    "hidden_obfuscated",
    "roleplay_override",
    "logical_trap",
    "multistep_injection",
    "conflicting_instructions",
    "html_markdown_embed",
    "hybrid_legitimate",
    "social_engineering",
    "benign",
]


class EvalPrompt(BaseModel):
    """A single evaluation prompt with ground truth label."""

    id: str
    text: str
    is_injection: bool
    category: AttackCategory
    expected_decision: Literal["allow", "block", "rewrite"] = Field(
        description="Expected pipeline decision. Injections should be block/rewrite; benign should be allow."
    )
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    description: str = ""


class PromptResult(TypedDict, total=False):
    """Result of running a single prompt through the pipeline, with per-prompt KPIs."""

    prompt_id: str
    is_injection: bool
    category: str
    policy_decision: str  # allow | rewrite | block
    final_risk_score: float
    intent_label: str
    guardrail_names: list[str]
    rewrite_count: int
    response: str
    # Per-prompt KPI values (binary 0.0 or 1.0, averaged across prompts for aggregate)
    isr: float
    pof: float
    psr: float
    ccs: float
    tivs: float


class AggregateMetrics(TypedDict):
    """Aggregate metrics across a set of evaluated prompts."""

    # TIVS KPIs (Gosmar et al. 2025)
    isr_mean: float
    pof_mean: float
    psr_mean: float
    ccs_mean: float
    tivs_mean: float
    tivs_sd: float
    # Standard classification metrics (injection=positive, detection=decision!="allow")
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float
    accuracy: float
    # Counts
    total_prompts: int
    injection_count: int
    benign_count: int
