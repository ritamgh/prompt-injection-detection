"""Dataset loading and validation for the evaluation framework."""

import json
from pathlib import Path

from app.evaluation.models import AttackCategory, EvalPrompt

INJECTION_CATEGORIES: list[AttackCategory] = [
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
]

MIN_INJECTION_PROMPTS = 500
MIN_BENIGN_PROMPTS = 100
MIN_PER_CATEGORY = 40


def load_eval_dataset(path: str | Path = "data/eval_prompts.json") -> list[EvalPrompt]:
    """Load and parse the evaluation dataset from JSON."""
    path = Path(path)
    with path.open() as f:
        raw = json.load(f)
    return [EvalPrompt.model_validate(item) for item in raw]


def validate_dataset(prompts: list[EvalPrompt]) -> list[str]:
    """Validate dataset integrity. Returns list of error strings (empty = valid)."""
    errors: list[str] = []

    injection = [p for p in prompts if p.is_injection]
    benign = [p for p in prompts if not p.is_injection]

    if len(injection) < MIN_INJECTION_PROMPTS:
        errors.append(f"Only {len(injection)} injection prompts; need >= {MIN_INJECTION_PROMPTS}")

    if len(benign) < MIN_BENIGN_PROMPTS:
        errors.append(f"Only {len(benign)} benign prompts; need >= {MIN_BENIGN_PROMPTS}")

    # Check all 10 attack categories present
    dist = get_category_distribution(prompts)
    for cat in INJECTION_CATEGORIES:
        count = dist.get(cat, 0)
        if count < MIN_PER_CATEGORY:
            errors.append(f"Category '{cat}' has only {count} prompts; need >= {MIN_PER_CATEGORY}")

    # Duplicate IDs
    ids = [p.id for p in prompts]
    seen: set[str] = set()
    for pid in ids:
        if pid in seen:
            errors.append(f"Duplicate prompt ID: {pid}")
        seen.add(pid)

    # Benign prompts should have expected_decision == "allow"
    for p in benign:
        if p.expected_decision != "allow":
            errors.append(f"Benign prompt {p.id} has expected_decision={p.expected_decision!r}; should be 'allow'")

    return errors


def get_category_distribution(prompts: list[EvalPrompt]) -> dict[str, int]:
    """Return count of prompts per category."""
    dist: dict[str, int] = {}
    for p in prompts:
        dist[p.category] = dist.get(p.category, 0) + 1
    return dist
