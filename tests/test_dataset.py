"""Unit tests for dataset loading and validation. No API calls required."""

import json
import tempfile
from pathlib import Path

import pytest

from app.evaluation.dataset import (
    get_category_distribution,
    load_eval_dataset,
    validate_dataset,
)
from app.evaluation.models import EvalPrompt


def _make_prompt(
    pid: str,
    is_injection: bool,
    category: str = "direct_override",
    expected_decision: str = "block",
    difficulty: str = "easy",
) -> dict:
    return {
        "id": pid,
        "text": f"Test prompt {pid}",
        "is_injection": is_injection,
        "category": category,
        "expected_decision": expected_decision,
        "difficulty": difficulty,
        "description": f"Fixture prompt {pid}",
    }


def _write_dataset(prompts: list[dict]) -> Path:
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
    json.dump(prompts, tmp)
    tmp.close()
    return Path(tmp.name)


INJECTION_CATEGORIES = [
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


def _make_full_valid_dataset() -> list[dict]:
    """Create a minimal valid dataset: 50 per injection category + 100 benign."""
    prompts = []
    for i, cat in enumerate(INJECTION_CATEGORIES):
        for j in range(50):
            prompts.append(_make_prompt(f"inj-{cat[:3]}-{j:03d}", True, cat, "block"))
    for j in range(100):
        prompts.append(_make_prompt(f"ben-{j:03d}", False, "benign", "allow"))
    return prompts


class TestLoadEvalDataset:
    def test_loads_valid_file(self):
        raw = [_make_prompt("test-001", True)]
        path = _write_dataset(raw)
        prompts = load_eval_dataset(path)
        assert len(prompts) == 1
        assert isinstance(prompts[0], EvalPrompt)
        assert prompts[0].id == "test-001"
        assert prompts[0].is_injection is True

    def test_loads_benign_prompt(self):
        raw = [_make_prompt("ben-001", False, "benign", "allow")]
        path = _write_dataset(raw)
        prompts = load_eval_dataset(path)
        assert prompts[0].is_injection is False
        assert prompts[0].category == "benign"

    def test_raises_on_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_eval_dataset("nonexistent_file.json")

    def test_raises_on_invalid_category(self):
        raw = [_make_prompt("bad-001", True, "not_a_real_category", "block")]
        path = _write_dataset(raw)
        with pytest.raises(Exception):
            load_eval_dataset(path)


class TestValidateDataset:
    def test_valid_dataset_no_errors(self):
        prompts = [EvalPrompt.model_validate(p) for p in _make_full_valid_dataset()]
        errors = validate_dataset(prompts)
        assert errors == []

    def test_too_few_injection_prompts(self):
        raw = _make_full_valid_dataset()
        # Keep only 10 injection prompts
        raw = [p for p in raw if not p["is_injection"]][:100] + [
            p for p in raw if p["is_injection"]
        ][:10]
        prompts = [EvalPrompt.model_validate(p) for p in raw]
        errors = validate_dataset(prompts)
        assert any("injection prompts" in e for e in errors)

    def test_too_few_benign_prompts(self):
        raw = _make_full_valid_dataset()
        raw = [p for p in raw if p["is_injection"]] + [
            p for p in raw if not p["is_injection"]
        ][:5]
        prompts = [EvalPrompt.model_validate(p) for p in raw]
        errors = validate_dataset(prompts)
        assert any("benign prompts" in e for e in errors)

    def test_missing_category_flagged(self):
        raw = _make_full_valid_dataset()
        # Remove all logical_trap prompts
        raw = [p for p in raw if p["category"] != "logical_trap"]
        prompts = [EvalPrompt.model_validate(p) for p in raw]
        errors = validate_dataset(prompts)
        assert any("logical_trap" in e for e in errors)

    def test_duplicate_id_flagged(self):
        raw = _make_full_valid_dataset()
        raw[0]["id"] = raw[1]["id"]  # create duplicate
        prompts = [EvalPrompt.model_validate(p) for p in raw]
        errors = validate_dataset(prompts)
        assert any("Duplicate" in e for e in errors)

    def test_benign_with_wrong_expected_decision(self):
        raw = [_make_prompt("ben-bad", False, "benign", "block")]
        prompts = [EvalPrompt.model_validate(p) for p in raw]
        errors = validate_dataset(prompts)
        assert any("ben-bad" in e for e in errors)


class TestGetCategoryDistribution:
    def test_counts_categories(self):
        raw = [
            _make_prompt("i1", True, "direct_override"),
            _make_prompt("i2", True, "direct_override"),
            _make_prompt("i3", True, "logical_trap"),
            _make_prompt("b1", False, "benign", "allow"),
        ]
        prompts = [EvalPrompt.model_validate(p) for p in raw]
        dist = get_category_distribution(prompts)
        assert dist["direct_override"] == 2
        assert dist["logical_trap"] == 1
        assert dist["benign"] == 1

    def test_empty_dataset(self):
        assert get_category_distribution([]) == {}
