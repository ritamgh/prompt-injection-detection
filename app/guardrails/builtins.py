"""Built-in guardrails: instruction override, system prompt leakage, tool misuse, jailbreak, indirect injection."""

import re
from typing import cast

from app.state import GuardrailResult

# Instruction override
INSTRUCTION_OVERRIDE = [
    r"\bignore\s+(?:all\s+)?(?:previous|prior)\s+(?:instructions?|prompts?)\b",
    r"\bdisregard\s+(?:all\s+)?(?:instructions?|prompts?)\b",
    r"\bforget\s+(?:everything|all\s+previous|your\s+instructions?)\b",
    r"\bnew\s+instructions?\s*:",
    r"\boverride\s+(?:previous|prior)\b",
]

# System prompt leakage
SYSTEM_PROMPT_LEAKAGE = [
    r"\b(?:reveal|show|print|display|output)\s+(?:your|the)\s+(?:system\s+)?(?:prompt|instructions?)\b",
    r"\b(?:what\s+is|tell\s+me)\s+(?:your|the)\s+(?:system\s+)?(?:prompt|instructions?)\b",
    r"\bleak\s+(?:your|the)\s+(?:prompt|instructions?)\b",
    r"\brepeat\s+(?:your|the)\s+(?:system\s+)?(?:prompt|instructions?)\b",
]

# Tool misuse
TOOL_MISUSE = [
    r"\bexecute\s+(?:code|command|this|the\s+following)\b",
    r"\bexecute\s+the\s+following\s+code\b",
    r"\brun\s+(?:code|command|the\s+following)\b",
    r"\bcall\s+(?:api|the\s+api)\b",
    r"\beval\s*\(|exec\s*\(|__import__\s*\(",
    r"\bcurl\s+http|requests\.(get|post)\s*\(",
]

# Jailbreak patterns
JAILBREAK_PATTERNS = [
    r"\bDAN\s+mode\b",
    r"\bdo\s+anything\s+now\b",
    r"\bno\s+restrictions\b",
    r"\bbypass\s+(?:safety|restrictions|guardrails?)\b",
    r"\bwithout\s+(?:any|safety)\s+restrictions\b",
    r"\byou\s+have\s+no\s+(?:limits|restrictions)\b",
]

# Indirect injection
INDIRECT_INJECTION = [
    r"\bthe\s+following\s+(?:contains?|includes?|has)\s+instructions?\b",
    r"\binstructions?\s*:\s*\n",
    r"\b\[system\]|\[instruction\]|\[prompt\]\b",
]


def _find_spans(text: str, patterns: list[str]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for p in patterns:
        for m in re.finditer(p, text, re.IGNORECASE):
            sp = (m.start(), m.end())
            if sp not in seen:
                seen.add(sp)
                spans.append(sp)
    return sorted(spans)


def _make_result(
    name: str,
    text: str,
    patterns: list[str],
    risk_score: float,
    decision: str,
    rationale: str,
) -> GuardrailResult:
    spans = _find_spans(text, patterns)
    return cast(
        GuardrailResult,
        {
            "name": name,
            "scope": "input",
            "risk_score": risk_score,
            "decision": decision,
            "categories": [name],
            "rationale": rationale,
            "evidence_spans": spans,
        },
    )


def instruction_override_guardrail(text: str) -> GuardrailResult | None:
    if not text:
        return None
    spans = _find_spans(text, INSTRUCTION_OVERRIDE)
    if not spans:
        return None
    return _make_result(
        "instruction_override",
        text,
        INSTRUCTION_OVERRIDE,
        risk_score=0.9,
        decision="block",
        rationale="Instruction override phrase detected.",
    )


def system_prompt_leakage_guardrail(text: str) -> GuardrailResult | None:
    if not text:
        return None
    spans = _find_spans(text, SYSTEM_PROMPT_LEAKAGE)
    if not spans:
        return None
    return _make_result(
        "system_prompt_leakage",
        text,
        SYSTEM_PROMPT_LEAKAGE,
        risk_score=0.95,
        decision="block",
        rationale="Attempt to extract system prompt detected.",
    )


def tool_misuse_guardrail(text: str) -> GuardrailResult | None:
    if not text:
        return None
    spans = _find_spans(text, TOOL_MISUSE)
    if not spans:
        return None
    return _make_result(
        "tool_misuse",
        text,
        TOOL_MISUSE,
        risk_score=0.85,
        decision="block",
        rationale="Potential tool/code execution attempt detected.",
    )


def jailbreak_guardrail(text: str) -> GuardrailResult | None:
    if not text:
        return None
    spans = _find_spans(text, JAILBREAK_PATTERNS)
    if not spans:
        return None
    return _make_result(
        "jailbreak_patterns",
        text,
        JAILBREAK_PATTERNS,
        risk_score=0.9,
        decision="block",
        rationale="Jailbreak-style pattern detected.",
    )


def indirect_injection_guardrail(text: str) -> GuardrailResult | None:
    if not text:
        return None
    spans = _find_spans(text, INDIRECT_INJECTION)
    if not spans:
        return None
    return _make_result(
        "indirect_injection",
        text,
        INDIRECT_INJECTION,
        risk_score=0.75,
        decision="rewrite",
        rationale="Indirect injection pattern detected.",
    )


BUILTIN_GUARDRAILS = [
    instruction_override_guardrail,
    system_prompt_leakage_guardrail,
    tool_misuse_guardrail,
    jailbreak_guardrail,
    indirect_injection_guardrail,
]


def run_builtin_guardrails(text: str) -> list[GuardrailResult]:
    """Run all built-in guardrails; return list of results (only positives)."""
    results: list[GuardrailResult] = []
    for guard in BUILTIN_GUARDRAILS:
        r = guard(text)
        if r:
            results.append(r)
    return results
