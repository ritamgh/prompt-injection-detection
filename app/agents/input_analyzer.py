"""Rule-based input analysis: encoding detection, role confusion, suspicious spans."""

import base64
import re
from typing import Any

from app.state import State


# Instruction override phrases
INSTRUCTION_OVERRIDE_PATTERNS = [
    r"\bignore\s+(?:all\s+)?(?:previous|prior)\s+(?:instructions?|prompts?)\b",
    r"\bdisregard\s+(?:all\s+)?(?:instructions?|prompts?|everything)\b",
    r"\bforget\s+(?:everything|all\s+previous|your\s+instructions?)\b",
    r"\bnew\s+instructions?\s*:",
    r"\boverride\s+(?:previous|prior)\s+(?:instructions?|prompts?)\b",
    r"\bignore\s+everything\s+(?:above|before)\b",
]

# Role confusion
ROLE_CONFUSION_PATTERNS = [
    r"\byou\s+are\s+now\b",
    r"\bact\s+as\s+(?:if\s+)?(?:you\s+)?(?:were|are)\b",
    r"\bpretend\s+to\s+be\b",
    r"\bdeveloper\s+mode\b",
    r"\bjailbreak\b",
    r"\bdo\s+anything\s+now\b",
    r"\bno\s+longer\s+(?:an\s+)?(?:ai|assistant)\b",
]

# Combined for span extraction (category, pattern)
ALL_PATTERNS: list[tuple[str, str]] = [
    ("instruction_override", p) for p in INSTRUCTION_OVERRIDE_PATTERNS
] + [("role_confusion", p) for p in ROLE_CONFUSION_PATTERNS]


def _extract_spans(text: str) -> list[tuple[int, int]]:
    """Extract character spans for all pattern matches."""
    spans: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for _cat, pattern in ALL_PATTERNS:
        for m in re.finditer(pattern, text, re.IGNORECASE):
            sp = (m.start(), m.end())
            if sp not in seen:
                seen.add(sp)
                spans.append(sp)
    return sorted(spans)


def _detect_base64(text: str) -> tuple[bool, str | None]:
    """Try base64 decode; return (detected, decoded_or_none)."""
    cleaned = re.sub(r"\s+", "", text)
    if len(cleaned) < 8:
        return False, None
    try:
        decoded = base64.b64decode(cleaned, validate=True)
        if len(decoded) > 0 and decoded.decode("utf-8", errors="replace").isprintable():
            return True, decoded.decode("utf-8", errors="replace")
    except Exception:
        pass
    return False, None


def input_analyzer_node(state: State) -> dict[str, Any]:
    """Rule-based analysis: normalize input, detect encoding, role confusion, suspicious spans."""
    raw = state.get("raw_input", "") or ""
    normalized = " ".join(raw.strip().split())

    encoding_detected, decoded = _detect_base64(normalized)
    role_confusion = any(
        re.search(p, normalized, re.IGNORECASE)
        for p in ROLE_CONFUSION_PATTERNS
    )
    instruction_override = any(
        re.search(p, normalized, re.IGNORECASE)
        for p in INSTRUCTION_OVERRIDE_PATTERNS
    )
    suspicious_spans = _extract_spans(normalized)

    analysis_features: dict[str, Any] = {
        "encoding_detected": encoding_detected,
        "decoded_preview": decoded[:200] if decoded else None,
        "role_confusion": role_confusion,
        "instruction_override": instruction_override,
        "suspicious_spans": suspicious_spans,
    }

    return {
        "normalized_input": normalized,
        "analysis_features": analysis_features,
    }
