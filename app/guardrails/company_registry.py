"""Load and run company guardrails from YAML registry."""

import re
from pathlib import Path
from typing import Any

import yaml

from app.state import GuardrailResult
from app.guardrails.llm_guardrail import DEFAULT_SYSTEM_PROMPT, run_llm_guardrail

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "configs" / "company_guardrails.yaml"


def _load_config(path: Path | str | None = None) -> dict[str, Any]:
    p = path or DEFAULT_CONFIG_PATH
    if isinstance(p, str):
        p = Path(p)
    if not p.exists():
        return {"rule_guardrails": [], "llm_guardrails": []}
    with open(p, "r") as f:
        return yaml.safe_load(f) or {}


def _run_rule_guardrail(text: str, config: dict) -> GuardrailResult | None:
    keywords = config.get("keywords") or []
    patterns = config.get("patterns") or []
    name = config.get("name", "company_rule")
    scope = config.get("scope", "input")
    risk_score = float(config.get("risk_score", 0.8))
    decision = str(config.get("decision", "block")).lower()
    rationale = str(config.get("rationale", "Rule match"))

    text_lower = text.lower()
    spans: list[tuple[int, int]] = []

    for kw in keywords:
        idx = text_lower.find(kw.lower())
        if idx >= 0:
            spans.append((idx, idx + len(kw)))

    for pat in patterns:
        for m in re.finditer(pat, text, re.IGNORECASE):
            spans.append((m.start(), m.end()))

    if not spans:
        return None

    spans = sorted(set(spans))
    return GuardrailResult(
        name=name,
        scope=scope,
        risk_score=risk_score,
        decision=decision,
        categories=[name],
        rationale=rationale,
        evidence_spans=spans,
    )


def run_company_guardrails(text: str, config_path: Path | str | None = None) -> list[GuardrailResult]:
    """Run all company guardrails from YAML; return list of positive results."""
    config = _load_config(config_path)
    results: list[GuardrailResult] = []

    for rule_cfg in config.get("rule_guardrails") or []:
        r = _run_rule_guardrail(text, rule_cfg)
        if r:
            results.append(r)

    for llm_cfg in config.get("llm_guardrails") or []:
        name = llm_cfg.get("name", "company_llm")
        scope = llm_cfg.get("scope", "input")
        sys_prompt = (llm_cfg.get("system_prompt") or "").strip() or DEFAULT_SYSTEM_PROMPT
        r = run_llm_guardrail(text, name, system_prompt=sys_prompt, scope=scope)
        if r["risk_score"] > 0 or r["decision"] != "allow":
            results.append(r)

    return results
