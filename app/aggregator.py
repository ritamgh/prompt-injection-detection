"""Aggregate guardrail results: precedence block > rewrite > flag > allow, final_risk_score = max."""

from app.state import GuardrailResult, GuardrailDecision

DECISION_PRECEDENCE: dict[GuardrailDecision, int] = {
    "block": 4,
    "rewrite": 3,
    "flag": 2,
    "allow": 1,
}


def aggregate(results: list[GuardrailResult]) -> tuple[float, GuardrailDecision, str]:
    """Compute final_risk_score, policy_decision (by precedence), and rationale from highest-risk."""
    if not results:
        return 0.0, "allow", "No guardrail findings"

    max_risk = max(r.get("risk_score", 0) for r in results)
    best_decision = "allow"
    best_precedence = 0
    rationale = ""

    for r in results:
        dec = r.get("decision", "allow")
        if not isinstance(dec, str):
            dec = "allow"
        dec = dec.lower()
        if dec not in DECISION_PRECEDENCE:
            dec = "allow"
        if DECISION_PRECEDENCE[dec] > best_precedence:
            best_precedence = DECISION_PRECEDENCE[dec]
            best_decision = dec
        if r.get("risk_score") == max_risk and r.get("rationale"):
            rationale = r["rationale"]

    if not rationale and results:
        rationale = results[0].get("rationale", "")

    return max_risk, best_decision, rationale
