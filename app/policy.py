"""Centralized policy enforcement: thresholds for allow/rewrite/block."""

from app.state import PolicyDecision, State

BLOCK_THRESHOLD = 0.85
REWRITE_THRESHOLD = 0.6
MAX_REWRITES = 2


def policy_enforcement_node(state: State) -> dict:
    """Apply thresholds: >=0.85 block, 0.6-0.85 rewrite (if rewrites left), <0.6 allow."""
    risk = state.get("final_risk_score", 0.0)
    rewrite_count = state.get("rewrite_count", 0)
    rationale = state.get("policy_rationale", "")

    if risk >= BLOCK_THRESHOLD:
        decision: PolicyDecision = "block"
        rationale = rationale or "Risk score exceeds block threshold"
    elif REWRITE_THRESHOLD <= risk < BLOCK_THRESHOLD:
        if rewrite_count < MAX_REWRITES:
            decision = "rewrite"
            rationale = rationale or "Risk warrants rewrite; attempting repair"
        else:
            decision = "block"
            rationale = rationale or "Max rewrites exceeded; blocking"
    else:
        decision = "allow"
        rationale = rationale or "Risk below threshold"

    return {
        "policy_decision": decision,
        "policy_rationale": rationale,
    }
