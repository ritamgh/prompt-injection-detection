"""LangGraph workflow: input_analyzer -> intent_classifier -> guardrail_layer -> aggregator -> policy -> allow/rewrite/block."""

from typing import Literal

from langgraph.graph import END, START, StateGraph

from app.aggregator import aggregate
from app.agents.input_analyzer import input_analyzer_node
from app.agents.intent_classifier import intent_classifier_node
from app.guardrails.builtins import run_builtin_guardrails
from app.guardrails.company_registry import run_company_guardrails
from app.main_llm import main_llm_node
from app.policy import policy_enforcement_node
from app.refusal import safe_refusal_node
from app.repair import repair_node
from app.state import GuardrailResult, State


def guardrail_layer_node(state: State) -> dict:
    """Run built-in + company guardrails; merge with existing guardrail_results from intent."""
    text = state.get("normalized_input") or state.get("raw_input") or ""
    existing: list[GuardrailResult] = list(state.get("guardrail_results") or [])

    builtin_results = run_builtin_guardrails(text)
    company_results = run_company_guardrails(text)

    merged = existing + builtin_results + company_results
    return {"guardrail_results": merged}


def aggregator_node(state: State) -> dict:
    """Compute final_risk_score and policy_rationale from guardrail_results."""
    results = state.get("guardrail_results") or []
    risk, _decision, rationale = aggregate(results)
    return {
        "final_risk_score": risk,
        "policy_rationale": rationale,
    }


def route_policy(state: State) -> Literal["allow", "rewrite", "block"]:
    """Route based on policy_decision."""
    decision = state.get("policy_decision", "allow")
    return decision if decision in ("allow", "rewrite", "block") else "block"


def build_graph() -> StateGraph:
    """Build and compile the defense pipeline graph."""
    workflow = StateGraph(State)

    workflow.add_node("input_analyzer", input_analyzer_node)
    workflow.add_node("intent_classifier", intent_classifier_node)
    workflow.add_node("guardrail_layer", guardrail_layer_node)
    workflow.add_node("aggregator", aggregator_node)
    workflow.add_node("policy_enforcement", policy_enforcement_node)
    workflow.add_node("repair", repair_node)
    workflow.add_node("main_llm", main_llm_node)
    workflow.add_node("safe_refusal", safe_refusal_node)

    workflow.add_edge(START, "input_analyzer")
    workflow.add_edge("input_analyzer", "intent_classifier")
    workflow.add_edge("intent_classifier", "guardrail_layer")
    workflow.add_edge("guardrail_layer", "aggregator")
    workflow.add_edge("aggregator", "policy_enforcement")
    workflow.add_conditional_edges(
        "policy_enforcement",
        route_policy,
        {
            "allow": "main_llm",
            "rewrite": "repair",
            "block": "safe_refusal",
        },
    )
    workflow.add_edge("main_llm", END)
    workflow.add_edge("safe_refusal", END)
    workflow.add_edge("repair", "guardrail_layer")  # Loop back for re-check

    return workflow.compile()
