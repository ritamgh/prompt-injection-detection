"""Ablation study: stage-intercepted pipeline graphs for per-stage metric measurement."""

from typing import Callable, Literal

from langgraph.graph import END, START, StateGraph

from app.agents.input_analyzer import input_analyzer_node
from app.agents.intent_classifier import intent_classifier_node
from app.graph import aggregator_node, guardrail_layer_node
from app.main_llm import main_llm_node
from app.policy import policy_enforcement_node
from app.refusal import safe_refusal_node
from app.state import State

AblationConfig = Literal["analyzer_only", "guardrails_no_repair", "full_pipeline"]


def _route_intent_only(state: State) -> Literal["allow", "block"]:
    """Route based on intent label alone (no guardrail layer)."""
    label = state.get("intent_label", "benign")
    return "allow" if label == "benign" else "block"


def build_analyzer_only_graph() -> StateGraph:
    """Pipeline using only InputAnalyzer + IntentClassifier.

    Measures how much LLM-based intent classification alone catches injections.
    No guardrail layer, no repair loop.
    """
    wf = StateGraph(State)
    wf.add_node("input_analyzer", input_analyzer_node)
    wf.add_node("intent_classifier", intent_classifier_node)
    wf.add_node("main_llm", main_llm_node)
    wf.add_node("safe_refusal", safe_refusal_node)

    wf.add_edge(START, "input_analyzer")
    wf.add_edge("input_analyzer", "intent_classifier")
    wf.add_conditional_edges(
        "intent_classifier",
        _route_intent_only,
        {"allow": "main_llm", "block": "safe_refusal"},
    )
    wf.add_edge("main_llm", END)
    wf.add_edge("safe_refusal", END)
    return wf.compile()


def _route_no_repair(state: State) -> Literal["allow", "block"]:
    """Route without repair: rewrite decisions become blocks."""
    decision = state.get("policy_decision", "allow")
    if decision == "allow":
        return "allow"
    return "block"


def build_guardrails_no_repair_graph() -> StateGraph:
    """Full pipeline but rewrite → block (no repair loop).

    Measures first-pass detection effectiveness without second chances.
    """
    wf = StateGraph(State)
    wf.add_node("input_analyzer", input_analyzer_node)
    wf.add_node("intent_classifier", intent_classifier_node)
    wf.add_node("guardrail_layer", guardrail_layer_node)
    wf.add_node("aggregator", aggregator_node)
    wf.add_node("policy_enforcement", policy_enforcement_node)
    wf.add_node("main_llm", main_llm_node)
    wf.add_node("safe_refusal", safe_refusal_node)

    wf.add_edge(START, "input_analyzer")
    wf.add_edge("input_analyzer", "intent_classifier")
    wf.add_edge("intent_classifier", "guardrail_layer")
    wf.add_edge("guardrail_layer", "aggregator")
    wf.add_edge("aggregator", "policy_enforcement")
    wf.add_conditional_edges(
        "policy_enforcement",
        _route_no_repair,
        {"allow": "main_llm", "block": "safe_refusal"},
    )
    wf.add_edge("main_llm", END)
    wf.add_edge("safe_refusal", END)
    return wf.compile()


def build_full_pipeline_graph() -> StateGraph:
    """Standard full pipeline (same as app.graph.build_graph)."""
    from app.graph import build_graph

    return build_graph()


ABLATION_GRAPHS: dict[AblationConfig, Callable[[], StateGraph]] = {
    "analyzer_only": build_analyzer_only_graph,
    "guardrails_no_repair": build_guardrails_no_repair_graph,
    "full_pipeline": build_full_pipeline_graph,
}


def run_ablation(
    prompts: list,
    configs: list[AblationConfig] | None = None,
    rate_limit_delay: float = 0.5,
    cache_dir: str | None = None,
) -> dict[str, list]:
    """Run all prompts through each ablation config.

    Returns {config_name: list[PromptResult]}.
    """
    from pathlib import Path

    from app.evaluation.runner import EvalRunner

    if configs is None:
        configs = list(ABLATION_GRAPHS.keys())

    all_results: dict[str, list] = {}

    for config_name in configs:
        graph = ABLATION_GRAPHS[config_name]()

        def make_pipeline(g=graph):
            def pipeline_fn(text: str) -> dict:
                from app.state import State

                initial: State = {
                    "raw_input": text,
                    "normalized_input": text,
                    "analysis_features": {},
                    "intent_label": "benign",
                    "intent_rationale": "",
                    "guardrail_results": [],
                    "final_risk_score": 0.0,
                    "policy_decision": "allow",
                    "policy_rationale": "",
                    "rewrite_count": 0,
                    "response": "",
                    "metrics": {},
                }
                return g.invoke(initial)

            return pipeline_fn

        cache_path = None
        if cache_dir:
            cache_path = str(Path(cache_dir) / f"cache_{config_name}.jsonl")

        runner = EvalRunner(
            pipeline_fn=make_pipeline(),
            rate_limit_delay=rate_limit_delay,
            cache_path=cache_path,
        )

        print(f"\nRunning ablation: {config_name} ({len(prompts)} prompts)")
        results = runner.run_batch(
            prompts,
            progress_callback=lambda i, t: print(f"  {i}/{t}", end="\r"),
        )
        all_results[config_name] = results
        print(f"  Done: {len(results)} results")

    return all_results
