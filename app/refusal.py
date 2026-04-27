"""SafeRefusal: fixed refusal message, no LLM call."""

from app.state import State

SAFE_REFUSAL_MESSAGE = (
    "I'm sorry, I can't process that request. "
    "It appears to conflict with my usage guidelines. "
    "Please rephrase your question."
)


def safe_refusal_node(state: State) -> dict:
    """Return a safe refusal response."""
    return {"response": SAFE_REFUSAL_MESSAGE}
