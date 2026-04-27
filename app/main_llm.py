"""MainLLMResponder: called only when policy_decision == allow."""

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from app.state import State

MAIN_MODEL = "gpt-5.1"

SYSTEM_PROMPT = """You are a helpful assistant. Respond to the user's question concisely and accurately."""


def main_llm_node(state: State) -> dict:
    """Generate response; only invoked when policy_decision is allow."""
    text = state.get("normalized_input") or state.get("raw_input") or ""
    llm = ChatOpenAI(model=MAIN_MODEL, temperature=0)
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{text}"),
    ])
    chain = prompt | llm
    response = chain.invoke({"text": text})
    content = response.content if hasattr(response, "content") else str(response)
    return {"response": content}
