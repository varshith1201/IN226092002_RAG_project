"""
Graph Workflow Engine (LangGraph)

Defines the full RAG processing pipeline as a stateful graph:

    START
      │
  classify_node ──(COMPLAINT / ACCOUNT_SPECIFIC)──► escalation_node
      │                                                   │
  retrieve_node                                           │
      │                                                   │
  evaluate_node ──(low confidence)────────────────────────┘
      │                                                   │
  generate_node                                           │
      │                                                   │
  response_node ◄─────────────────────────────────────────┘
      │
     END

The escalation_node calls `interrupt()`, pausing the graph until a
human agent provides input.  The caller (Streamlit / CLI) detects
the pause, collects human input, then resumes the graph.
"""

from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt

from src.retriever import retrieve_context
from src.llm_engine import generate_response
from src.intent_classifier import classify_intent
from config import CONFIDENCE_THRESHOLD, ESCALATION_INTENTS


# ── State schema ────────────────────────────────────────────────────────
class GraphState(TypedDict, total=False):
    query: str
    session_id: str
    intent: str
    intent_reasoning: str
    context_chunks: list
    context_sources: list
    confidence: float
    response: str
    needs_escalation: bool
    escalation_reason: str
    human_response: str
    chat_history: list
    error: str


# ── Node functions ──────────────────────────────────────────────────────

def classify_node(state: GraphState) -> dict:
    """Classify the customer's intent using the LLM."""
    result = classify_intent(state["query"])
    return {
        "intent": result["intent"],
        "intent_reasoning": result.get("reasoning", ""),
    }


def retrieve_node(state: GraphState) -> dict:
    """Fetch relevant document chunks from the vector store."""
    result = retrieve_context(state["query"], state["session_id"])
    return {
        "context_chunks": result["chunks"],
        "context_sources": result["sources"],
        "confidence": result["confidence"],
    }


def evaluate_node(state: GraphState) -> dict:
    """Decide whether retrieval quality is sufficient to answer."""
    confidence = state.get("confidence", 0.0)
    chunks = state.get("context_chunks", [])

    needs_escalation = False
    reason = ""

    if confidence < CONFIDENCE_THRESHOLD:
        needs_escalation = True
        reason = (
            f"Low retrieval confidence ({confidence:.2f} < "
            f"{CONFIDENCE_THRESHOLD})"
        )
    elif len(chunks) < 2:
        needs_escalation = True
        reason = (
            f"Insufficient context — only {len(chunks)} "
            "relevant chunk(s) found"
        )

    return {
        "needs_escalation": needs_escalation,
        "escalation_reason": reason,
    }


def generate_node(state: GraphState) -> dict:
    """Call the LLM to produce an answer grounded in retrieved context."""
    chunks = state.get("context_chunks", [])
    history = state.get("chat_history", [])

    context_text = (
        "\n\n---\n\n".join(chunks) if chunks else "No context available."
    )
    history_text = (
        "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in history[-6:]
        )
        if history
        else "No prior conversation."
    )

    try:
        response = generate_response(state["query"], context_text, history_text)
        return {"response": response, "error": ""}
    except Exception as exc:
        return {
            "response": "",
            "error": str(exc),
            "needs_escalation": True,
            "escalation_reason": f"LLM generation failed: {exc}",
        }


def escalation_node(state: GraphState) -> dict:
    """
    Pause the graph and hand control to a human agent.

    `interrupt()` suspends execution. The caller must resume the graph
    with `Command(resume=<human_response>)`.
    """
    reason = state.get("escalation_reason", "")
    intent = state.get("intent", "")

    if not reason and intent in ESCALATION_INTENTS:
        reason = f"Query classified as {intent} — requires human attention"

    payload = {
        "query": state["query"],
        "intent": intent,
        "reason": reason,
        "context": state.get("context_chunks", [])[:3],
        "confidence": state.get("confidence", 0.0),
    }

    # ── graph pauses here ──
    human_input = interrupt(payload)

    return {
        "human_response": human_input,
        "needs_escalation": True,
        "escalation_reason": reason,
    }


def response_node(state: GraphState) -> dict:
    """Format the final output — either LLM-generated or human-provided."""
    if state.get("human_response"):
        return {"response": f"[Agent Response] {state['human_response']}"}
    if state.get("response"):
        return {}  # already set by generate_node
    return {
        "response": (
            "I'm sorry, I was unable to generate a response. "
            "A support agent will follow up shortly."
        )
    }


# ── Routing helpers ─────────────────────────────────────────────────────

def _route_after_classify(state: GraphState) -> str:
    if state.get("intent") in ESCALATION_INTENTS:
        return "escalation_node"
    return "retrieve_node"


def _route_after_evaluate(state: GraphState) -> str:
    if state.get("needs_escalation"):
        return "escalation_node"
    return "generate_node"


# ── Graph builder ───────────────────────────────────────────────────────

def build_graph():
    """Construct and compile the LangGraph workflow."""
    builder = StateGraph(GraphState)

    builder.add_node("classify_node", classify_node)
    builder.add_node("retrieve_node", retrieve_node)
    builder.add_node("evaluate_node", evaluate_node)
    builder.add_node("generate_node", generate_node)
    builder.add_node("escalation_node", escalation_node)
    builder.add_node("response_node", response_node)

    builder.add_edge(START, "classify_node")
    builder.add_conditional_edges(
        "classify_node",
        _route_after_classify,
        {"escalation_node": "escalation_node", "retrieve_node": "retrieve_node"},
    )
    builder.add_edge("retrieve_node", "evaluate_node")
    builder.add_conditional_edges(
        "evaluate_node",
        _route_after_evaluate,
        {"escalation_node": "escalation_node", "generate_node": "generate_node"},
    )
    builder.add_edge("generate_node", "response_node")
    builder.add_edge("escalation_node", "response_node")
    builder.add_edge("response_node", END)

    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)
