# core/graph.py
"""LangGraph state machine with self-correction, clarification,
and map-reduce. Optimized to skip unnecessary LLM calls."""

from langgraph.graph import StateGraph, END

from config import MAX_ITERATIONS, BASE_TOKEN_THRESHOLD
from core.state import AgentState
from core.prompts import (
    get_conversation_summary_prompt,
    get_rewrite_query_prompt,
    get_orchestrator_prompt,
    get_context_compression_prompt,
    get_fallback_response_prompt,
    get_aggregation_prompt,
)
from core.tools import search_child_chunks, retrieve_parent_chunks
from caching.context_cache import cached_llm_call


# ──────────────────────────────────────────────
# Node functions
# ──────────────────────────────────────────────

def summarize_conversation(state: AgentState) -> dict:
    """Node 1: Summarize conversation history (Prompt 1).
    OPTIMIZATION: Skip if no prior conversation — saves ~4 sec."""
    summary = state.get("conversation_summary", "")
    if not summary or len(summary.strip()) < 10:
        return {"conversation_summary": ""}
    prompt = get_conversation_summary_prompt()
    result = cached_llm_call(
        prompt,
        f"Conversation so far:\n{summary}\n\nNew query: {state['user_query']}",
    )
    return {"conversation_summary": result}


def rewrite_query(state: AgentState) -> dict:
    """Node 2: Rewrite query for retrieval (Prompt 2).
    OPTIMIZATION: Skip if no conversation context — saves ~4 sec."""
    summary = state.get("conversation_summary", "")

    # No prior conversation = no ambiguity, use query as-is
    if not summary or len(summary.strip()) < 10:
        return {
            "rewritten_queries": [state["user_query"]],
            "clarification_needed": False,
        }

    prompt = get_rewrite_query_prompt()
    context = (
        f"conversation_summary: {summary}\n"
        f"current_query: {state['user_query']}"
    )
    result = cached_llm_call(prompt, context)

    if "unclear" in result.lower().strip():
        return {
            "clarification_needed": True,
            "clarification_question": (
                "I need more information. Could you clarify "
                "what specific topic you're asking about?"
            ),
            "rewritten_queries": [state["user_query"]],
        }

    queries = [
        q.strip().lstrip("0123456789.-) ")
        for q in result.strip().split("\n")
        if q.strip()
    ]
    if not queries:
        queries = [state["user_query"]]

    return {
        "rewritten_queries": queries[:3],
        "clarification_needed": False,
    }


def retrieve(state: AgentState) -> dict:
    """Node 3: Hybrid search + fetch parents."""
    queries = state.get("rewritten_queries", [state["user_query"]])

    all_child_hits = []
    for query in queries:
        hits = search_child_chunks(query, top_k=7)
        all_child_hits.extend(hits)

    # Deduplicate by child_id
    seen = set()
    unique_hits = []
    for hit in all_child_hits:
        if hit["child_id"] not in seen:
            seen.add(hit["child_id"])
            unique_hits.append(hit)

    # Fetch parent chunks (deduplicated by parent_id)
    parent_ids = list(set(
        h["parent_id"] for h in unique_hits if h.get("parent_id")
    ))
    parent_chunks = retrieve_parent_chunks(parent_ids)

    return {
        "retrieved_chunks": unique_hits,
        "parent_chunks": parent_chunks,
        "iteration": state.get("iteration", 0) + 1,
    }


def compress_context(state: AgentState) -> dict:
    """Node 4: Compress retrieved context (Prompt 4).
    OPTIMIZATION: Skip compression — pass raw context directly.
    The LLM can handle 10-20K chars easily. Compression wastes a full LLM call."""
    context_parts = []
    for pc in state.get("parent_chunks", []):
        source = pc.get("source_file", "unknown")
        text = pc.get("text", "")
        context_parts.append(f"### {source}\n{text}")
    raw_context = "\n\n".join(context_parts)

    print(f"  [CONTEXT] {len(raw_context)} chars — passing directly (no compression)")
    return {"compressed_context": raw_context}


def generate(state: AgentState) -> dict:
    """Node 5: Generate answer from context (Prompt 3)."""
    prompt = get_orchestrator_prompt()
    context = state.get("compressed_context", "")

    user_input = (
        f"QUESTION: {state['user_query']}\n\n"
        f"RETRIEVED DOCUMENT CONTEXT:\n"
        f"{'=' * 40}\n"
        f"{context}\n"
        f"{'=' * 40}\n\n"
        f"Using ONLY the document context above, provide a complete answer."
    )

    answer = cached_llm_call(prompt, user_input)
    return {"draft_answer": answer}


def fallback_response(state: AgentState) -> dict:
    """Node 6: Fallback answer when retrieval exhausted (Prompt 5)."""
    prompt = get_fallback_response_prompt()
    context = state.get("compressed_context", "")
    child_texts = "\n".join(
        h.get("child_text", "") for h in state.get("retrieved_chunks", [])
    )
    user_input = (
        f"USER QUERY: {state['user_query']}\n\n"
        f"Compressed Research Context:\n{context}\n\n"
        f"Retrieved Data:\n{child_texts}"
    )
    answer = cached_llm_call(prompt, user_input)
    return {"draft_answer": answer}


def aggregate_answers(state: AgentState) -> dict:
    """Node 7: Aggregate sub-answers (Prompt 6).
    OPTIMIZATION: Skip for single queries — saves ~5 sec."""
    draft = state.get("draft_answer", "")
    if not draft:
        return {
            "final_answer": (
                "I couldn't find any information to answer "
                "your question in the available sources."
            )
        }
    # Single query = no aggregation needed
    if len(state.get("rewritten_queries", [])) <= 1:
        return {"final_answer": draft}

    prompt = get_aggregation_prompt()
    answer = cached_llm_call(prompt, f"Answers to aggregate:\n{draft}")
    return {"final_answer": answer}


# ──────────────────────────────────────────────
# Routing functions
# ──────────────────────────────────────────────

def route_after_rewrite(state: AgentState) -> str:
    if state.get("clarification_needed", False):
        return "end"
    return "retrieve"


def route_after_retrieve(state: AgentState) -> str:
    has_chunks = len(state.get("parent_chunks", [])) > 0
    iteration = state.get("iteration", 0)
    max_iter = state.get("max_iterations", MAX_ITERATIONS)

    if has_chunks:
        return "compress_context"
    elif iteration < max_iter:
        return "rewrite_query"
    else:
        return "fallback_response"


# ──────────────────────────────────────────────
# Graph construction
# ──────────────────────────────────────────────

def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("summarize_conversation", summarize_conversation)
    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("retrieve", retrieve)
    graph.add_node("compress_context", compress_context)
    graph.add_node("generate", generate)
    graph.add_node("fallback_response", fallback_response)
    graph.add_node("aggregate_answers", aggregate_answers)

    graph.set_entry_point("summarize_conversation")

    graph.add_edge("summarize_conversation", "rewrite_query")

    graph.add_conditional_edges(
        "rewrite_query",
        route_after_rewrite,
        {"retrieve": "retrieve", "end": END},
    )

    graph.add_conditional_edges(
        "retrieve",
        route_after_retrieve,
        {
            "compress_context": "compress_context",
            "rewrite_query": "rewrite_query",
            "fallback_response": "fallback_response",
        },
    )

    graph.add_edge("compress_context", "generate")
    graph.add_edge("generate", "aggregate_answers")
    graph.add_edge("fallback_response", "aggregate_answers")
    graph.add_edge("aggregate_answers", END)

    return graph.compile()


_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


def run_query(user_query: str, conversation_summary: str = "") -> dict:
    graph = get_graph()

    initial_state = {
        "user_query": user_query,
        "conversation_summary": conversation_summary,
        "rewritten_queries": [],
        "clarification_needed": False,
        "clarification_question": "",
        "retrieved_chunks": [],
        "parent_chunks": [],
        "compressed_context": "",
        "draft_answer": "",
        "iteration": 0,
        "max_iterations": MAX_ITERATIONS,
        "final_answer": "",
        "route": "retrieve",
    }

    trace = []
    last_state = dict(initial_state)

    for event in graph.stream(initial_state):
        for node_name, node_output in event.items():
            trace.append({
                "node": node_name,
                "keys_updated": list(node_output.keys()),
            })
            last_state.update(node_output)

    if last_state.get("clarification_needed"):
        return {
            "final_answer": last_state.get(
                "clarification_question", "Could you clarify?"
            ),
            "clarification_needed": True,
            "trace": trace,
        }

    return {
        "final_answer": last_state.get(
            "final_answer", last_state.get("draft_answer", "")
        ),
        "clarification_needed": False,
        "trace": trace,
    }