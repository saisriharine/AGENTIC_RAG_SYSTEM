# core/state.py
"""LangGraph agent state definition."""

from typing import TypedDict, Annotated, Literal
from operator import add


class AgentState(TypedDict):
    user_query: str
    conversation_summary: str
    rewritten_queries: list[str]
    clarification_needed: bool
    clarification_question: str
    retrieved_chunks: Annotated[list[dict], add]
    parent_chunks: Annotated[list[dict], add]
    compressed_context: str
    draft_answer: str
    iteration: int
    max_iterations: int
    final_answer: str
    route: Literal["retrieve", "clarify", "rewrite", "generate", "fallback", "end"]