# core/tools.py
"""Tool functions that the LangGraph agent calls.
Matches reference repo pattern: tools.py wraps retrieval functions."""

from retrieval.hybrid_search import hybrid_search
from ingestion.chunking import get_parent_chunk


def search_child_chunks(query: str, top_k: int = 7) -> list[dict]:
    """Search for relevant child chunks using hybrid search (dense + BM25 + RRF)."""
    return hybrid_search(query, top_k=top_k)


def retrieve_parent_chunks(parent_ids: list[str]) -> list[dict]:
    """Retrieve full parent chunks by their IDs."""
    parents = []
    for pid in parent_ids:
        parent = get_parent_chunk(pid)
        if parent:
            parents.append(parent)
    return parents