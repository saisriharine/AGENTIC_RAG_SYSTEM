# retrieval/retriever.py
"""High-level retrieval: hybrid search children → fetch parent chunks."""

from retrieval.hybrid_search import hybrid_search
from ingestion.chunking import get_parent_chunk


def search_and_retrieve(query: str, top_k: int = 5) -> dict:
    """
    Full retrieval pipeline:
      1. Hybrid search (dense + BM25 + RRF) for child chunks
      2. Deduplicate parent IDs
      3. Fetch full parent chunks

    Returns: {child_hits, parent_chunks, source_files}
    """
    child_hits = hybrid_search(query, top_k=top_k)

    seen_parents = set()
    parent_chunks = []
    for hit in child_hits:
        pid = hit.get("parent_id", "")
        if pid and pid not in seen_parents:
            seen_parents.add(pid)
            parent = get_parent_chunk(pid)
            if parent:
                parent_chunks.append(parent)

    source_files = list(set(h["source_file"] for h in child_hits))
    return {
        "child_hits": child_hits,
        "parent_chunks": parent_chunks,
        "source_files": source_files,
    }