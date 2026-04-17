# retrieval/hybrid_search.py
"""Hybrid search: Dense (ChromaDB) + Sparse (BM25) + Reciprocal Rank Fusion.

NOTE: Imports from ingestion.indexer are done INSIDE functions to avoid
circular imports (indexer imports from here for cache invalidation).
"""

import re
from rank_bm25 import BM25Okapi

# ── Cached BM25 index ──
_bm25_cache = None
_bm25_doc_count = -1


def _tokenize(text: str) -> list[str]:
    """Simple whitespace+punctuation tokenizer for BM25."""
    return re.findall(r"\w+", text.lower())


def invalidate_bm25_cache():
    """Call this after indexing or deleting documents."""
    global _bm25_cache, _bm25_doc_count
    _bm25_cache = None
    _bm25_doc_count = -1


def _build_bm25_index():
    """Build or return cached BM25 index. Only rebuilds when doc count changes."""
    global _bm25_cache, _bm25_doc_count

    # Lazy import to avoid circular dependency
    from ingestion.indexer import _get_collection

    collection = _get_collection()
    current_count = collection.count()

    if current_count == 0:
        return None

    if _bm25_cache is not None and _bm25_doc_count == current_count:
        return _bm25_cache

    all_docs = collection.get(include=["documents", "metadatas"])
    doc_ids = all_docs["ids"]
    doc_texts = all_docs["documents"]
    doc_metas = all_docs["metadatas"]

    tokenized = [_tokenize(text) for text in doc_texts]
    if not tokenized or all(len(t) == 0 for t in tokenized):
        return None

    bm25 = BM25Okapi(tokenized)
    _bm25_cache = (bm25, doc_ids, doc_texts, doc_metas)
    _bm25_doc_count = current_count
    return _bm25_cache


def hybrid_search(query: str, top_k: int = 5, rrf_k: int = 60) -> list[dict]:
    """
    Hybrid search combining:
      1. Dense semantic search via ChromaDB (cosine similarity)
      2. Sparse BM25 keyword search via rank_bm25
      3. Reciprocal Rank Fusion: score(d) = sum( 1/(k + rank_i) )
    """
    # Lazy imports to avoid circular dependency
    from ingestion.indexer import _get_collection, _get_embed_model

    collection = _get_collection()
    if collection.count() == 0:
        return []

    model = _get_embed_model()
    n_fetch = min(20, collection.count())

    # --- Dense search ---
    query_embedding = model.encode([query], show_progress_bar=False).tolist()
    dense_results = collection.query(
        query_embeddings=query_embedding,
        n_results=n_fetch,
        include=["documents", "metadatas", "distances"],
    )
    dense_ids = dense_results["ids"][0]
    dense_docs = dense_results["documents"][0]
    dense_metas = dense_results["metadatas"][0]

    # --- Sparse BM25 search ---
    bm25_data = _build_bm25_index()
    sparse_ids = []
    sparse_docs = []
    sparse_metas = []

    if bm25_data is not None:
        bm25, all_ids, all_texts, all_metas = bm25_data
        query_tokens = _tokenize(query)
        if query_tokens:
            scores = bm25.get_scores(query_tokens)
            top_indices = sorted(
                range(len(scores)), key=lambda i: scores[i], reverse=True
            )[:n_fetch]
            sparse_ids = [all_ids[i] for i in top_indices]
            sparse_docs = [all_texts[i] for i in top_indices]
            sparse_metas = [all_metas[i] for i in top_indices]

    # --- Reciprocal Rank Fusion ---
    rrf_scores = {}
    doc_info = {}

    for rank, doc_id in enumerate(dense_ids):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (rrf_k + rank + 1)
        if doc_id not in doc_info:
            doc_info[doc_id] = {
                "child_text": dense_docs[rank],
                "parent_id": dense_metas[rank].get("parent_id", ""),
                "source_file": dense_metas[rank].get("source_file", ""),
            }

    for rank, doc_id in enumerate(sparse_ids):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (rrf_k + rank + 1)
        if doc_id not in doc_info:
            doc_info[doc_id] = {
                "child_text": sparse_docs[rank],
                "parent_id": sparse_metas[rank].get("parent_id", ""),
                "source_file": sparse_metas[rank].get("source_file", ""),
            }

    sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)

    results = []
    for doc_id in sorted_ids[:top_k]:
        info = doc_info[doc_id]
        results.append({
            "child_id": doc_id,
            "child_text": info["child_text"],
            "parent_id": info["parent_id"],
            "source_file": info["source_file"],
            "rrf_score": rrf_scores[doc_id],
        })

    return results