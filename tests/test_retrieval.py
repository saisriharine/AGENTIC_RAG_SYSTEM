# tests/test_retrieval.py
"""Tests for the hybrid retrieval pipeline."""

import os


def test_hybrid_search():
    """Test hybrid search returns results after indexing."""
    from ingestion.indexer import index_document
    from retrieval.hybrid_search import hybrid_search

    os.makedirs("./data/uploads", exist_ok=True)
    test_path = "./data/uploads/_test_retrieval.txt"
    with open(test_path, "w", encoding="utf-8") as f:
        f.write(
            "# JavaScript Basics\n\n"
            "JavaScript is a scripting language for web development. "
            "It runs in browsers and on servers via Node.js. "
            "JavaScript supports asynchronous programming with Promises. "
            "React, Angular, and Vue are popular JavaScript frameworks. "
            + ("Web development is important. " * 100)
        )

    try:
        index_document(test_path)

        # Test dense + BM25 + RRF hybrid search
        results = hybrid_search("JavaScript frameworks", top_k=3)
        assert len(results) > 0, "Hybrid search returned no results"
        assert "rrf_score" in results[0], "Missing rrf_score"
        print(f"[PASS] test_hybrid_search — {len(results)} results")
        for r in results:
            print(f"       score={r['rrf_score']:.4f}  {r['child_text'][:60]}...")

    finally:
        if os.path.exists(test_path):
            os.unlink(test_path)


def test_search_and_retrieve():
    """Test full retrieval pipeline: children → parents."""
    from retrieval.retriever import search_and_retrieve

    result = search_and_retrieve("JavaScript web development", top_k=3)
    assert len(result["parent_chunks"]) > 0, "No parent chunks retrieved"
    print(
        f"[PASS] test_search_and_retrieve — "
        f"{len(result['child_hits'])} children, "
        f"{len(result['parent_chunks'])} parents"
    )


if __name__ == "__main__":
    test_hybrid_search()
    test_search_and_retrieve()
    print("\nAll retrieval tests passed.")