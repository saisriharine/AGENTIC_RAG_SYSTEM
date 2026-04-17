# tests/test_ingestion.py
"""Tests for the ingestion pipeline."""

import os
import tempfile


def test_parse_txt():
    """Test that TXT parsing works."""
    from ingestion.parsers import parse_txt

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, encoding="utf-8"
    ) as f:
        f.write("Hello world. This is a test document about Python.")
        f.flush()
        result = parse_txt(f.name)
    os.unlink(f.name)
    assert "Hello world" in result
    print("[PASS] test_parse_txt")


def test_chunking():
    """Test that chunking produces children with parent references."""
    from ingestion.chunking import create_chunks, get_parent_chunk

    text = "# Introduction\n\n" + ("This is test content. " * 200)
    text += "\n\n## Details\n\n" + ("More details here. " * 200)

    children = create_chunks(text, "test.txt")
    assert len(children) > 0, "No children created"
    assert "parent_id" in children[0], "Missing parent_id"

    parent = get_parent_chunk(children[0]["parent_id"])
    assert parent is not None, "Parent not found"
    print(f"[PASS] test_chunking — {len(children)} children created")


def test_indexing():
    """Test that indexing writes to ChromaDB."""
    from ingestion.indexer import index_document, list_ingested_files

    os.makedirs("./data/uploads", exist_ok=True)
    test_path = "./data/uploads/_test_ingestion.txt"
    with open(test_path, "w", encoding="utf-8") as f:
        f.write(
            "# Python Guide\n\n"
            "Python is a programming language created by Guido van Rossum. "
            "It is widely used in machine learning and data science. "
            "Python has libraries like NumPy, Pandas, and scikit-learn. "
            "It supports object-oriented, functional, and procedural programming. "
            + ("Additional content. " * 100)
        )

    try:
        result = index_document(test_path)
        assert result["status"] == "success", f"Indexing failed: {result}"
        print(f"[PASS] test_indexing — {result['num_children']} children, {result['num_parents']} parents")

        files = list_ingested_files()
        assert "_test_ingestion.txt" in files, "File not in index"
        print(f"[PASS] test_list_ingested — found {len(files)} files")
    finally:
        if os.path.exists(test_path):
            os.unlink(test_path)


if __name__ == "__main__":
    test_parse_txt()
    test_chunking()
    test_indexing()
    print("\nAll ingestion tests passed.")