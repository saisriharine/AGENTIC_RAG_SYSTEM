# ingestion/indexer.py
"""Embeds child chunks and writes them to ChromaDB."""
# Add at the top of ingestion/indexer.py
from retrieval.hybrid_search import invalidate_bm25_cache
import os
import chromadb
from sentence_transformers import SentenceTransformer

from config import CHROMA_PERSIST_DIR, DENSE_MODEL, CHILD_COLLECTION, MARKDOWN_DIR
from ingestion.parsers import parse_any
from ingestion.chunking import create_chunks, delete_chunks_for_file

# Lazy-loaded singletons
_chroma_client = None
_collection = None
_embed_model = None


def _get_embed_model() -> SentenceTransformer:
    """Get or create the dense embedding model (singleton)."""
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer(DENSE_MODEL)
    return _embed_model


def _get_collection():
    """Get or create the ChromaDB collection (singleton)."""
    global _chroma_client, _collection
    if _collection is None:
        _chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        _collection = _chroma_client.get_or_create_collection(
            name=CHILD_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def index_document(file_path: str) -> dict:
    """
    Full ingestion pipeline:
      1. Parse document to markdown
      2. Save processed markdown to markdown_docs/
      3. Create parent-child chunks (headers + parent-child)
      4. Embed child chunks with dense model
      5. Store in ChromaDB with metadata

    Returns dict with status, counts, source_file.
    """
    filename = os.path.basename(file_path)

    # Step 1: Parse to markdown
    markdown_text = parse_any(file_path)

    # Step 2: Save processed markdown
    os.makedirs(MARKDOWN_DIR, exist_ok=True)
    md_path = os.path.join(MARKDOWN_DIR, f"{os.path.splitext(filename)[0]}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(markdown_text)

    # Step 3: Create chunks
    children = create_chunks(markdown_text, filename)
    if not children:
        return {
            "status": "empty",
            "num_children": 0,
            "num_parents": 0,
            "source_file": filename,
        }

    # Step 4: Embed child texts
    model = _get_embed_model()
    texts = [c["child_text"] for c in children]
    embeddings = model.encode(texts, show_progress_bar=False).tolist()

    # Step 5: Store in ChromaDB
    collection = _get_collection()
    collection.add(
        ids=[c["child_id"] for c in children],
        embeddings=embeddings,
        documents=texts,
        metadatas=[
            {
                "parent_id": c["parent_id"],
                "source_file": c["source_file"],
                "section_header": c.get("section_header", ""),
            }
            for c in children
        ],
    )
    invalidate_bm25_cache()
    parent_ids = set(c["parent_id"] for c in children)
    return {
        "status": "success",
        "num_children": len(children),
        "num_parents": len(parent_ids),
        "source_file": filename,
    }


def delete_document(source_file: str):
    """Remove all chunks for a source file from ChromaDB and parent store."""
    collection = _get_collection()
    results = collection.get(where={"source_file": source_file})
    if results["ids"]:
        collection.delete(ids=results["ids"])
    delete_chunks_for_file(source_file)
    invalidate_bm25_cache()


def list_ingested_files() -> list[str]:
    """Return sorted list of unique source files in the index."""
    collection = _get_collection()
    results = collection.get(include=["metadatas"])
    files = set()
    for meta in results.get("metadatas", []):
        if meta and "source_file" in meta:
            files.add(meta["source_file"])
    return sorted(files)