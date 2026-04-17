# ingestion/chunking.py
"""Markdown-header splitting + parent-child chunking.
Matches reference repo strategy: split by headers, then parent-child within."""

import uuid
import json
import os
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from config import (
    CHILD_CHUNK_SIZE,
    CHILD_CHUNK_OVERLAP,
    MIN_PARENT_SIZE,
    MAX_PARENT_SIZE,
    HEADERS_TO_SPLIT_ON,
    PARENT_STORE_PATH,
)


def _load_parent_store() -> dict:
    """Load the parent chunk store from disk.
    Handles UTF-8 BOM (written by PowerShell) gracefully."""
    if not os.path.exists(PARENT_STORE_PATH):
        return {}
    try:
        # utf-8-sig strips BOM if present, works normally if absent
        with open(PARENT_STORE_PATH, "r", encoding="utf-8-sig") as f:
            content = f.read().strip()
            if not content:
                return {}
            return json.loads(content)
    except (json.JSONDecodeError, UnicodeDecodeError):
        # If file is corrupted, start fresh
        print(f"  [WARN] parent_store.json was corrupted — starting fresh")
        return {}


def _save_parent_store(store: dict):
    """Persist the parent chunk store to disk.
    Always writes plain UTF-8 without BOM."""
    os.makedirs(os.path.dirname(PARENT_STORE_PATH), exist_ok=True)
    # Explicitly use utf-8 (not utf-8-sig) to avoid writing a BOM
    with open(PARENT_STORE_PATH, "w", encoding="utf-8") as f:
        json.dump(store, f, indent=2, ensure_ascii=False)


def create_chunks(markdown_text: str, source_file: str) -> list[dict]:
    """
    Two-phase chunking:
      Phase 1 — Split by markdown headers (H1, H2, H3) to identify logical sections.
      Phase 2 — Merge small sections / split large ones to form parent chunks
                within [MIN_PARENT_SIZE, MAX_PARENT_SIZE].
      Phase 3 — Split each parent into child chunks of CHILD_CHUNK_SIZE.

    Children are returned. Parents are stored in parent_store.json.

    Each child dict contains:
      child_id, child_text, parent_id, source_file, section_header
    """
    parent_store = _load_parent_store()

    # Phase 1: Split by markdown headers
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=HEADERS_TO_SPLIT_ON,
        strip_headers=False,
    )
    header_sections = header_splitter.split_text(markdown_text)

    # Phase 2: Build parent chunks from header sections
    parent_texts = []  # list of (text, section_header)
    current_parent = ""
    current_header = ""

    for section in header_sections:
        section_text = section.page_content
        section_header = " > ".join(
            str(v) for v in section.metadata.values()
        ) if section.metadata else ""

        candidate = (current_parent + "\n\n" + section_text).strip() if current_parent else section_text

        if len(candidate) > MAX_PARENT_SIZE:
            # Save accumulated parent if it has content
            if current_parent.strip():
                parent_texts.append((current_parent.strip(), current_header))
            # If this single section is too large, split it further
            if len(section_text) > MAX_PARENT_SIZE:
                big_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=MAX_PARENT_SIZE,
                    chunk_overlap=200,
                )
                sub_parts = big_splitter.split_text(section_text)
                for part in sub_parts:
                    parent_texts.append((part.strip(), section_header))
                current_parent = ""
                current_header = ""
            else:
                current_parent = section_text
                current_header = section_header
        elif len(candidate) >= MIN_PARENT_SIZE:
            parent_texts.append((candidate.strip(), section_header or current_header))
            current_parent = ""
            current_header = ""
        else:
            current_parent = candidate
            current_header = current_header or section_header

    # Flush remaining accumulated parent
    if current_parent.strip():
        parent_texts.append((current_parent.strip(), current_header))

    # Fallback: if no sections produced, treat entire text as one parent
    if not parent_texts and markdown_text.strip():
        parent_texts = [(markdown_text.strip(), "")]

    # Phase 3: Create child chunks from each parent
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHILD_CHUNK_SIZE,
        chunk_overlap=CHILD_CHUNK_OVERLAP,
    )

    all_children = []
    for parent_text, section_header in parent_texts:
        parent_id = str(uuid.uuid4())
        parent_store[parent_id] = {
            "text": parent_text,
            "source_file": source_file,
            "section_header": section_header,
        }

        child_texts = child_splitter.split_text(parent_text)
        for child_text in child_texts:
            child_id = str(uuid.uuid4())
            all_children.append({
                "child_id": child_id,
                "child_text": child_text,
                "parent_id": parent_id,
                "source_file": source_file,
                "section_header": section_header,
            })

    _save_parent_store(parent_store)
    return all_children


def get_parent_chunk(parent_id: str) -> dict | None:
    """Retrieve a single parent chunk by ID."""
    store = _load_parent_store()
    data = store.get(parent_id)
    if data:
        return {"parent_id": parent_id, **data}
    return None


def delete_chunks_for_file(source_file: str):
    """Remove all parent chunks belonging to a source file."""
    store = _load_parent_store()
    to_delete = [pid for pid, d in store.items() if d.get("source_file") == source_file]
    for pid in to_delete:
        del store[pid]
    _save_parent_store(store)