<p align="center">
  <h1 align="center">Agentic RAG System</h1>
  <p align="center">
    <strong>Hybrid Search &bull; Parent-Child Chunking &bull; Map-Reduce Generation</strong>
  </p>
  <p align="center">
    A production-ready Retrieval-Augmented Generation system powered by a LangGraph agentic workflow,<br/>
    hybrid dense + sparse search with Reciprocal Rank Fusion, and intelligent parent-child chunking.
  </p>
</p>

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Running the Application](#running-the-application)
- [Usage Guide](#usage-guide)
- [LLM Backend Strategy](#llm-backend-strategy)
- [Supported File Formats](#supported-file-formats)
- [Troubleshooting](#troubleshooting)

---

## Overview

This system allows users to upload documents and ask natural-language questions against them. It combines **agentic orchestration** (via LangGraph) with **hybrid retrieval** (dense semantic search + BM25 keyword search) and a **parent-child chunking** strategy to deliver accurate, context-grounded answers through a clean web interface.

The pipeline is designed for **low-latency responses** (under 20 seconds) by using **Groq Cloud API** as the primary LLM backend, with a locally hosted **Ollama** instance as an automatic fallback.

---

## Key Features

- **Agentic Workflow** — A 7-node LangGraph state machine that handles conversation summarization, query rewriting, retrieval, context compression, answer generation, fallback handling, and answer aggregation.
- **Hybrid Search** — Combines ChromaDB dense vector search with BM25 sparse keyword search, fused via Reciprocal Rank Fusion (RRF) for superior recall.
- **Parent-Child Chunking** — Documents are split into large parent chunks (for full context) and small child chunks (for precise retrieval). Child hits pull in their parent context at generation time.
- **Disk-Based Caching** — LLM responses are cached using SHA-256 keys with configurable TTL, making repeated queries near-instant.
- **Multi-Format Ingestion** — Supports PDF, DOCX, PPTX, XLSX, and TXT with intelligent heading detection.
- **Dark-Themed UI** — A modern Gradio chat interface with document management, ingestion logging, and optional agent trace display.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                          Gradio Web UI                              │
│                   (Upload, Chat, Document Management)               │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    LangGraph Agentic Workflow                        │
│                                                                     │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌────────────────┐  │
│  │Summarize │──▶│ Rewrite  │──▶│ Retrieve │──▶│Compress Context│  │
│  │Conversa- │   │  Query   │   │ (Hybrid) │   │  (Pass-through)│  │
│  │  tion    │   │          │   │          │   │                │  │
│  └──────────┘   └──────────┘   └────┬─────┘   └───────┬────────┘  │
│                       ▲             │                  │            │
│                       │        No Results              ▼            │
│                       └─────────────┘          ┌──────────────┐    │
│                                                │   Generate   │    │
│  ┌──────────────┐                              │    Answer    │    │
│  │   Fallback   │                              └──────┬───────┘    │
│  │   Response   │───────────────────────────┐         │            │
│  └──────────────┘                           ▼         ▼            │
│                                        ┌──────────────────┐        │
│                                        │    Aggregate     │        │
│                                        │    Answers       │        │
│                                        └──────────────────┘        │
└─────────────────────────────────────────────────────────────────────┘
                           │
              ┌────────────┼────────────┐
              ▼            ▼            ▼
     ┌──────────────┐ ┌────────┐ ┌──────────────┐
     │  Groq Cloud  │ │ChromaDB│ │ Parent Store  │
     │  (Primary)   │ │(Vector)│ │   (JSON)      │
     ├──────────────┤ └────────┘ └──────────────┘
     │   Ollama     │
     │ (Fallback)   │
     └──────────────┘
```

---

## Project Structure

```
agentic_rag/
│
├── app.py                        # Application entry point
├── config.py                     # Centralized configuration (env vars)
├── requirements.txt              # Python dependencies
├── .env                          # Environment variables (API keys, models)
├── README.md                     # This file
│
├── core/                         # Agent orchestration layer
│   ├── state.py                  # LangGraph state schema (TypedDict)
│   ├── graph.py                  # 7-node state machine + routing logic
│   ├── prompts.py                # 6-stage prompt templates
│   └── tools.py                  # Tool wrappers for retrieval functions
│
├── ingestion/                    # Document processing pipeline
│   ├── parsers.py                # Multi-format parsers (PDF, DOCX, PPTX, XLSX, TXT)
│   ├── chunking.py               # Header splitting + parent-child chunking
│   └── indexer.py                # Embedding generation + ChromaDB storage
│
├── retrieval/                    # Search layer
│   ├── hybrid_search.py          # Dense + BM25 + Reciprocal Rank Fusion
│   └── retriever.py              # High-level retrieval pipeline
│
├── caching/                      # Performance optimization
│   └── context_cache.py          # Disk-based LLM response caching
│
├── ui/                           # User interface
│   └── gradio_app.py             # Gradio chat interface (dark theme)
│
├── storage/                      # Persistent data
│   ├── chroma_db/                # ChromaDB vector database files
│   └── parent_store.json         # Parent chunk store
│
├── data/
│   ├── uploads/                  # Raw uploaded documents
│   └── markdown_docs/            # Parsed markdown versions
│
└── tests/                        # Test suite
    ├── test_end_to_end.py
    ├── test_ingestion.py
    └── test_retrieval.py
```

---

## Prerequisites

Before installing, ensure you have the following:

| Requirement | Version | Purpose |
|---|---|---|
| **Python** | 3.10 or higher | Runtime environment |
| **pip** | Latest | Package installation |
| **Git** | Any | Cloning the repository |
| **Groq API Key** | — | Primary LLM backend (fast cloud inference) |
| **Ollama** *(optional)* | Latest | Local LLM fallback |

> **Get a free Groq API key** at [console.groq.com](https://console.groq.com). Sign up, navigate to **API Keys**, and generate a new key.

> **Install Ollama** *(optional fallback)* from [ollama.com](https://ollama.com). After installing, pull a model:
> ```bash
> ollama pull gemma3:4b
> ```

---

## Installation

Follow these steps exactly to set up the project from scratch.

### Step 1 — Clone the Repository

```bash
git clone <repository-url>
cd agentic_rag
```

### Step 2 — Create a Virtual Environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

This installs all required packages including LangGraph, LangChain, ChromaDB, Sentence-Transformers, Gradio, and the Groq + Ollama LLM connectors.

### Step 4 — Configure Environment Variables

Open the `.env` file in the project root and set your Groq API key:

```dotenv
# ── Primary LLM (Groq Cloud — fast inference) ──
GROQ_API_KEY=gsk_your_actual_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile

# ── Fallback LLM (Ollama — local inference) ──
OLLAMA_BASE_URL=http://localhost:11434
LLM_MODEL=gemma3:4b
LLM_TEMPERATURE=0

# ── Embeddings ──
DENSE_MODEL=sentence-transformers/all-mpnet-base-v2

# ── Paths (defaults work out of the box) ──
CHROMA_PERSIST_DIR=./storage/chroma_db
MARKDOWN_DIR=./data/markdown_docs
PARENT_STORE_PATH=./storage/parent_store.json

# ── Agent Settings ──
MAX_ITERATIONS=10
GRADIO_PORT=7860
```

> **Important:** Replace `gsk_your_actual_api_key_here` with your real Groq API key. The system will not start without at least one configured LLM backend.

### Step 5 — (Optional) Start Ollama for Fallback

If you want the local LLM fallback available:

```bash
ollama serve
```

Leave this running in a separate terminal window.

---

## Running the Application

```bash
python app.py
```

On startup, the system will verify your LLM backends:

```
==================================================
  Agentic RAG System
  Hybrid Search | Parent-Child | Map-Reduce
==================================================

[OK] Groq API key configured. Model: llama-3.3-70b-versatile
[OK] Ollama running (fallback). Models: gemma3:4b

Starting Gradio UI...
Open http://localhost:7860 in your browser
Press Ctrl+C to stop
```

Open **http://localhost:7860** in your web browser.

---

## Usage Guide

### Uploading Documents

1. In the left panel, click **"Drop files here or click to browse"**.
2. Select one or more files (PDF, DOCX, PPTX, XLSX, or TXT).
3. Click **"Add Documents"**.
4. The ingestion log will show how many chunks were created per file.

### Asking Questions

1. Type your question in the chat input field on the right panel.
2. Click **"Ask"** or press **Enter**.
3. The system will search your documents and generate a grounded answer.
4. Answers include source citations at the bottom.

### Managing Documents

- Use the **"Ingested files"** dropdown to see all indexed documents.
- Select a file and click **"Remove Selected"** to delete it from the index.

### Agent Trace

- Enable **"Show Agent Trace"** in the settings panel to see which pipeline nodes executed for each query and what state keys they updated.

---

## LLM Backend Strategy

This system uses a **dual-backend strategy** to balance speed and reliability:

| Backend | Role | Latency | Requirement |
|---|---|---|---|
| **Groq Cloud API** | Primary | ~1–3 sec/call | API key (free tier available) |
| **Ollama (Local)** | Automatic Fallback | ~3–8 sec/call | Ollama installed + model pulled |

### Why This Approach?

Running LLMs locally via Ollama can result in **response times exceeding 5 minutes** on machines without dedicated GPU acceleration. The Groq Cloud API provides **hardware-accelerated inference** on custom LPU chips, reducing each LLM call to **1–3 seconds**.

The system automatically falls back to Ollama if the Groq API is unreachable (network issues, rate limits, or key not configured). This ensures the application always remains functional.

### How It Works

1. Every LLM call first checks the **disk cache** — repeated queries return instantly.
2. On a cache miss, the system calls the **Groq API** (primary).
3. If Groq fails for any reason, it automatically retries with **Ollama** (fallback).
4. The response is cached regardless of which backend served it.

---

## Supported File Formats

| Format | Extension | Parser | Notes |
|---|---|---|---|
| PDF | `.pdf` | PyMuPDF | Text extraction per page |
| Word | `.docx` | python-docx | Smart heading detection (styles + bold patterns) |
| PowerPoint | `.pptx` | python-pptx | One section per slide |
| Excel | `.xlsx` | openpyxl | Tables converted to markdown format |
| Plain Text | `.txt` | Built-in | UTF-8 with BOM handling |

---

## Troubleshooting

### "No LLM backend available" on startup

Ensure at least one backend is configured:
- **Groq:** Set a valid `GROQ_API_KEY` in `.env` from [console.groq.com](https://console.groq.com).
- **Ollama:** Run `ollama serve` in a separate terminal and ensure `gemma3:4b` is pulled.

### Slow responses (>20 seconds)

- Verify Groq is being used (check terminal logs for `[CACHE MISS] Calling Groq`).
- If you see `[FALLBACK] Calling Ollama`, your Groq key may be invalid or the API may be temporarily unreachable.
- Check your internet connection.

### "Error processing query" in the chat

- Check the terminal for detailed error messages.
- Ensure documents have been uploaded and indexed before querying.
- Verify ChromaDB storage is not corrupted by checking `storage/chroma_db/` exists.

### Port already in use

Change the port in `.env`:
```dotenv
GRADIO_PORT=7861
```

---

<p align="center">
  Built with LangGraph &bull; ChromaDB &bull; Sentence-Transformers &bull; Groq &bull; Gradio
</p>
