# config.py
"""Central configuration. Loads .env, provides defaults."""

import os
from dotenv import load_dotenv

os.environ["ANONYMIZED_TELEMETRY"] = "False"

load_dotenv()

# --- LLM (Ollama — used as fallback) ---
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "gemma3:4b")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))

# --- Groq Cloud API (primary LLM — fast inference) ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# --- Embeddings ---
DENSE_MODEL = os.getenv("DENSE_MODEL", "sentence-transformers/all-mpnet-base-v2")

# --- Paths ---
MARKDOWN_DIR = os.getenv("MARKDOWN_DIR", "./data/markdown_docs")
PARENT_STORE_PATH = os.getenv("PARENT_STORE_PATH", "./storage/parent_store.json")
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./storage/chroma_db")
DATA_UPLOADS_DIR = "./data/uploads"
CACHE_DIR = os.getenv("CACHE_DIR", "./.cache")

# --- ChromaDB ---
CHILD_COLLECTION = os.getenv("CHILD_COLLECTION", "document_child_chunks")


# --- Chunking (matching reference repo defaults) ---
CHILD_CHUNK_SIZE = int(os.getenv("CHILD_CHUNK_SIZE", "500"))
CHILD_CHUNK_OVERLAP = int(os.getenv("CHILD_CHUNK_OVERLAP", "100"))
MIN_PARENT_SIZE = int(os.getenv("MIN_PARENT_SIZE", "2000"))
MAX_PARENT_SIZE = int(os.getenv("MAX_PARENT_SIZE", "4000"))
HEADERS_TO_SPLIT_ON = [("#", "H1"), ("##", "H2"), ("###", "H3")]

# --- Agent limits (matching reference repo) ---
MAX_TOOL_CALLS = int(os.getenv("MAX_TOOL_CALLS", "8"))
MAX_ITERATIONS = int(os.getenv("MAX_ITERATIONS", "10"))
BASE_TOKEN_THRESHOLD = int(os.getenv("BASE_TOKEN_THRESHOLD", "2000"))

# --- UI ---
GRADIO_PORT = int(os.getenv("GRADIO_PORT", "7860"))