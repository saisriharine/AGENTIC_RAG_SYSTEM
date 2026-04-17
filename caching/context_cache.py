# caching/context_cache.py
"""Disk-based caching for LLM calls. Reduces cost and latency on repeated queries.
Primary: Groq Cloud API (fast inference). Fallback: Ollama (local)."""

import hashlib
import os
import diskcache
from langchain_core.messages import SystemMessage, HumanMessage

from config import (
    CACHE_DIR, OLLAMA_BASE_URL, LLM_MODEL, LLM_TEMPERATURE,
    GROQ_API_KEY, GROQ_MODEL,
)

_cache = None
_groq_llm = None
_ollama_llm = None


def _get_cache() -> diskcache.Cache:
    """Get or create the disk cache (singleton)."""
    global _cache
    if _cache is None:
        os.makedirs(CACHE_DIR, exist_ok=True)
        _cache = diskcache.Cache(CACHE_DIR)
    return _cache


def _get_groq_llm():
    """Get or create the Groq LLM client (singleton). Returns None if no API key."""
    global _groq_llm
    if _groq_llm is None and GROQ_API_KEY:
        from langchain_groq import ChatGroq
        _groq_llm = ChatGroq(
            model=GROQ_MODEL,
            api_key=GROQ_API_KEY,
            temperature=LLM_TEMPERATURE,
        )
    return _groq_llm


def _get_ollama_llm():
    """Get or create the Ollama LLM client (singleton fallback)."""
    global _ollama_llm
    if _ollama_llm is None:
        from langchain_ollama import ChatOllama
        _ollama_llm = ChatOllama(
            model=LLM_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=LLM_TEMPERATURE,
        )
    return _ollama_llm


def _make_cache_key(system_prompt: str, user_input: str) -> str:
    """Create a SHA-256 cache key from prompt + input."""
    raw = f"{system_prompt}|||{user_input}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def cached_llm_call(system_prompt: str, user_input: str, ttl: int = 3600) -> str:
    """
    Call the LLM with disk caching.
    Primary: Groq Cloud API (fast). Fallback: Ollama (local).

    Args:
        system_prompt: The system prompt text
        user_input: The user message / context
        ttl: Cache time-to-live in seconds (default 1 hour)

    Returns:
        The LLM response text
    """
    cache = _get_cache()
    key = _make_cache_key(system_prompt, user_input)

    # Check cache
    cached = cache.get(key)
    if cached is not None:
        print(f"  [CACHE HIT] key={key[:12]}...")
        return cached

    # Try Groq first (fast cloud inference)
    groq_llm = _get_groq_llm()
    if groq_llm is not None:
        try:
            print(f"  [CACHE MISS] Calling Groq ({GROQ_MODEL})...")
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_input),
            ]
            response = groq_llm.invoke(messages)
            result = response.content
            cache.set(key, result, expire=ttl)
            return result
        except Exception as e:
            print(f"  [GROQ ERROR] {e} — falling back to Ollama...")

    # Fallback to Ollama (local inference)
    print(f"  [FALLBACK] Calling Ollama ({LLM_MODEL})...")
    ollama_llm = _get_ollama_llm()
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_input),
    ]
    response = ollama_llm.invoke(messages)
    result = response.content

    # Store in cache
    cache.set(key, result, expire=ttl)
    return result