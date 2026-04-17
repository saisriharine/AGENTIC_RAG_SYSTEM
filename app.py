# app.py
"""Single-command launcher. Matches reference repo's app.py entry point."""

import sys


def check_groq():
    """Verify Groq API key is configured."""
    from config import GROQ_API_KEY, GROQ_MODEL
    if GROQ_API_KEY and GROQ_API_KEY != "your_groq_api_key_here":
        print(f"[OK] Groq API key configured. Model: {GROQ_MODEL}")
        return True
    print("[WARN] Groq API key not set in .env (GROQ_API_KEY).")
    return False


def check_ollama():
    """Verify Ollama is running and show available models."""
    try:
        import httpx
        r = httpx.get("http://localhost:11434/api/tags", timeout=5)
        if r.status_code == 200:
            models = [m.get("name", "") for m in r.json().get("models", [])]
            print(f"[OK] Ollama running (fallback). Models: {', '.join(models)}")
            return True
    except Exception:
        pass
    print("[WARN] Ollama is not running (fallback unavailable).")
    return False


def main():
    print("=" * 50)
    print("  Agentic RAG System")
    print("  Hybrid Search | Parent-Child | Map-Reduce")
    print("=" * 50)
    print()

    has_groq = check_groq()
    has_ollama = check_ollama()

    if not has_groq and not has_ollama:
        print("\n[ERROR] No LLM backend available.")
        print("  Option 1: Set GROQ_API_KEY in .env (recommended, fast)")
        print("  Option 2: Start Ollama with: ollama serve")
        sys.exit(1)

    if not has_groq:
        print("\n[INFO] Running with Ollama only (slower). Set GROQ_API_KEY for faster responses.")

    print()
    print("Starting Gradio UI...")
    print("Open http://localhost:7860 in your browser")
    print("Press Ctrl+C to stop")
    print()

    from ui.gradio_app import main as launch_ui
    launch_ui()


if __name__ == "__main__":
    main()