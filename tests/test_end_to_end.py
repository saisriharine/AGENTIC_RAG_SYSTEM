# tests/test_end_to_end.py
"""End-to-end test: ingest → query → answer."""

import os


def test_e2e():
    """Full pipeline test: ingest a document, query it, get an answer."""
    from ingestion.indexer import index_document
    from core.graph import run_query

    os.makedirs("./data/uploads", exist_ok=True)
    test_path = "./data/uploads/_test_e2e.txt"

    with open(test_path, "w", encoding="utf-8") as f:
        f.write(
            "# The Eiffel Tower\n\n"
            "The Eiffel Tower is a wrought-iron lattice tower in Paris, France. "
            "It was constructed from 1887 to 1889 as the centerpiece of the "
            "1889 World's Fair. The tower is 330 metres tall and was the tallest "
            "man-made structure in the world until the Chrysler Building was "
            "completed in New York in 1930. It is named after Gustave Eiffel, "
            "whose company designed and built the tower. "
            "The tower has three levels for visitors, with restaurants on the "
            "first and second levels. The top level's upper platform is 276 m "
            "above the ground. Tickets can be purchased to ascend by stairs or "
            "lift to the first and second levels. "
            + ("The tower attracts millions of visitors each year. " * 50)
        )

    try:
        # Ingest
        result = index_document(test_path)
        print(f"Indexed: {result}")

        # Query
        print("\nRunning query (this calls the LLM — may take a moment)...")
        answer = run_query("How tall is the Eiffel Tower and who designed it?")

        print(f"\nAnswer:\n{answer['final_answer'][:500]}")
        print(f"\nClarification needed: {answer['clarification_needed']}")
        print(f"Trace steps: {len(answer['trace'])}")
        for step in answer["trace"]:
            print(f"  → {step['node']}: {step['keys_updated']}")

        assert answer["final_answer"], "No answer generated"
        print("\n[PASS] End-to-end test passed")

    finally:
        if os.path.exists(test_path):
            os.unlink(test_path)


if __name__ == "__main__":
    test_e2e()