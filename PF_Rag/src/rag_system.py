"""
Main RAG system — exposes the required answer() interface.

Usage:
    from rag_system import answer
    result = answer("Who posted about Christian Siriano at NYFW?")
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from generation import generate_answer, parse_sources
from retrieval import retrieve as _retrieve


def answer(question: str, k: int = 5) -> dict:
    """Retrieve relevant chunks and generate a grounded answer.

    Returns:
        {
            "answer": str,               # natural-language answer from Claude
            "sources": list[str],        # chunk IDs cited in the answer
            "retrieved_chunks": list[dict]  # top-k chunks with metadata & score
        }
    """
    retrieved = _retrieve(question, k=k)

    answer_text = generate_answer(question, retrieved)
    sources = parse_sources(answer_text)

    return {
        "answer": answer_text,
        "sources": sources,
        "retrieved_chunks": retrieved,
    }


if __name__ == "__main__":
    import json

    q = sys.argv[1] if len(sys.argv) > 1 else "Who posted about NYFW on Facebook?"
    result = answer(q)
    print(json.dumps(result, ensure_ascii=False, indent=2))
