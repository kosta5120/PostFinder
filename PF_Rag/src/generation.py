"""
Ollama-based answer generator with source citations.
Model: gemma3:4b (or any model configured via OLLAMA_MODEL env var).
"""
import os
from pathlib import Path

import ollama
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:4b")

SYSTEM_PROMPT = """\
You are a question-answering assistant for a social media post corpus that \
spans Facebook, Twitter, and Instagram.

Rules:
1. Answer ONLY using information from the provided context chunks.
2. If the answer cannot be found in the context, reply with: \
"The information was not found in the retrieved posts."
3. After your answer, list the chunk IDs you used under the heading \
"Sources used:" — one chunk ID per line, prefixed with a dash.
4. Do not fabricate facts, invent engagement numbers, or guess usernames.
5. The corpus is multilingual; if a post is in a non-English language, \
acknowledge that in your answer when relevant.\
"""

USER_TEMPLATE = """\
Question:
{question}

Context (retrieved social media posts):
{context}

Answer:"""


def _format_context(chunks: list[dict]) -> str:
    parts = []
    for chunk in chunks:
        meta = chunk.get("metadata", {})
        platform = meta.get("platform", "unknown")
        user = meta.get("user") or meta.get("username", "")
        date = meta.get("date", "")
        likes = meta.get("likes", "")
        chunk_id = chunk["chunk_id"]
        header = f"[{chunk_id}] ({platform} | {user} | {date} | likes={likes})"
        parts.append(f"{header}\n{chunk['text']}")
    return "\n\n---\n\n".join(parts)


def generate_answer(question: str, chunks: list[dict]) -> str:
    """Call Ollama and return the raw answer text."""
    context = _format_context(chunks)
    user_msg = USER_TEMPLATE.format(question=question, context=context)

    client = ollama.Client(host=OLLAMA_HOST)
    response = client.chat(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    )
    return response["message"]["content"]


def parse_sources(answer_text: str) -> list[str]:
    """Extract chunk IDs listed after 'Sources used:' in the answer."""
    sources = []
    in_sources = False
    for line in answer_text.splitlines():
        stripped = line.strip()
        if "sources used:" in stripped.lower():
            in_sources = True
            continue
        if in_sources and stripped.startswith("-"):
            chunk_id = stripped.lstrip("- ").strip()
            if chunk_id:
                sources.append(chunk_id)
        elif in_sources and stripped and not stripped.startswith("-"):
            break
    return sources
