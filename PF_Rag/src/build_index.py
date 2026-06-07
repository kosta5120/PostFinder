"""
Build the Qdrant vector index from scratch.

Usage:
    python src/build_index.py [--strategy post_level|fixed_size] [--chunk-size 300] [--overlap 50]

Environment variables (via .env):
    QDRANT_URL          Qdrant server URL  (default: http://localhost:6333)
    QDRANT_API_KEY      Qdrant Cloud API key (leave empty for local)
    QDRANT_COLLECTION   Collection name    (default: social_posts)
    EMBEDDING_MODEL     Sentence-transformers model name
"""
import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

load_dotenv(Path(__file__).parent.parent / ".env")

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
COLLECTION = os.getenv("QDRANT_COLLECTION", "social_posts")
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-mpnet-base-v2")
BATCH_SIZE = 64   # embedding batch
UPLOAD_BATCH = 128  # Qdrant upload batch


def get_qdrant_client() -> QdrantClient:
    if QDRANT_API_KEY:
        return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    return QdrantClient(url=QDRANT_URL)


def build_index(strategy: str = "post_level", chunk_size: int = 300, overlap: int = 50) -> None:
    # ── 1. Load and chunk documents ──────────────────────────────────────────
    print("Loading documents…")
    from utils import load_all_documents, apply_chunking, save_chunks

    docs = load_all_documents()
    print(f"  {len(docs):,} documents loaded")

    kwargs = {}
    if strategy == "fixed_size":
        kwargs = {"size": chunk_size, "overlap": overlap}

    chunks = apply_chunking(docs, strategy=strategy, **kwargs)
    print(f"  {len(chunks):,} chunks produced (strategy={strategy!r})")

    save_chunks(chunks)
    print("  Chunks saved to data/processed/chunks.jsonl")

    # ── 2. Load embedding model ───────────────────────────────────────────────
    print(f"\nLoading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)
    dim = model.get_sentence_embedding_dimension()
    print(f"  Vector dimension: {dim}")

    # ── 3. Connect to Qdrant & recreate collection ────────────────────────────
    print(f"\nConnecting to Qdrant at {QDRANT_URL}…")
    client = get_qdrant_client()

    if client.collection_exists(COLLECTION):
        print(f"  Deleting existing collection '{COLLECTION}'…")
        client.delete_collection(COLLECTION)

    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )
    print(f"  Collection '{COLLECTION}' created (dim={dim}, metric=cosine)")

    # ── 4. Embed and upload ───────────────────────────────────────────────────
    texts = [c["text"] for c in chunks]
    print(f"\nEmbedding {len(texts):,} chunks in batches of {BATCH_SIZE}…")

    all_vectors = []
    for i in tqdm(range(0, len(texts), BATCH_SIZE), unit="batch"):
        batch = texts[i : i + BATCH_SIZE]
        vecs = model.encode(batch, show_progress_bar=False, normalize_embeddings=True)
        all_vectors.extend(vecs.tolist())

    print(f"\nUploading to Qdrant in batches of {UPLOAD_BATCH}…")
    points = []
    for idx, (chunk, vector) in enumerate(zip(chunks, all_vectors)):
        points.append(
            PointStruct(
                id=idx,
                vector=vector,
                payload={
                    "chunk_id": chunk["chunk_id"],
                    "doc_id": chunk["doc_id"],
                    "text": chunk["text"],
                    **chunk["metadata"],
                },
            )
        )

    for i in tqdm(range(0, len(points), UPLOAD_BATCH), unit="batch"):
        client.upsert(
            collection_name=COLLECTION,
            points=points[i : i + UPLOAD_BATCH],
        )

    info = client.get_collection(COLLECTION)
    print(f"\nDone. Collection '{COLLECTION}' has {info.points_count:,} points.")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))

    parser = argparse.ArgumentParser(description="Build Qdrant index from social media posts")
    parser.add_argument("--strategy", choices=["post_level", "fixed_size"], default="post_level")
    parser.add_argument("--chunk-size", type=int, default=300)
    parser.add_argument("--overlap", type=int, default=50)
    args = parser.parse_args()

    build_index(
        strategy=args.strategy,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )
