"""
Document loading, text cleaning, and chunking utilities.
"""
import json
import re
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

MIN_TEXT_LEN = 10  # skip posts shorter than this


def _clean_text(text: str) -> str:
    """Collapse whitespace, strip nulls; preserve emojis and non-ASCII."""
    if not text:
        return ""
    text = text.replace("\x00", "")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ──────────────────────────────────────────────
# Document loaders
# ──────────────────────────────────────────────

def load_facebook_posts(path: Path | None = None) -> list[dict]:
    path = path or RAW_DIR / "admin.FacebookPosts.json"
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    docs = []
    for item in raw:
        upper = _clean_text(item.get("UpperPost") or "")
        lower = _clean_text(item.get("DownPost") or "")
        text = (upper + "\n" + lower).strip()
        if len(text) < MIN_TEXT_LEN:
            continue
        docs.append({
            "doc_id": f"fb_{item['_id']}",
            "text": text,
            "metadata": {
                "source": "Facebook",
                "platform": "facebook",
                "post_id": item.get("FacebookId", ""),
                "user": item.get("UserName", ""),
                "username": item.get("UserUsername", ""),
                "date": (item.get("CreatedDate") or {}).get("$date", ""),
                "likes": item.get("Likes", 0) or 0,
                "comments": item.get("CommentsCount", 0) or 0,
                "location": item.get("LocationName", ""),
                "picture_url": item.get("Picture", ""),
            },
        })
    return docs


def load_twitter_posts(path: Path | None = None) -> list[dict]:
    path = path or RAW_DIR / "admin.TwitterPosts.json"
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    docs = []
    for item in raw:
        text = _clean_text(item.get("Text") or "")
        if len(text) < MIN_TEXT_LEN:
            continue
        docs.append({
            "doc_id": f"tw_{item['_id']}",
            "text": text,
            "metadata": {
                "source": "Twitter",
                "platform": "twitter",
                "post_id": item.get("TwitterId", ""),
                "user": item.get("Name", ""),
                "username": item.get("ScreenName", ""),
                "date": (item.get("CreatedDate") or {}).get("$date", ""),
                "likes": item.get("LikesCount", 0) or 0,
                "retweets": item.get("RetweetCount", 0) or 0,
                "followers": item.get("FollowersCount", 0) or 0,
                "post_type": item.get("Type", ""),
            },
        })
    return docs


def load_instagram_posts(path: Path | None = None) -> list[dict]:
    path = path or RAW_DIR / "admin.InstagramPosts.json"
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    docs = []
    for item in raw:
        text_parts = [
            _clean_text(item.get("Text") or ""),
            _clean_text(item.get("InstagramPostTags") or ""),
        ]
        text = "\n".join(p for p in text_parts if p)
        if len(text) < MIN_TEXT_LEN:
            continue
        docs.append({
            "doc_id": f"ig_{item['_id']}",
            "text": text,
            "metadata": {
                "source": "Instagram",
                "platform": "instagram",
                "post_id": item.get("InstagramId", ""),
                "user": item.get("InstagramName", ""),
                "username": item.get("InstagramUserName", ""),
                "date": (item.get("CreatedDate") or {}).get("$date", ""),
                "likes": item.get("LikesCount", 0) or 0,
                "comments": item.get("CommentsCount", 0) or 0,
                "location": item.get("LocationName", ""),
                "link": item.get("Link", ""),
            },
        })
    return docs


def load_all_documents() -> list[dict]:
    docs = []
    docs.extend(load_facebook_posts())
    docs.extend(load_twitter_posts())
    docs.extend(load_instagram_posts())
    return docs


# ──────────────────────────────────────────────
# Chunking strategies
# ──────────────────────────────────────────────

def chunk_post_level(doc: dict) -> list[dict]:
    """Strategy 1: one chunk per post.

    Natural boundary for social media — each post is already a self-contained
    unit of meaning with its own author, date, and engagement metadata.
    """
    return [{
        "chunk_id": f"{doc['doc_id']}_chunk_0",
        "doc_id": doc["doc_id"],
        "text": doc["text"],
        "metadata": doc["metadata"],
    }]


def chunk_fixed_size(doc: dict, size: int = 300, overlap: int = 50) -> list[dict]:
    """Strategy 2: fixed-size character window with overlap.

    Useful for longer posts where a single chunk would provide too much noise
    or where finer granularity improves precision.  Short posts that already
    fit within `size` produce a single chunk identical to post-level strategy.
    """
    text = doc["text"]
    if len(text) <= size:
        return [{
            "chunk_id": f"{doc['doc_id']}_chunk_0",
            "doc_id": doc["doc_id"],
            "text": text,
            "metadata": doc["metadata"],
        }]
    chunks = []
    start, idx = 0, 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append({
            "chunk_id": f"{doc['doc_id']}_chunk_{idx}",
            "doc_id": doc["doc_id"],
            "text": text[start:end],
            "metadata": doc["metadata"],
        })
        idx += 1
        start += size - overlap
    return chunks


def apply_chunking(
    docs: list[dict],
    strategy: str = "post_level",
    **kwargs,
) -> list[dict]:
    """Apply a named chunking strategy to all documents."""
    chunks = []
    for doc in docs:
        if strategy == "post_level":
            chunks.extend(chunk_post_level(doc))
        elif strategy == "fixed_size":
            chunks.extend(chunk_fixed_size(doc, **kwargs))
        else:
            raise ValueError(f"Unknown chunking strategy: {strategy!r}")
    return chunks


# ──────────────────────────────────────────────
# Persistence helpers
# ──────────────────────────────────────────────

def save_chunks(chunks: list[dict], filename: str = "chunks.jsonl") -> Path:
    out = PROCESSED_DIR / filename
    with open(out, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    return out


def load_chunks(filename: str = "chunks.jsonl") -> list[dict]:
    path = PROCESSED_DIR / filename
    chunks = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks
