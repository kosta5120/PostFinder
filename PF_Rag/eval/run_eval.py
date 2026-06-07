"""
Evaluation pipeline for the social media RAG system.

Runs the gold set, computes retrieval metrics (Hit@k), prints per-answer
classification, and runs two ablation experiments:
  1. Chunking strategy: post_level vs fixed_size (size=300, overlap=50)
  2. Top-k retrieval:   k=3 vs k=8

Usage:
    python eval/run_eval.py [--gold eval/gold_set.jsonl] [--k 5] [--ablation]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def load_gold(path: Path) -> list[dict]:
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def hit_at_k(retrieved_ids: list[str], must_cite: list[str]) -> bool:
    """True if at least one required chunk was retrieved."""
    if not must_cite:
        return True  # no ground-truth constraint → trivially satisfied
    return any(cid in retrieved_ids for cid in must_cite)


def precision_at_k(retrieved_ids: list[str], must_cite: list[str]) -> float:
    """Fraction of required chunks that appear in retrieved results."""
    if not must_cite:
        return 1.0
    found = sum(1 for cid in must_cite if cid in retrieved_ids)
    return found / len(must_cite)


# ──────────────────────────────────────────────
# Single-run evaluation
# ──────────────────────────────────────────────

def run_evaluation(
    gold: list[dict],
    k: int = 5,
    max_questions: int | None = None,
    verbose: bool = True,
) -> dict:
    """Run the RAG system over the gold set and return metrics."""
    from rag_system import answer

    items = gold[:max_questions] if max_questions else gold
    hits, precisions = [], []
    results = []

    for i, item in enumerate(items, 1):
        q = item["question"]
        must_cite = item.get("must_cite_chunk_ids", [])
        category = item.get("category", "unknown")

        if verbose:
            print(f"\n[{i}/{len(items)}] ({category}) {q}")

        try:
            out = answer(q, k=k)
        except Exception as exc:
            print(f"  ERROR: {exc}")
            results.append({"question": q, "error": str(exc)})
            continue

        retrieved_ids = [c["chunk_id"] for c in out["retrieved_chunks"]]
        h = hit_at_k(retrieved_ids, must_cite)
        p = precision_at_k(retrieved_ids, must_cite)
        hits.append(h)
        precisions.append(p)

        if verbose:
            print(f"  Hit@{k}: {h}  |  Precision@{k}: {p:.2f}")
            print(f"  Answer: {out['answer'][:200].replace(chr(10),' ')}…")
            print(f"  Sources cited: {out['sources']}")

        results.append({
            "question": q,
            "category": category,
            "must_cite": must_cite,
            "retrieved_ids": retrieved_ids,
            "hit": h,
            "precision": p,
            "answer": out["answer"],
            "sources_cited": out["sources"],
        })

    hit_rate = sum(hits) / len(hits) if hits else 0.0
    avg_precision = sum(precisions) / len(precisions) if precisions else 0.0

    print(f"\n{'='*60}")
    print(f"Hit@{k}:          {hit_rate:.3f}  ({sum(hits)}/{len(hits)})")
    print(f"Avg Precision@{k}: {avg_precision:.3f}")
    print(f"{'='*60}")

    return {
        "hit_rate": hit_rate,
        "avg_precision": avg_precision,
        "n": len(hits),
        "results": results,
    }


# ──────────────────────────────────────────────
# Ablation helpers — rebuild index then evaluate
# ──────────────────────────────────────────────

def _rebuild_and_eval(gold: list[dict], strategy: str, chunk_size: int, overlap: int, k: int) -> dict:
    """Rebuild the Qdrant index with given settings, then evaluate."""
    from build_index import build_index

    print(f"\n>>> Rebuilding index: strategy={strategy}, size={chunk_size}, overlap={overlap}")
    build_index(strategy=strategy, chunk_size=chunk_size, overlap=overlap)

    # Reset retriever singleton so it reconnects cleanly
    import retrieval
    retrieval._retriever = None

    return run_evaluation(gold, k=k, max_questions=20, verbose=False)


def run_ablation(gold: list[dict]) -> None:
    """Two ablation experiments reported as a table."""
    print("\n" + "="*70)
    print("ABLATION STUDY")
    print("="*70)

    experiments = [
        # (label, strategy, chunk_size, overlap, top_k)
        ("post_level | k=5",        "post_level", 300, 50, 5),
        ("fixed_size(300) | k=5",   "fixed_size",  300, 50, 5),
        ("post_level | k=3",        "post_level", 300, 50, 3),
        ("post_level | k=8",        "post_level", 300, 50, 8),
    ]

    rows = []
    for label, strategy, size, overlap, k in experiments:
        metrics = _rebuild_and_eval(gold, strategy, size, overlap, k)
        rows.append((label, metrics["hit_rate"], metrics["avg_precision"]))
        print(f"  {label:<30}  Hit@k={metrics['hit_rate']:.3f}  AvgPrec={metrics['avg_precision']:.3f}")

    print("\nAblation table:")
    print(f"{'Experiment':<32} {'Hit@k':>8} {'AvgPrec':>10} {'Notes'}")
    print("-" * 70)
    for label, hit, prec in rows:
        note = ""
        if "post_level" in label and "k=5" in label:
            note = "baseline"
        elif "fixed_size" in label:
            note = "finer granularity, more chunks"
        elif "k=3" in label:
            note = "fewer chunks, higher precision risk"
        elif "k=8" in label:
            note = "more context, potential noise"
        print(f"{label:<32} {hit:>8.3f} {prec:>10.3f}  {note}")


# ──────────────────────────────────────────────
# Manual answer classification (10 samples)
# ──────────────────────────────────────────────

LABELS = ["correct", "partially_correct", "incorrect", "unsupported/hallucinated"]


def manual_classify(results: list[dict], n: int = 10) -> None:
    """Print first n answers for manual inspection and classification."""
    print("\n" + "="*60)
    print(f"MANUAL ANSWER INSPECTION (first {n})")
    print("="*60)
    for i, r in enumerate(results[:n], 1):
        if "error" in r:
            continue
        print(f"\n[{i}] Q: {r['question']}")
        print(f"    Reference: {r.get('reference_answer','N/A')[:150]}")
        print(f"    System:    {r['answer'][:300].replace(chr(10),' ')}")
        print(f"    Hit: {r['hit']}  |  Sources cited: {r.get('sources_cited',[])}")
        print(f"    Classification options: {LABELS}")


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", default=str(ROOT / "eval" / "gold_set.jsonl"))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--ablation", action="store_true", help="Run ablation experiments")
    parser.add_argument("--max", type=int, default=None, help="Limit questions (for quick tests)")
    args = parser.parse_args()

    gold = load_gold(Path(args.gold))
    print(f"Loaded {len(gold)} gold questions from {args.gold}")

    if args.ablation:
        run_ablation(gold)
    else:
        metrics = run_evaluation(gold, k=args.k, max_questions=args.max)
        manual_classify(metrics["results"])

        out_path = ROOT / "eval" / "eval_results.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        print(f"\nResults saved to {out_path}")
