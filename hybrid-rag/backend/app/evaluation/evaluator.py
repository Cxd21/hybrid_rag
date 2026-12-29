import json
import time
from pathlib import Path
from typing import Any

from backend.app.generation.generator import DEFAULT_ABSTENTION_THRESHOLD, generate_answer
from backend.app.retrieval.bm25 import bm25_search
from backend.app.retrieval.dense import dense_search
from backend.app.retrieval.hybrid import hybrid_search
from backend.app.retrieval.reranker import hybrid_rerank_search

EVAL_QUESTIONS_PATH = Path("eval/eval_questions.json")
EVAL_RESULTS_PATH = Path("eval/results.json")
MODES = ["bm25", "dense", "hybrid", "hybrid_rerank"]


def load_eval_questions(path: Path = EVAL_QUESTIONS_PATH) -> list[dict[str, Any]]:
    """Load the labeled evaluation questions from JSON."""
    if not path.exists():
        raise FileNotFoundError(f"Evaluation file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def retrieve_by_mode(mode: str, query: str, top_k: int = 5, candidate_k: int = 20):
    """Dispatch a query to the selected retrieval pipeline."""
    if mode == "bm25":
        return bm25_search(query=query, top_k=top_k)
    if mode == "dense":
        return dense_search(query=query, top_k=top_k)
    if mode == "hybrid":
        return hybrid_search(query=query, top_k=top_k, candidate_k=candidate_k)
    if mode == "hybrid_rerank":
        return hybrid_rerank_search(query=query, top_k=top_k, candidate_k=candidate_k)
    raise ValueError(f"Unknown mode: {mode}")


def is_chunk_match(chunk, expected_file: str, expected_pages: list[int]) -> bool:
    """Check whether a retrieved chunk matches the expected source file and page."""
    file_matches = chunk.filename.lower() == expected_file.lower()
    if not expected_pages:
        return file_matches
    return file_matches and (chunk.page_number in expected_pages)


def evaluate_mode(
    mode: str,
    questions: list[dict[str, Any]],
    top_k: int = 5,
    candidate_k: int = 20,
    abstention_threshold: float = DEFAULT_ABSTENTION_THRESHOLD,
) -> dict[str, Any]:
    """Run all evaluation questions through a single retrieval mode and compute metrics."""
    hit_count = 0
    rr_sum = 0.0
    answerable_count = 0
    unanswerable_count = 0
    correct_abstentions = 0
    total_latency_ms = 0.0
    per_question: list[dict[str, Any]] = []

    for item in questions:
        query = item["question"]
        q_type = item.get("type", "answerable").lower()
        expected_file = item.get("expected_filename") or item.get("source_filename", "")

        raw_pages = item.get("expected_pages") or item.get("pdf_page") or []
        if isinstance(raw_pages, int):
            expected_pages = [raw_pages]
        else:
            expected_pages = list(raw_pages)

        start = time.perf_counter()
        chunks = retrieve_by_mode(mode, query, top_k=top_k, candidate_k=candidate_k)
        latency_ms = (time.perf_counter() - start) * 1000
        total_latency_ms += latency_ms

        top_score = chunks[0].score if chunks else None

        if q_type == "unanswerable":
            unanswerable_count += 1
            threshold = abstention_threshold if mode == "hybrid_rerank" else float("-inf")
            gen = generate_answer(query=query, chunks=chunks, abstention_threshold=threshold)
            if gen.abstained:
                correct_abstentions += 1
            per_question.append(
                {
                    "id": item.get("id"),
                    "type": q_type,
                    "abstained": gen.abstained,
                    "top_score": round(top_score, 4) if top_score is not None else None,
                    "latency_ms": round(latency_ms, 2),
                    "expected_filename": expected_sources[0]["filename"] if expected_sources else "",
                    "expected_pages": [s["page"] for s in expected_sources if "page" in s],
                }
            )
            continue

        expected_sources = item.get("expected_sources", [])
        # Build list of (filename, page) pairs to match against
        expected_pairs = [
            (s["filename"].lower(), s.get("page"))
            for s in expected_sources
        ]

        if q_type == "unanswerable":
            ...
            continue

        answerable_count += 1
        first_match_rank: int | None = None
        for rank, chunk in enumerate(chunks, start=1):
            if any(
                chunk.filename.lower() == fname and (page is None or chunk.page_number == page)
                for fname, page in expected_pairs
            ):
                first_match_rank = rank
                break

        if first_match_rank is not None:
            hit_count += 1
            rr_sum += 1.0 / first_match_rank

        per_question.append(
            {
                "id": item.get("id"),
                "type": q_type,
                "expected_filename": expected_file,
                "expected_pages": expected_pages,
                "first_match_rank": first_match_rank,
                "top_score": round(top_score, 4) if top_score is not None else None,
                "latency_ms": round(latency_ms, 2),
            }
        )

    hit_rate = (hit_count / answerable_count) if answerable_count else 0.0
    mrr = (rr_sum / answerable_count) if answerable_count else 0.0
    abstention_acc = (correct_abstentions / unanswerable_count) if unanswerable_count else 0.0
    avg_latency_ms = (total_latency_ms / len(questions)) if questions else 0.0

    return {
        "mode": mode,
        "top_k": top_k,
        "answerable_count": answerable_count,
        "hit_rate_at_k": round(hit_rate, 4),
        "mrr": round(mrr, 4),
        "unanswerable_count": unanswerable_count,
        "abstention_accuracy": round(abstention_acc, 4),
        "avg_latency_ms": round(avg_latency_ms, 2),
        "details": per_question,
    }


def run_benchmark(top_k: int = 5, candidate_k: int = 20) -> list[dict[str, Any]]:
    """Run all 4 retrieval modes, print a summary table, and save eval/results.json."""
    questions = load_eval_questions()
    print(f"Loaded {len(questions)} questions from {EVAL_QUESTIONS_PATH}\n")

    results: list[dict[str, Any]] = []
    for mode in MODES:
        print(f"Evaluating mode: {mode} ...")
        res = evaluate_mode(mode, questions, top_k=top_k, candidate_k=candidate_k)
        results.append(res)

    # Print comparison table
    print("\n" + "=" * 78)
    print(f"{'Mode':<15} | {'Hit@' + str(top_k):<8} | {'MRR':<8} | {'Abstain Acc':<12} | {'Avg Latency':<12}")
    print("-" * 78)
    for r in results:
        print(
            f"{r['mode']:<15} | "
            f"{r['hit_rate_at_k']:<8.3f} | "
            f"{r['mrr']:<8.3f} | "
            f"{r['abstention_accuracy']:<12.3f} | "
            f"{r['avg_latency_ms']:<8.1f} ms"
        )
    print("=" * 78)

    EVAL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVAL_RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved detailed results to {EVAL_RESULTS_PATH}")
    return results


if __name__ == "__main__":
    run_benchmark(top_k=5, candidate_k=20)