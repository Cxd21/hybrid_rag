from functools import lru_cache
from sentence_transformers import CrossEncoder

from backend.app.core.config import settings
from backend.app.retrieval.dense import RetrievedChunk
from backend.app.retrieval.hybrid import DEFAULT_RRF_K, hybrid_search


@lru_cache(maxsize=1)
def get_reranker_model() -> CrossEncoder:
    """Load the Cross-Encoder model once and cache it in memory."""
    return CrossEncoder(settings.reranker_model)


def rerank(
    query: str,
    candidates: list[RetrievedChunk],
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """Re-score and reorder candidate chunks using a Cross-Encoder."""
    if not query.strip() or not candidates:
        return []

    model = get_reranker_model()
    pairs = [(query, c.text) for c in candidates]
    scores = model.predict(pairs)

    scored = sorted(
        zip(candidates, scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )[:top_k]

    reranked: list[RetrievedChunk] = []
    for new_rank, (chunk, score) in enumerate(scored, start=1):
        reranked.append(
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                filename=chunk.filename,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                score=float(score),
                rank=new_rank,
            )
        )
    return reranked


def hybrid_rerank_search(
    query: str,
    top_k: int = 5,
    candidate_k: int = 20,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[RetrievedChunk]:
    """Full retrieval funnel: Dense + BM25 -> RRF (top candidate_k) -> Cross-Encoder (top_k)."""
    candidates = hybrid_search(
        query=query,
        top_k=candidate_k,
        candidate_k=candidate_k,
        rrf_k=rrf_k,
    )
    return rerank(query=query, candidates=candidates, top_k=top_k)