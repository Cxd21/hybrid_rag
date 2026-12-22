from backend.app.retrieval.bm25 import bm25_search
from backend.app.retrieval.dense import RetrievedChunk, dense_search

DEFAULT_RRF_K = 60


def rrf_fuse(
    ranked_lists: list[list[RetrievedChunk]],
    rrf_k: int = DEFAULT_RRF_K,
    top_k: int = 20,
) -> list[RetrievedChunk]:
    """Merge multiple ranked retrieval lists using Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    chunk_map: dict[str, RetrievedChunk] = {}

    for results in ranked_lists:
        for rank, chunk in enumerate(results, start=1):
            cid = chunk.chunk_id
            # Accumulate 1 / (k + rank) for every list where this chunk appears
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            # Keep the first seen chunk object (metadata + text are identical across lists)
            if cid not in chunk_map:
                chunk_map[cid] = chunk

    sorted_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)[:top_k]

    fused: list[RetrievedChunk] = []
    for new_rank, cid in enumerate(sorted_ids, start=1):
        c = chunk_map[cid]
        fused.append(
            RetrievedChunk(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                filename=c.filename,
                page_number=c.page_number,
                chunk_index=c.chunk_index,
                text=c.text,
                score=float(scores[cid]),
                rank=new_rank,
            )
        )
    return fused


def hybrid_search(
    query: str,
    top_k: int = 5,
    candidate_k: int = 20,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[RetrievedChunk]:
    """Run dense and BM25 retrieval and fuse their results with RRF."""
    dense_hits = dense_search(query=query, top_k=candidate_k)
    bm25_hits = bm25_search(query=query, top_k=candidate_k)
    return rrf_fuse(
        ranked_lists=[dense_hits, bm25_hits],
        rrf_k=rrf_k,
        top_k=top_k,
    )