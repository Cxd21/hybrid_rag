from pydantic import BaseModel

from backend.app.core.config import settings
from backend.app.retrieval.embedder import embed_query
from backend.app.retrieval.vector_store import get_qdrant_client


class RetrievedChunk(BaseModel):
    """A single retrieved chunk returned by dense (or later BM25/hybrid) search."""
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    score: float
    rank: int


def dense_search(
    query: str,
    top_k: int = 5,
    collection_name: str | None = None,
) -> list[RetrievedChunk]:
    """Embed a query and return the top_k most similar chunks from Qdrant."""
    if not query.strip():
        return []

    query_vector = embed_query(query)
    client = get_qdrant_client()
    name = collection_name or settings.qdrant_collection

    response = client.query_points(
        collection_name=name,
        query=query_vector,
        limit=top_k,
        with_payload=True,
    )

    results: list[RetrievedChunk] = []
    for rank, point in enumerate(response.points, start=1):
        payload = point.payload or {}
        results.append(
            RetrievedChunk(
                chunk_id=payload.get("chunk_id", str(point.id)),
                document_id=payload.get("document_id", ""),
                filename=payload.get("filename", ""),
                page_number=payload.get("page_number", 0),
                chunk_index=payload.get("chunk_index", 0),
                text=payload.get("text", ""),
                score=float(point.score),
                rank=rank,
            )
        )

    return results