import re
from rank_bm25 import BM25Okapi

from backend.app.core.config import settings
from backend.app.retrieval.dense import RetrievedChunk
from backend.app.retrieval.vector_store import get_qdrant_client

# Matches words, numbers (including decimals/commas), and ticker-like tokens
_TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9]+(?:[.,-][a-zA-Z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase and split text into tokens while keeping financial numbers intact."""
    return _TOKEN_PATTERN.findall(text.lower())


class BM25Index:
    """In-memory Okapi BM25 index synced directly with Qdrant payloads."""

    def __init__(self, collection_name: str | None = None):
        self.collection_name = collection_name or settings.qdrant_collection
        self.chunks: list[dict] = []
        self.bm25: BM25Okapi | None = None
        self.build_from_qdrant()

    def build_from_qdrant(self) -> int:
        """Scroll all stored chunks from Qdrant and build the BM25 index."""
        client = get_qdrant_client()
        chunks: list[dict] = []
        offset = None

        while True:
            points, next_offset = client.scroll(
                collection_name=self.collection_name,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                chunks.append(
                    {
                        "chunk_id": payload.get("chunk_id", str(point.id)),
                        "document_id": payload.get("document_id", ""),
                        "filename": payload.get("filename", ""),
                        "page_number": payload.get("page_number", 0),
                        "chunk_index": payload.get("chunk_index", 0),
                        "text": payload.get("text", ""),
                    }
                )
            if next_offset is None:
                break
            offset = next_offset

        self.chunks = chunks
        tokenized_corpus = [tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None
        return len(self.chunks)

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Return the top_k chunks ranked by BM25 score."""
        if not query.strip() or not self.bm25 or not self.chunks:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)
        # Sort indices by descending score and keep only top_k
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )[:top_k]

        results: list[RetrievedChunk] = []
        for rank, idx in enumerate(ranked_indices, start=1):
            c = self.chunks[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=c["chunk_id"],
                    document_id=c["document_id"],
                    filename=c["filename"],
                    page_number=c["page_number"],
                    chunk_index=c["chunk_index"],
                    text=c["text"],
                    score=float(scores[idx]),
                    rank=rank,
                )
            )
        return results


_bm25_index: BM25Index | None = None


def get_bm25_index(collection_name: str | None = None) -> BM25Index:
    """Lazy-load and cache the BM25Index instance in memory."""
    global _bm25_index
    if _bm25_index is None:
        _bm25_index = BM25Index(collection_name=collection_name)
    return _bm25_index


def bm25_search(
    query: str,
    top_k: int = 5,
    collection_name: str | None = None,
) -> list[RetrievedChunk]:
    """Convenience function matching dense_search()'s exact signature and output."""
    index = get_bm25_index(collection_name=collection_name)
    return index.search(query=query, top_k=top_k)