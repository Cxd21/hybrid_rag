import uuid
from functools import lru_cache
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from backend.app.core.config import settings
from backend.app.ingestion.schemas import DocumentChunk

QDRANT_LOCAL_PATH = Path("qdrant_storage")


def chunk_id_to_uuid(chunk_id: str) -> str:
    """Convert our string chunk_id into a deterministic UUID required by Qdrant."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    """Return a cached Qdrant client using local disk persistence."""
    QDRANT_LOCAL_PATH.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(QDRANT_LOCAL_PATH))


def ensure_collection(vector_size: int, collection_name: str | None = None) -> None:
    """Create the Qdrant collection if it does not already exist."""
    client = get_qdrant_client()
    name = collection_name or settings.qdrant_collection

    if not client.collection_exists(collection_name=name):
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE,
            ),
        )


def upsert_chunks(
    chunks: list[DocumentChunk],
    vectors: list[list[float]],
    collection_name: str | None = None,
    batch_size: int = 100,
) -> int:
    """Insert or update chunk vectors and metadata payloads in Qdrant."""
    if len(chunks) != len(vectors):
        raise ValueError("chunks and vectors must have the same length")
    if not chunks:
        return 0

    name = collection_name or settings.qdrant_collection
    ensure_collection(vector_size=len(vectors[0]), collection_name=name)
    client = get_qdrant_client()

    points = [
        PointStruct(
            id=chunk_id_to_uuid(chunk.chunk_id),
            vector=vector,
            payload={
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "filename": chunk.filename,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
            },
        )
        for chunk, vector in zip(chunks, vectors)
    ]

    for i in range(0, len(points), batch_size):
        client.upsert(
            collection_name=name,
            points=points[i : i + batch_size],
        )

    return len(points)