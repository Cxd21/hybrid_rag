from functools import lru_cache
from sentence_transformers import SentenceTransformer

from backend.app.core.config import settings


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load the SentenceTransformer model once and cache it in memory."""
    return SentenceTransformer(settings.embedding_model)


def embed_texts(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """Convert a batch of document chunk strings into normalized dense vectors."""
    if not texts:
        return []
    model = get_embedding_model()
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.tolist()


def embed_query(query: str) -> list[float]:
    """Convert a single user query into a normalized dense vector."""
    # BGE models perform best when short retrieval queries use this instruction prefix
    if "bge" in settings.embedding_model.lower():
        query = f"Represent this sentence for searching relevant passages: {query}"
    model = get_embedding_model()
    vector = model.encode(query, normalize_embeddings=True)
    return vector.tolist()