from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.app.api.routes import router as api_router
from backend.app.core.config import settings
from backend.app.retrieval.bm25 import get_bm25_index
from backend.app.retrieval.embedder import get_embedding_model
from backend.app.retrieval.reranker import get_reranker_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pre-load models and BM25 index once at startup
    get_embedding_model()
    get_bm25_index()
    get_reranker_model()
    yield


app = FastAPI(
    title="Hybrid RAG Financial Intelligence API",
    description="Hybrid retrieval (Dense + BM25 + RRF + Cross-Encoder) over annual financial reports.",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(api_router)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "environment": settings.app_env,
        "qdrant_collection": settings.qdrant_collection,
        "embedding_model": settings.embedding_model,
    }