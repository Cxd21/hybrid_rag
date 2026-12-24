from fastapi import FastAPI

from backend.app.api.routes import router as api_router
from backend.app.core.config import settings

app = FastAPI(
    title="Hybrid RAG Financial Intelligence API",
    description="Hybrid retrieval (Dense + BM25 + RRF + Cross-Encoder) over annual financial reports.",
    version="0.1.0",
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