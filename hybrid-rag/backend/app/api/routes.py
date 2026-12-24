import shutil
import tempfile
import time
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.app.api.schemas import (
    DocumentUploadResponse,
    QueryRequest,
    QueryResponse,
    RetrievedChunkResponse,
)
from backend.app.core.config import settings
from backend.app.generation.generator import generate_answer
from backend.app.ingestion.chunker import chunk_document
from backend.app.ingestion.parser import ALLOWED_EXTENSIONS, parse_document
from backend.app.retrieval.bm25 import bm25_search, get_bm25_index
from backend.app.retrieval.dense import dense_search
from backend.app.retrieval.embedder import embed_texts
from backend.app.retrieval.hybrid import hybrid_search
from backend.app.retrieval.reranker import hybrid_rerank_search
from backend.app.retrieval.vector_store import upsert_chunks

router = APIRouter()


@router.post("/documents", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload a PDF or TXT file, index it into Qdrant, and refresh the BM25 index."""
    filename = file.filename or "uploaded_file"
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    # Save the upload to a temporary file preserving its original extension
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = Path(tmp.name)

        parsed = parse_document(tmp_path)
        # Keep the user's real filename instead of the random temp filename
        parsed.filename = filename

        chunks = chunk_document(parsed)
        if not chunks:
            raise HTTPException(
                status_code=400,
                detail=f"No readable text could be extracted from '{filename}'.",
            )

        texts = [c.text for c in chunks]
        vectors = embed_texts(texts)
        upsert_chunks(chunks, vectors)

        # Keep the in-memory BM25 index synced with the newly upserted Qdrant chunks
        get_bm25_index().build_from_qdrant()

        return DocumentUploadResponse(
            document_id=parsed.document_id,
            filename=parsed.filename,
            total_pages=parsed.total_pages,
            total_chunks=len(chunks),
            collection=settings.qdrant_collection,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        if tmp_path and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@router.post("/query", response_model=QueryResponse)
def query_documents(payload: QueryRequest):
    """Run the selected retrieval pipeline and return a grounded, cited answer."""
    total_start = time.perf_counter()

    try:
        # 1. Retrieve chunks based on requested mode
        retrieval_start = time.perf_counter()
        if payload.mode == "dense":
            chunks = dense_search(query=payload.query, top_k=payload.top_k)
        elif payload.mode == "bm25":
            chunks = bm25_search(query=payload.query, top_k=payload.top_k)
        elif payload.mode == "hybrid":
            chunks = hybrid_search(
                query=payload.query,
                top_k=payload.top_k,
                candidate_k=payload.candidate_k,
            )
        else:  # "hybrid_rerank"
            chunks = hybrid_rerank_search(
                query=payload.query,
                top_k=payload.top_k,
                candidate_k=payload.candidate_k,
            )
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000

        # 2. Generate grounded answer with verifiable citations & abstention
        # Only enforce Cross-Encoder logit abstention threshold on hybrid_rerank mode
        threshold = (
            payload.abstention_threshold if payload.mode == "hybrid_rerank" else float("-inf")
        )
        gen_result = generate_answer(
            query=payload.query,
            chunks=chunks,
            abstention_threshold=threshold,
        )

        total_ms = (time.perf_counter() - total_start) * 1000

        return QueryResponse(
            query=payload.query,
            mode=payload.mode,
            answer=gen_result.answer,
            abstained=gen_result.abstained,
            used_llm=gen_result.used_llm,
            citations=gen_result.citations,
            retrieved_chunks=[
                RetrievedChunkResponse(
                    chunk_id=c.chunk_id,
                    filename=c.filename,
                    page_number=c.page_number,
                    score=round(c.score, 4),
                    rank=c.rank,
                    text_preview=c.text.replace("\n", " ")[:220],
                )
                for c in chunks
            ],
            retrieval_ms=round(retrieval_ms, 2),
            total_ms=round(total_ms, 2),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc