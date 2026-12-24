import os
from pydantic import BaseModel, Field
from openai import OpenAI

from backend.app.core.config import settings
from backend.app.retrieval.dense import RetrievedChunk

# Minimum Cross-Encoder logit score required to attempt answering
DEFAULT_ABSTENTION_THRESHOLD = -2.0

SYSTEM_PROMPT = """You are a precise financial analysis assistant.
Answer the user's question using ONLY the provided context chunks.
Rules:
1. Do NOT use outside knowledge, assumptions, or extrapolations.
2. If the provided context does not contain enough evidence to answer the question, reply EXACTLY with:
"Not enough evidence found in the uploaded documents."
3. Cite your claims inline using the exact chunk IDs provided in brackets, e.g., [chunk_id].
4. Be concise and preserve exact financial figures, units, and fiscal years from the source text."""


class Citation(BaseModel):
    """Verified citation mapped strictly from stored chunk metadata."""
    chunk_id: str
    filename: str
    page_number: int
    score: float


class GeneratedAnswer(BaseModel):
    """Structured response returned by the generation stage."""
    query: str
    answer: str
    abstained: bool
    citations: list[Citation] = Field(default_factory=list)
    used_llm: bool = False


def build_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit metadata tags for the LLM."""
    blocks = []
    for c in chunks:
        blocks.append(
            f"[chunk_id: {c.chunk_id} | file: {c.filename} | page: {c.page_number}]\n"
            f"{c.text}"
        )
    return "\n\n---\n\n".join(blocks)


def _has_real_api_key(api_key: str) -> bool:
    """Return True if an API key is set and isn't the default placeholder."""
    key = (api_key or "").strip()
    return bool(key) and key != "your_openai_api_key_here"


def generate_answer(
    query: str,
    chunks: list[RetrievedChunk],
    abstention_threshold: float = DEFAULT_ABSTENTION_THRESHOLD,
) -> GeneratedAnswer:
    """Generate a grounded, cited answer from reranked chunks with strict abstention."""
    # 1. Abstention gate: empty retrieval or weak top Cross-Encoder score
    if not chunks or chunks[0].score < abstention_threshold:
        return GeneratedAnswer(
            query=query,
            answer="Not enough evidence found in the uploaded documents.",
            abstained=True,
            citations=[],
            used_llm=False,
        )

    # 2. Build verified citations strictly from stored chunk metadata
    citations = [
        Citation(
            chunk_id=c.chunk_id,
            filename=c.filename,
            page_number=c.page_number,
            score=round(c.score, 4),
        )
        for c in chunks
    ]

    # 3. Check for API key (supports OpenAI, Groq, OpenRouter, or local Ollama via OPENAI_BASE_URL)
    api_key = settings.openai_api_key
    base_url = os.getenv("OPENAI_BASE_URL") or None

    if not _has_real_api_key(api_key):
        # Clean fallback when no API key is configured yet so you can still test the pipeline
        top_preview = chunks[0].text.replace("\n", " ")[:240]
        return GeneratedAnswer(
            query=query,
            answer=(
                f"[No LLM API key configured — dry-run mode]\n"
                f"Evidence found (top chunk [{chunks[0].chunk_id}], p.{chunks[0].page_number}, "
                f"score={chunks[0].score:+.3f}):\n{top_preview}..."
            ),
            abstained=False,
            citations=citations,
            used_llm=False,
        )

    # 4. Call the LLM with strict grounding prompt
    client = OpenAI(api_key=api_key, base_url=base_url)
    context = build_context(chunks)
    user_prompt = f"Context:\n{context}\n\nQuestion: {query}"

    response = client.chat.completions.create(
        model=settings.llm_model,
        temperature=0.0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )

    answer_text = (response.choices[0].message.content or "").strip()
    abstained = "not enough evidence found in the uploaded documents" in answer_text.lower()

    return GeneratedAnswer(
        query=query,
        answer=answer_text,
        abstained=abstained,
        citations=[] if abstained else citations,
        used_llm=True,
    )