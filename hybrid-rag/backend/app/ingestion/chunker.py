from backend.app.ingestion.schemas import DocumentChunk, ParsedDocument

DEFAULT_CHUNK_SIZE = 1500     # ~350-400 tokens
DEFAULT_CHUNK_OVERLAP = 200   # ~13% overlap


def make_chunk_id(document_id: str, page_number: int, chunk_index: int) -> str:
    """Create a deterministic chunk ID shared by both Qdrant and BM25."""
    return f"{document_id}_p{page_number}_c{chunk_index}"


def split_text_with_overlap(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping windows, preferring natural paragraph/sentence breaks."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    text = text.strip()
    if not text:
        return []

    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        # If we aren't at the end of the text, try to break cleanly at a separator
        if end < text_len:
            for sep in ("\n\n", "\n", ". ", " "):
                split_pos = text.rfind(sep, start, end)
                # Only use the separator if it keeps at least half the chunk
                if split_pos != -1 and split_pos > start + (chunk_size // 2):
                    end = split_pos + len(sep)
                    break

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break

        # Step back by chunk_overlap so the next chunk shares trailing context
        start = max(end - chunk_overlap, start + 1)

    return chunks


def chunk_document(
    document: ParsedDocument,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """Chunk every non-empty page of a ParsedDocument and attach provenance metadata."""
    all_chunks: list[DocumentChunk] = []
    chunk_index = 0

    for page in document.pages:
        if not page.text.strip():
            continue  # Skip blank or image-only pages

        raw_chunks = split_text_with_overlap(
            page.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        for chunk_text in raw_chunks:
            chunk_id = make_chunk_id(document.document_id, page.page_number, chunk_index)
            all_chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    document_id=document.document_id,
                    filename=document.filename,
                    page_number=page.page_number,
                    chunk_index=chunk_index,
                    text=chunk_text,
                    char_count=len(chunk_text),
                )
            )
            chunk_index += 1

    return all_chunks