import hashlib
import re
from pathlib import Path

import pymupdf # PyMuPDF

from backend.app.ingestion.schemas import ExtractedPage, ParsedDocument

ALLOWED_EXTENSIONS = {".pdf", ".txt"}
MAX_FILE_SIZE_MB = 50


def generate_document_id(file_path: Path) -> str:
    """Create a stable, deterministic ID from the file's content hash."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()[:16]


def validate_file(file_path: Path) -> None:
    """Verify the file exists, has an allowed extension, and is within size limits."""
    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    if file_path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{file_path.suffix}'. Allowed: {ALLOWED_EXTENSIONS}"
        )

    size_mb = file_path.stat().st_size / (1024 * 1024)
    if size_mb == 0:
        raise ValueError(f"File is empty: {file_path.name}")
    if size_mb > MAX_FILE_SIZE_MB:
        raise ValueError(
            f"File '{file_path.name}' is {size_mb:.1f}MB (limit: {MAX_FILE_SIZE_MB}MB)"
        )


def clean_text(raw_text: str) -> str:
    """Normalize whitespace and strip stray null bytes from extracted PDF text."""
    text = raw_text.replace("\x00", "")
    # Collapse 3+ consecutive newlines down to 2 (preserve paragraph breaks)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Collapse repeated spaces/tabs on the same line
    text = re.sub(r"[ \t]+", " ", text)
    # Strip trailing spaces on each line
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(lines).strip()


def parse_pdf(file_path: Path) -> list[ExtractedPage]:
    """Extract and clean text page-by-page from a PDF using PyMuPDF."""
    pages: list[ExtractedPage] = []
    with pymupdf.open(file_path) as doc:
        for index, page in enumerate(doc):
            raw_text = page.get_text("text")
            cleaned = clean_text(raw_text)
            pages.append(
                ExtractedPage(
                    page_number=index + 1,  # 1-indexed PDF page number
                    text=cleaned,
                    char_count=len(cleaned),
                )
            )
    return pages


def parse_txt(file_path: Path) -> list[ExtractedPage]:
    """Read a plain UTF-8 text file as a single page."""
    raw_text = file_path.read_text(encoding="utf-8", errors="replace")
    cleaned = clean_text(raw_text)
    return [
        ExtractedPage(
            page_number=1,
            text=cleaned,
            char_count=len(cleaned),
        )
    ]


def parse_document(file_path: str | Path) -> ParsedDocument:
    """Validate, extract, clean, and return a ParsedDocument with metadata."""
    path = Path(file_path)
    validate_file(path)

    ext = path.suffix.lower()
    if ext == ".pdf":
        pages = parse_pdf(path)
    elif ext == ".txt":
        pages = parse_txt(path)
    else:
        raise ValueError(f"Unsupported extension: {ext}")

    return ParsedDocument(
        document_id=generate_document_id(path),
        filename=path.name,
        file_type=ext.lstrip("."),
        total_pages=len(pages),
        pages=pages,
    )