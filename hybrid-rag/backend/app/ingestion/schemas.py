from datetime import datetime, timezone
from pydantic import BaseModel, Field


class ExtractedPage(BaseModel):
    """A single cleaned page extracted from a document."""
    page_number: int = Field(..., ge=1, description="1-indexed PDF page number")
    text: str = Field(..., description="Cleaned text content of the page")
    char_count: int = Field(..., ge=0, description="Number of characters after cleaning")


class ParsedDocument(BaseModel):
    """A complete parsed document with page-level metadata."""
    document_id: str = Field(..., description="unique identifier for the document")
    filename: str = Field(..., description="Original filename")
    file_type: str = Field(..., description="File extension without dot")
    total_pages: int = Field(..., ge=1, description="Total number of pages in the document")
    pages: list[ExtractedPage] = Field(default_factory=list)
    parsed_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp when parsing completed",
    )