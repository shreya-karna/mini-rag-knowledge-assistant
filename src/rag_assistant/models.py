"""Small data classes shared by the document and retrieval steps."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    """Text extracted from one uploaded file or one PDF page."""

    text: str
    source: str
    page: int | None = None


@dataclass(frozen=True)
class Chunk:
    """A piece of a document that can be embedded and searched."""

    text: str
    source: str
    page: int | None = None
    chunk_id: int = 0


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk together with its similarity score for a query."""

    chunk: Chunk
    score: float