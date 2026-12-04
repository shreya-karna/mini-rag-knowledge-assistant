from dataclasses import dataclass

@dataclass(frozen=True)
class Document:
    text: str
    source: str
    page: int | None = None

@dataclass(frozen=True)
class Chunk:
    text: str
    source: str
    page: int | None = None
    chunk_id: int = 0

@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float
