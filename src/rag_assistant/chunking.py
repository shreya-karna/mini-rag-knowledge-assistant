"""Split documents into overlapping pieces for retrieval."""

from .models import Chunk, Document


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 180,
    overlap: int = 30,
) -> list[Chunk]:
    """Split each document by words and keep its source metadata.

    The overlap helps avoid losing context when an important sentence
    falls across the boundary between two chunks.
    """
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError('Require chunk_size > overlap >= 0.')

    chunks = []
    for document in documents:
        words = document.text.split()
        start = 0

        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk_text = ' '.join(words[start:end]).strip()

            if chunk_text:
                chunks.append(
                    Chunk(
                        text=chunk_text,
                        source=document.source,
                        page=document.page,
                        chunk_id=len(chunks),
                    )
                )

            if end == len(words):
                break
            start = end - overlap

    return chunks