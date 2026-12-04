from .models import Chunk, Document


def chunk_documents(documents: list[Document], chunk_size: int = 180, overlap: int = 30) -> list[Chunk]:
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError('Require chunk_size > overlap >= 0.')
    result = []
    for doc in documents:
        words = doc.text.split()
        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            text = ' '.join(words[start:end]).strip()
            if text:
                result.append(Chunk(text, doc.source, doc.page, len(result)))
            if end == len(words):
                break
            start = end - overlap
    return result
