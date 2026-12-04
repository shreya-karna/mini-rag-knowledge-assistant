import numpy as np
from .models import Chunk, RetrievedChunk

class InMemoryVectorStore:
    def __init__(self):
        self.chunks: list[Chunk] = []
        self.vectors = None

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError('Each chunk needs one embedding.')
        if not chunks:
            return
        self.chunks.extend(chunks)
        self.vectors = vectors if self.vectors is None else np.vstack((self.vectors, vectors))

    def search(self, query: np.ndarray, top_k: int = 4) -> list[RetrievedChunk]:
        if top_k < 1:
            raise ValueError('top_k must be at least 1.')
        if self.vectors is None:
            return []
        scores = self.vectors @ np.asarray(query, dtype=np.float32).reshape(-1)
        order = np.argsort(scores)[::-1][:top_k]
        return [RetrievedChunk(self.chunks[int(i)], float(scores[i])) for i in order if scores[i] > 0]
