"""A minimal in-memory store for normalized embedding vectors."""

import numpy as np

from .models import Chunk, RetrievedChunk


class InMemoryVectorStore:
    """Keep chunks and vectors in matching order for simple cosine search."""

    def __init__(self):
        self.chunks: list[Chunk] = []
        self.vectors: np.ndarray | None = None

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError('Each chunk needs one embedding.')
        if not chunks:
            return

        vectors = np.asarray(vectors, dtype=np.float32)
        if self.vectors is not None and vectors.shape[1] != self.vectors.shape[1]:
            raise ValueError('New embeddings must have the same dimensions as stored embeddings.')

        self.chunks.extend(chunks)
        if self.vectors is None:
            self.vectors = vectors
        else:
            self.vectors = np.vstack((self.vectors, vectors))

    def search(self, query: np.ndarray, top_k: int = 4) -> list[RetrievedChunk]:
        if top_k < 1:
            raise ValueError('top_k must be at least 1.')
        if self.vectors is None:
            return []

        query_vector = np.asarray(query, dtype=np.float32).reshape(-1)
        if query_vector.shape[0] != self.vectors.shape[1]:
            raise ValueError('Query embedding has a different size from the stored embeddings.')

        # Both the stored vectors and query are normalized, so their dot
        # product is cosine similarity.
        scores = self.vectors @ query_vector
        ranked_indexes = np.argsort(scores)[::-1][:top_k]

        return [
            RetrievedChunk(self.chunks[int(index)], float(scores[index]))
            for index in ranked_indexes
            if scores[index] > 0
        ]