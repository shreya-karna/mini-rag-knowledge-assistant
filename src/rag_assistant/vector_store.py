"""A minimal in-memory store for normalized embedding vectors."""

import numpy as np

from .models import Chunk, RetrievedChunk


class InMemoryVectorStore:
    """Keep chunks and vectors in matching order for cosine search."""

    def __init__(self):
        self.chunks: list[Chunk] = []
        self.vectors: np.ndarray | None = None

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        """Return row-normalized vectors without modifying the caller's array."""
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return np.divide(
            vectors,
            norms,
            out=np.zeros_like(vectors, dtype=np.float32),
            where=norms > 0,
        )

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError('Each chunk needs one embedding.')
        if not chunks:
            return

        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] == 0:
            raise ValueError('Embeddings must be a 2D array with at least one dimension.')
        if not np.isfinite(vectors).all():
            raise ValueError('Embeddings must contain only finite values.')
        if self.vectors is not None and vectors.shape[1] != self.vectors.shape[1]:
            raise ValueError('New embeddings must have the same dimensions as stored embeddings.')

        normalized = self._normalize(vectors)
        self.chunks.extend(chunks)
        if self.vectors is None:
            self.vectors = normalized
        else:
            self.vectors = np.vstack((self.vectors, normalized))

    def search(self, query: np.ndarray, top_k: int = 4) -> list[RetrievedChunk]:
        if top_k < 1:
            raise ValueError('top_k must be at least 1.')
        if self.vectors is None:
            return []

        query_vector = np.asarray(query, dtype=np.float32).reshape(-1)
        if query_vector.shape[0] != self.vectors.shape[1]:
            raise ValueError('Query embedding has a different size from the stored embeddings.')
        if not np.isfinite(query_vector).all():
            raise ValueError('Query embedding must contain only finite values.')

        norm = float(np.linalg.norm(query_vector))
        if norm == 0:
            return []

        # Normalize here as well, so callers do not need to know how the
        # vectors were produced before using cosine similarity.
        query_vector = query_vector / norm
        scores = self.vectors @ query_vector
        ranked_indexes = np.argsort(scores)[::-1][:top_k]

        return [
            RetrievedChunk(self.chunks[int(index)], float(scores[index]))
            for index in ranked_indexes
            if scores[index] > 0
        ]
