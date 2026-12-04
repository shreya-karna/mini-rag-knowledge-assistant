"""Create sentence embeddings with a lazily loaded model."""

import numpy as np


class SentenceTransformerEmbedder:
    """Small wrapper so the model is loaded only when embeddings are needed."""

    def __init__(
        self,
        model_name: str = 'sentence-transformers/all-MiniLM-L6-v2',
    ):
        self.model_name = model_name
        self._model = None

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return normalized vectors, one for each input text."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)

        vectors = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(vectors, dtype=np.float32)