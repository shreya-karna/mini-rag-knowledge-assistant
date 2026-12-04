"""Turn a question into a ranked list of document chunks."""

from .embeddings import SentenceTransformerEmbedder
from .models import RetrievedChunk
from .vector_store import InMemoryVectorStore


class Retriever:
    def __init__(
        self,
        embedder: SentenceTransformerEmbedder,
        store: InMemoryVectorStore,
    ):
        self.embedder = embedder
        self.store = store

    def retrieve(self, question: str, top_k: int = 4) -> list[RetrievedChunk]:
        """Embed the question and search for its nearest chunks."""
        if not question.strip():
            raise ValueError('Question cannot be empty.')
        if top_k < 1:
            raise ValueError('top_k must be at least 1.')

        question_vector = self.embedder.encode([question])[0]
        return self.store.search(question_vector, top_k=top_k)