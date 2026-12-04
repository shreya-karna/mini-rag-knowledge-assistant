from .models import RetrievedChunk
from .embeddings import SentenceTransformerEmbedder
from .vector_store import InMemoryVectorStore

class Retriever:
    def __init__(self, embedder: SentenceTransformerEmbedder, store: InMemoryVectorStore):
        self.embedder, self.store = embedder, store

    def retrieve(self, question: str, top_k: int = 4) -> list[RetrievedChunk]:
        if not question.strip():
            raise ValueError('Question cannot be empty.')
        return self.store.search(self.embedder.encode([question])[0], top_k)
