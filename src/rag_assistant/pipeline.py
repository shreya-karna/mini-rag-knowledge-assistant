"""Connect document loading, chunking, retrieval, and answer generation."""

from .chunking import chunk_documents
from .embeddings import SentenceTransformerEmbedder
from .generator import OllamaGenerator
from .models import Document
from .retriever import Retriever
from .vector_store import InMemoryVectorStore


class RAGPipeline:
    """The main interface used by the Streamlit application."""

    def __init__(self, model_name: str = 'llama3.2:3b'):
        self.embedder = SentenceTransformerEmbedder()
        self.store = InMemoryVectorStore()
        self.retriever = Retriever(self.embedder, self.store)
        self.generator = OllamaGenerator(model=model_name)
        self.document_count = 0
        self.chunk_count = 0

    def add_documents(self, documents: list[Document]) -> int:
        """Chunk and embed documents, returning the number of chunks added."""
        chunks = chunk_documents(documents)
        if not chunks:
            return 0

        vectors = self.embedder.encode([chunk.text for chunk in chunks])
        self.store.add(chunks, vectors)
        self.document_count += len(documents)
        self.chunk_count += len(chunks)
        return len(chunks)

    def ask(
        self,
        question: str,
        top_k: int = 4,
        history: list[dict] | None = None,
    ):
        """Retrieve evidence first, then ask the local model to answer."""
        results = self.retriever.retrieve(question, top_k=top_k)
        answer = self.generator.generate(question, results, history=history)
        return answer, results