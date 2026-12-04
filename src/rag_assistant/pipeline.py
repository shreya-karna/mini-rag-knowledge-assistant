from .chunking import chunk_documents
from .embeddings import SentenceTransformerEmbedder
from .generator import OllamaGenerator
from .models import Document
from .retriever import Retriever
from .vector_store import InMemoryVectorStore

class RAGPipeline:
    def __init__(self, model_name: str = 'llama3.2:3b'):
        self.embedder = SentenceTransformerEmbedder()
        self.store = InMemoryVectorStore()
        self.retriever = Retriever(self.embedder, self.store)
        self.generator = OllamaGenerator(model_name)
        self.document_count = 0
        self.chunk_count = 0

    def add_documents(self, documents: list[Document]) -> int:
        chunks = chunk_documents(documents)
        if chunks:
            self.store.add(chunks, self.embedder.encode([c.text for c in chunks]))
        self.document_count += len(documents)
        self.chunk_count += len(chunks)
        return len(chunks)

    def ask(self, question: str, top_k: int = 4, history: list[dict] | None = None):
        results = self.retriever.retrieve(question, top_k)
        return self.generator.generate(question, results, history), results
