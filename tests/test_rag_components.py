import unittest

import numpy as np

from src.rag_assistant.chunking import chunk_documents
from src.rag_assistant.evaluation import (
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
)
from src.rag_assistant.models import Chunk, Document
from src.rag_assistant.vector_store import InMemoryVectorStore


class ChunkingTests(unittest.TestCase):
    def test_chunking_keeps_file_and_page_information(self):
        document = Document('one two three four five six', 'guide.pdf', 2)

        chunks = chunk_documents([document], chunk_size=4, overlap=1)

        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].source, 'guide.pdf')
        self.assertEqual(chunks[0].page, 2)
        self.assertEqual(chunks[0].text, 'one two three four')

    def test_empty_document_does_not_create_chunks(self):
        self.assertEqual(chunk_documents([Document('', 'empty.txt')]), [])

    def test_overlap_must_be_smaller_than_chunk_size(self):
        with self.assertRaises(ValueError):
            chunk_documents([Document('some text', 'notes.txt')], chunk_size=2, overlap=2)


class VectorStoreTests(unittest.TestCase):
    def test_search_returns_nearest_chunk_first(self):
        store = InMemoryVectorStore()
        chunks = [
            Chunk('first passage', 'one.md'),
            Chunk('second passage', 'two.md'),
        ]
        vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        store.add(chunks, vectors)

        results = store.search(np.array([0.9, 0.1]), top_k=2)

        self.assertEqual(results[0].chunk.source, 'one.md')

    def test_search_on_empty_store_returns_no_results(self):
        self.assertEqual(InMemoryVectorStore().search(np.array([1.0, 0.0])), [])


class RetrievalMetricTests(unittest.TestCase):
    def test_metrics_for_a_small_ranked_list(self):
        ranked = ['a', 'x', 'b']
        relevant = {'a', 'b'}

        self.assertEqual(precision_at_k(ranked, relevant, 2), 0.5)
        self.assertEqual(recall_at_k(ranked, relevant, 2), 0.5)
        self.assertEqual(mean_reciprocal_rank(ranked, relevant), 1.0)

    def test_metrics_when_no_relevant_result_is_found(self):
        self.assertEqual(mean_reciprocal_rank(['x', 'y'], {'a'}), 0.0)


if __name__ == '__main__':
    unittest.main()