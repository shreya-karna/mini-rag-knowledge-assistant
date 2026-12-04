import unittest
from src.rag_assistant.chunking import chunk_documents
from src.rag_assistant.evaluation import precision_at_k, recall_at_k, mean_reciprocal_rank
from src.rag_assistant.models import Document

class ChunkingTests(unittest.TestCase):
    def test_chunking_keeps_metadata(self):
        chunks = chunk_documents([Document('one two three four five six', 'guide.pdf', 2)], chunk_size=4, overlap=1)
        self.assertEqual(chunks[0].source, 'guide.pdf')
        self.assertEqual(chunks[0].page, 2)
        self.assertEqual(len(chunks), 2)
    def test_invalid_overlap(self):
        with self.assertRaises(ValueError): chunk_documents([Document('text', 'a.txt')], chunk_size=2, overlap=2)

class MetricTests(unittest.TestCase):
    def test_retrieval_metrics(self):
        ranked, relevant = ['a', 'x', 'b'], {'a', 'b'}
        self.assertEqual(precision_at_k(ranked, relevant, 2), 0.5)
        self.assertEqual(recall_at_k(ranked, relevant, 2), 0.5)
        self.assertEqual(mean_reciprocal_rank(ranked, relevant), 1.0)

if __name__ == '__main__': unittest.main()
