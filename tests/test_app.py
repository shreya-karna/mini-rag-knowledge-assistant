import unittest

from app import Passage, answer_question, retrieve, split_documents


class KnowledgeSplittingTests(unittest.TestCase):
    def test_splits_non_empty_paragraphs(self):
        passages = split_documents("First paragraph.\n\n\nSecond paragraph.")
        self.assertEqual(len(passages), 2)
        self.assertEqual(passages[0].text, "First paragraph.")
        self.assertEqual(passages[1].text, "Second paragraph.")

    def test_preserves_source_label(self):
        passages = split_documents("A useful note.", source="notes.md")
        self.assertEqual(passages[0].source, "notes.md")


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.passages = [
            Passage("rag.md", "RAG retrieves documents before a language model generates a response."),
            Passage("python.md", "Python is a programming language used for automation."),
            Passage("vectors.md", "Cosine similarity compares the direction of two vectors."),
        ]

    def test_relevant_passage_is_ranked_first(self):
        results = retrieve("How does RAG retrieve documents before a language model responds?", self.passages)
        self.assertTrue(results)
        self.assertEqual(results[0].passage.source, "rag.md")

    def test_rejects_blank_question(self):
        with self.assertRaises(ValueError):
            retrieve("  ", self.passages)

    def test_empty_collection_returns_no_results(self):
        self.assertEqual(retrieve("anything", []), [])

    def test_rejects_invalid_top_k(self):
        with self.assertRaises(ValueError):
            retrieve("python", self.passages, top_k=0)

    def test_output_includes_source_and_disclaimer(self):
        output = answer_question("What is cosine similarity?", self.passages)
        self.assertIn("vectors.md", output)
        self.assertIn("not an LLM-generated answer", output)


if __name__ == "__main__":
    unittest.main()
