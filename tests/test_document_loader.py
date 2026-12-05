import unittest

from src.rag_assistant.document_loader import load_uploaded_file
from src.rag_assistant.models import Document


class TextUploadTests(unittest.TestCase):
    def test_loads_utf8_text_and_keeps_filename(self):
        documents = load_uploaded_file("notes.txt", b"Useful notes")

        self.assertEqual(documents, [Document("Useful notes", "notes.txt")])

    def test_removes_utf8_bom(self):
        documents = load_uploaded_file("notes.md", b"\xef\xbb\xbf# Notes")

        self.assertEqual(documents[0].text, "# Notes")

    def test_empty_or_whitespace_file_is_ignored(self):
        self.assertEqual(load_uploaded_file("empty.txt", b""), [])
        self.assertEqual(load_uploaded_file("blank.md", b"  \n\t "), [])

    def test_non_utf8_text_has_a_clear_error(self):
        with self.assertRaisesRegex(ValueError, "UTF-8"):
            load_uploaded_file("notes.txt", b"\xff\xfe")

    def test_unsupported_extension_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported file type"):
            load_uploaded_file("notes.docx", b"content")


if __name__ == "__main__":
    unittest.main()
