"""Read uploaded text files and text-based PDFs."""

from io import BytesIO
from pathlib import Path

from .models import Document


def load_uploaded_file(name: str, content: bytes) -> list[Document]:
    """Turn an uploaded file into documents, retaining PDF page numbers.

    PDF pages with no extractable text are skipped. This loader does not
    perform OCR, so scanned PDFs need to be converted to text first.
    """
    suffix = Path(name).suffix.lower()

    if suffix in {'.txt', '.md'}:
        text = content.decode('utf-8-sig')
        return [Document(text=text, source=name)]

    if suffix == '.pdf':
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError('Install pypdf to read PDF files.') from exc

        reader = PdfReader(BytesIO(content))
        documents = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or '').strip()
            if text:
                documents.append(
                    Document(text=text, source=name, page=page_number)
                )
        return documents

    raise ValueError(f'Unsupported file type: {suffix}')