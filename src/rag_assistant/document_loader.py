"""Read uploaded text files and text-based PDFs."""

from io import BytesIO
from pathlib import Path

from .models import Document


def load_uploaded_file(name: str, content: bytes) -> list[Document]:
    """Turn an uploaded file into documents, retaining PDF page numbers.

    Empty files and blank PDF pages are ignored. Scanned PDFs are not
    OCR-processed, so they need to be converted to text before upload.
    """
    suffix = Path(name).suffix.lower()

    if not content:
        return []

    if suffix in {".txt", ".md"}:
        try:
            text = content.decode("utf-8-sig").strip()
        except UnicodeDecodeError as exc:
            raise ValueError(f"{name} must be saved as UTF-8 text.") from exc
        return [Document(text=text, source=name)] if text else []

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("Install pypdf to read PDF files.") from exc

        try:
            reader = PdfReader(BytesIO(content))
            if reader.is_encrypted:
                raise ValueError(f"{name} is password-protected and cannot be read.")
            documents = []
            for page_number, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if text:
                    documents.append(
                        Document(text=text, source=name, page=page_number)
                    )
            return documents
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Could not read {name} as a valid PDF file.") from exc

    raise ValueError(f"Unsupported file type: {suffix or 'no extension'}")
