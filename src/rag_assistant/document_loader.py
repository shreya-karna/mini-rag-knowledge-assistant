from pathlib import Path
from io import BytesIO
from .models import Document


def load_uploaded_file(name: str, content: bytes) -> list[Document]:
    suffix = Path(name).suffix.lower()
    if suffix in {'.txt', '.md'}:
        return [Document(content.decode('utf-8'), name)]
    if suffix == '.pdf':
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError('Install pypdf to read PDF files.') from exc
        reader = PdfReader(BytesIO(content))
        return [Document(text, name, i + 1) for i, page in enumerate(reader.pages)
                if (text := (page.extract_text() or '').strip())]
    raise ValueError(f'Unsupported file type: {suffix}')
