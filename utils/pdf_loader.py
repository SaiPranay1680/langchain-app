"""
Load text from PDF files using LangChain's PyPDFLoader.

WHY PyPDFLoader:
- LangChain wraps pypdf so every page becomes a Document object
- Documents carry metadata (page number) useful for citations later
"""

from __future__ import annotations

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


def load_pdf(file_path: str | Path) -> list[Document]:
    """
    Read a PDF and return a list of LangChain Document objects (one per page).

    Args:
        file_path: Path to the PDF on disk.

    Returns:
        List of Documents with .page_content (text) and .metadata (e.g. page).

    Raises:
        FileNotFoundError: PDF path does not exist.
        ValueError: PDF has no extractable text (scanned image-only PDFs).
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError("Only .pdf files are supported.")

    try:
        loader = PyPDFLoader(str(path))
        documents = loader.load()
    except Exception as exc:
        raise ValueError(f"Could not read PDF '{path.name}': {exc}") from exc

    if not documents:
        raise ValueError("PDF appears empty — no pages loaded.")

    # Some PDFs are scanned images — pypdf returns blank strings
    total_chars = sum(len(doc.page_content.strip()) for doc in documents)
    if total_chars < 50:
        raise ValueError(
            "Very little text found in this PDF. It may be a scanned document. "
            "You would need OCR (e.g. Tesseract) for image-based PDFs."
        )

    return documents
