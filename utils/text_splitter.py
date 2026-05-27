"""
Split long documents into smaller chunks for embedding and retrieval.

WHY chunking is required:
- Embedding models and LLMs have token limits — you cannot embed a 200-page PDF as one vector.
- Smaller chunks improve retrieval precision (you fetch only relevant paragraphs).
- Overlap preserves context across chunk boundaries (sentences split in half).
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from utils.config import CHUNK_OVERLAP, CHUNK_SIZE


def split_documents(documents: list[Document]) -> list[Document]:
    """
    Split documents into overlapping chunks.

    RecursiveCharacterTextSplitter tries to split on paragraphs, then sentences,
    then words — smarter than a fixed character cut every N chars.
    """
    if not documents:
        raise ValueError("No documents to split.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        # Common separators in order of preference
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("Text splitting produced zero chunks.")

    return chunks
