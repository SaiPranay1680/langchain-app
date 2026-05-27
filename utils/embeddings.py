"""
Create embeddings and store them in a FAISS vector database.

WHY embeddings:
- Convert text into numeric vectors so "similar meaning" = "close in space".
- Enables semantic search: find chunks related to the question, not just keyword match.

WHY FAISS:
- Fast local vector search — no separate database server for learning projects.
- Persists to disk so you can reload the index without re-embedding.
"""

from __future__ import annotations

from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from utils.config import OPENAI_API_KEY, OPENAI_EMBEDDING_MODEL, VECTORSTORE_DIR


def get_embedding_model() -> OpenAIEmbeddings:
    """OpenAI embedding model — turns each text chunk into a vector."""
    return OpenAIEmbeddings(
        model=OPENAI_EMBEDDING_MODEL,
        api_key=OPENAI_API_KEY,
    )


def build_faiss_index(chunks: list[Document], index_name: str = "default") -> FAISS:
    """
    Embed all chunks and build an in-memory FAISS index, then save to disk.

    Args:
        chunks: Text chunks from the splitter.
        index_name: Subfolder name under vectorstore/ for this PDF/session.

    Returns:
        FAISS vector store ready for .as_retriever().
    """
    if not chunks:
        raise ValueError("Cannot build index from empty chunks.")

    embeddings = get_embedding_model()

    try:
        vectorstore = FAISS.from_documents(chunks, embeddings)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to create embeddings. Check API key, billing, and network. Details: {exc}"
        ) from exc

    save_path = VECTORSTORE_DIR / index_name
    save_path.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(save_path))

    return vectorstore


def load_faiss_index(index_name: str = "default") -> FAISS:
    """Load a previously saved FAISS index from vectorstore/<index_name>/."""
    save_path = VECTORSTORE_DIR / index_name
    if not save_path.exists():
        raise FileNotFoundError(
            f"No saved vector index at '{save_path}'. Upload and process a PDF first."
        )

    embeddings = get_embedding_model()
    return FAISS.load_local(
        str(save_path),
        embeddings,
        allow_dangerous_deserialization=True,  # required for local pickle-based FAISS
    )
