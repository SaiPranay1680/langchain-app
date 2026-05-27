"""
Configuration and environment validation.

WHY this file exists:
- Central place for paths, model names, and API keys
- Avoids scattering os.getenv() calls across the codebase
- Makes it easy to change defaults (model name, chunk size) in one spot
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Project root = parent of utils/
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Folders used at runtime
UPLOAD_DIR = PROJECT_ROOT / "uploaded_docs"
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"

# Load variables from .env into environment (only runs once per process)
load_dotenv(PROJECT_ROOT / ".env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

# Chunking defaults — tune these when PDFs are huge or answers miss context
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# How many chunks to send to the LLM per question
RETRIEVER_K = 4


def ensure_directories() -> None:
    """Create upload and vectorstore folders if they do not exist."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)


def validate_api_key() -> None:
    """
    Fail fast if the user forgot to set OPENAI_API_KEY.

    Real-world tip: never hard-code keys in source files.
    Use .env locally and secret managers (AWS Secrets Manager, etc.) in production.
    """
    if not OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY is missing. Copy .env.example to .env and add your key. "
            "Get one at https://platform.openai.com/api-keys"
        )
    if OPENAI_API_KEY.startswith("sk-your"):
        raise ValueError(
            "OPENAI_API_KEY still looks like the placeholder in .env.example. "
            "Replace it with your real key."
        )
