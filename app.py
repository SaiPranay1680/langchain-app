"""
AI PDF Chatbot — Streamlit entry point.

Run from project root:
    streamlit run app.py

Architecture (high level):
    User → Streamlit UI → utils (LangChain pipeline) → OpenAI API
                              ↓
                         FAISS (local vectors)
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow imports like `from utils.config import ...` when running via Streamlit
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from utils.config import UPLOAD_DIR, ensure_directories, validate_api_key
from utils.embeddings import build_faiss_index
from utils.pdf_loader import load_pdf
from utils.qa_chain import answer_question
from utils.text_splitter import split_documents

# --- Page setup ---
st.set_page_config(
    page_title="AI PDF Chatbot",
    page_icon="📄",
    layout="wide",
)

st.title("📄 AI PDF Chatbot")
st.caption("Upload a PDF, ask questions — answers come from your document (RAG).")

ensure_directories()


def init_session_state() -> None:
    """Streamlit reruns the script on every interaction — session_state persists data."""
    defaults = {
        "vectorstore": None,
        "chat_history": [],  # list of {"role": "user"|"assistant", "content": str}
        "pdf_name": None,
        "ready": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def process_uploaded_pdf(uploaded_file) -> None:
    """Full ingestion pipeline: save → load → split → embed → FAISS."""
    save_path = UPLOAD_DIR / uploaded_file.name

    with st.spinner("Saving and reading PDF..."):
        save_path.write_bytes(uploaded_file.getvalue())
        documents = load_pdf(save_path)

    with st.spinner("Splitting text into chunks..."):
        chunks = split_documents(documents)

    with st.spinner("Creating embeddings and FAISS index (calls OpenAI API)..."):
        # Use filename (without extension) as index folder name
        index_name = Path(uploaded_file.name).stem
        vectorstore = build_faiss_index(chunks, index_name=index_name)

    st.session_state.vectorstore = vectorstore
    st.session_state.pdf_name = uploaded_file.name
    st.session_state.chat_history = []
    st.session_state.ready = True


def render_sidebar() -> None:
    st.sidebar.header("📁 Document")
    uploaded = st.sidebar.file_uploader(
        "Upload a PDF",
        type=["pdf"],
        help="Text-based PDFs work best. Scanned image PDFs need OCR.",
    )

    if uploaded is not None:
        if st.sidebar.button("Process PDF", type="primary"):
            try:
                validate_api_key()
                process_uploaded_pdf(uploaded)
                st.sidebar.success(f"Ready: {uploaded.name}")
            except ValueError as exc:
                st.sidebar.error(str(exc))
            except RuntimeError as exc:
                st.sidebar.error(str(exc))
            except Exception as exc:
                st.sidebar.error(f"Unexpected error: {exc}")

    if st.session_state.ready:
        st.sidebar.info(f"Active: **{st.session_state.pdf_name}**")
        if st.sidebar.button("Clear chat"):
            st.session_state.chat_history = []
            st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**How it works:** chunk → embed → FAISS → retrieve → GPT answer"
    )


def render_chat() -> None:
    if not st.session_state.ready:
        st.info("👈 Upload and process a PDF in the sidebar to start chatting.")
        return

    # Show prior messages
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask a question about your PDF..."):
        if not prompt.strip():
            st.warning("Please enter a non-empty question.")
            return

        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                validate_api_key()
                # History BEFORE this turn (exclude current question — it's in prompt)
                history = st.session_state.chat_history[:-1]
                answer, sources = answer_question(
                    st.session_state.vectorstore,
                    prompt,
                    chat_history=history,
                )
                st.markdown(answer)

                with st.expander("📎 Retrieved sources (debug)"):
                    for i, doc in enumerate(sources, 1):
                        page = doc.metadata.get("page", "?")
                        st.markdown(f"**Chunk {i}** (page {page})")
                        st.text(doc.page_content[:500] + ("..." if len(doc.page_content) > 500 else ""))

            except ValueError as exc:
                answer = f"⚠️ {exc}"
                st.error(answer)
            except RuntimeError as exc:
                answer = f"⚠️ {exc}"
                st.error(answer)
            except Exception as exc:
                answer = f"⚠️ Something went wrong: {exc}"
                st.error(answer)

        st.session_state.chat_history.append({"role": "assistant", "content": answer})


def main() -> None:
    init_session_state()

    # Early API key hint (does not block UI — user can still read instructions)
    try:
        validate_api_key()
    except ValueError as exc:
        st.warning(str(exc))

    render_sidebar()
    render_chat()


if __name__ == "__main__":
    main()
