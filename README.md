# AI PDF Chatbot (LangChain + OpenAI + FAISS + Streamlit)

A beginner-friendly **Retrieval-Augmented Generation (RAG)** app: upload a PDF, ask questions, get answers grounded in your document.

## Features

- PDF upload via Streamlit sidebar
- Text extraction with `PyPDFLoader`
- Chunking with `RecursiveCharacterTextSplitter`
- OpenAI embeddings + **FAISS** vector store (saved under `vectorstore/`)
- RAG Q&A with chat history in the UI
- Error handling for missing API key, bad PDFs, empty questions, API failures
- Expandable "retrieved sources" for learning/debugging

## Project structure

```
langchain-app/
├── app.py                 # Streamlit UI — thin orchestration layer
├── requirements.txt       # Python dependencies
├── .env.example           # Template for secrets (copy to .env)
├── README.md
├── utils/
│   ├── config.py          # Paths, env vars, constants
│   ├── pdf_loader.py      # Load PDF → LangChain Documents
│   ├── text_splitter.py   # Chunk documents
│   ├── embeddings.py      # Embed chunks + FAISS build/load
│   └── qa_chain.py        # Retrieve + generate answers
├── vectorstore/           # Saved FAISS indexes (gitignored contents)
└── uploaded_docs/         # Saved PDF uploads (gitignored contents)
```

## Architecture

```
┌─────────┐     ┌──────────────┐     ┌─────────────────────────────┐
│  User   │────▶│  Streamlit   │────▶│  utils/ (LangChain pipeline) │
└─────────┘     │   app.py     │     └──────────────┬──────────────┘
                └──────────────┘                    │
                                                    ▼
                              ┌─────────────────────────────────────┐
                              │  1. Load PDF (PyPDFLoader)          │
                              │  2. Split chunks (TextSplitter)     │
                              │  3. Embed (OpenAI Embeddings)       │
                              │  4. Store (FAISS)                   │
                              │  5. Retrieve top-k on question      │
                              │  6. Answer (ChatOpenAI + context)   │
                              └─────────────────────────────────────┘
                                                    │
                    ┌───────────────────────────────┼───────────────────────────────┐
                    ▼                               ▼                               ▼
              OpenAI Embeddings              FAISS (local)                    OpenAI Chat API
```

## Data flow (upload → answer)

1. **Upload** — PDF bytes saved to `uploaded_docs/`
2. **Load** — Each page → `Document(page_content, metadata)`
3. **Chunk** — Long text split into ~1000-char pieces with overlap
4. **Embed** — Each chunk → vector via OpenAI `text-embedding-3-small`
5. **Index** — Vectors stored in FAISS; saved to `vectorstore/<name>/`
6. **Question** — User asks in chat UI
7. **Retrieve** — Question embedded; FAISS returns top-k similar chunks
8. **Generate** — LLM receives context + question + chat history → answer

## Installation

### 1. Python

Install **Python 3.10+** from [python.org](https://www.python.org/downloads/). Verify:

```bash
python --version
```

### 2. Clone / open project

```bash
cd "path/to/langchain-app"
```

### 3. Virtual environment (recommended)

**Windows (PowerShell):**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS/Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

Why venv? Isolates dependencies so this project does not break other Python apps.

### 4. Install packages

```bash
pip install -r requirements.txt
```

### 5. API key

```bash
copy .env.example .env   # Windows
# cp .env.example .env  # macOS/Linux
```

Edit `.env` and set your real `OPENAI_API_KEY` from [OpenAI API keys](https://platform.openai.com/api-keys).

### 6. Run

```bash
streamlit run app.py
```

Browser opens at `http://localhost:8501`.

## Usage

1. Upload a PDF in the sidebar
2. Click **Process PDF** (embedding step calls OpenAI — small cost)
3. Ask questions in the chat box
4. Open **Retrieved sources** to see which chunks were used

## Configuration

Edit `utils/config.py` or `.env`:

| Setting | Default | Purpose |
|--------|---------|---------|
| `CHUNK_SIZE` | 1000 | Characters per chunk |
| `CHUNK_OVERLAP` | 200 | Overlap between chunks |
| `RETRIEVER_K` | 4 | Chunks sent to LLM per question |
| `OPENAI_CHAT_MODEL` | gpt-4o-mini | Chat model |
| `OPENAI_EMBEDDING_MODEL` | text-embedding-3-small | Embedding model |

## Limitations

| Limitation | Explanation |
|------------|-------------|
| **Hallucinations** | Model may still sound confident when context is weak — always verify critical facts |
| **Token limits** | Only top-k chunks fit in the prompt; huge PDFs may miss distant facts |
| **API costs** | Every process + every question uses paid API calls |
| **Scanned PDFs** | Image-only PDFs need OCR; this project uses text extraction only |
| **Single-session FAISS** | Index tied to upload flow; production uses managed DBs (Pinecone, pgvector) |
| **LangChain versions** | APIs change between versions; pin versions in `requirements.txt` |
| **No auth** | Anyone with the URL can use your key if deployed publicly |

## Future improvements

- Multiple PDFs in one index
- Persistent chat sessions per user
- Source citations with page links in answers
- OCR for scanned documents
- Switch to local embeddings (sentence-transformers) to reduce cost
- Deploy on Streamlit Cloud, Docker, or FastAPI backend
- Evaluation suite (RAGAS) for answer quality

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `OPENAI_API_KEY is missing` | Create `.env` from `.env.example` |
| `Could not read PDF` | Corrupt file or password-protected PDF |
| `Very little text found` | Scanned PDF — needs OCR |
| `Retrieval failed` / API errors | Check billing, rate limits, internet |
| Import errors | Activate venv, `pip install -r requirements.txt` |

## License

MIT — use for learning freely.
