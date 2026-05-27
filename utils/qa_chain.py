"""
RAG question answering: retrieve relevant chunks, then generate an answer.

Flow:
  1. User question → embedding → FAISS finds top-k similar chunks (retrieval)
  2. Chunks + question (+ chat history) → prompt → OpenAI chat model (generation)
"""

from __future__ import annotations

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from utils.config import OPENAI_API_KEY, OPENAI_CHAT_MODEL, RETRIEVER_K


def get_retriever(vectorstore: FAISS):
    """
    Retriever = interface that takes a question and returns relevant Documents.

    k=4 means we fetch the 4 most similar chunks (trade-off: more context vs token cost).
    """
    return vectorstore.as_retriever(search_kwargs={"k": RETRIEVER_K})


def _format_docs(docs: list[Document]) -> str:
    """Join retrieved chunks into one context block for the prompt."""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def _build_messages(chat_history: list[dict]) -> list:
    """Convert Streamlit-style history into LangChain message objects."""
    messages = []
    for turn in chat_history:
        role = turn.get("role")
        content = turn.get("content", "")
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages


# System + human template — instructs the model to stay grounded in context
RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant that answers questions using ONLY the "
            "provided context from uploaded PDF documents. "
            "If the answer is not in the context, say you don't know based on the document. "
            "Do not invent facts. Be concise and clear.",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        (
            "human",
            "Context from the document:\n\n{context}\n\n"
            "Question: {question}\n\n"
            "Answer:",
        ),
    ]
)


def answer_question(
    vectorstore: FAISS,
    question: str,
    chat_history: list[dict] | None = None,
) -> tuple[str, list[Document]]:
    """
    Run one RAG turn: retrieve → prompt → LLM.

    Returns:
        (answer_text, source_documents) — sources help debugging and citations.
    """
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    chat_history = chat_history or []
    retriever = get_retriever(vectorstore)

    try:
        source_docs = retriever.invoke(question.strip())
    except Exception as exc:
        raise RuntimeError(f"Retrieval failed: {exc}") from exc

    context = _format_docs(source_docs)
    messages = _build_messages(chat_history)

    llm = ChatOpenAI(
        model=OPENAI_CHAT_MODEL,
        temperature=0,
        api_key=OPENAI_API_KEY,
    )

    prompt_value = RAG_PROMPT.invoke(
        {
            "chat_history": messages,
            "context": context,
            "question": question.strip(),
        }
    )

    try:
        response = llm.invoke(prompt_value)
    except Exception as exc:
        raise RuntimeError(
            f"OpenAI API call failed. Check key, quota, and model name. Details: {exc}"
        ) from exc

    answer = response.content if hasattr(response, "content") else str(response)
    return answer, source_docs
