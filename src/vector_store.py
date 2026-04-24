"""
Vector Store Module
Manages per-session ChromaDB collections for document storage and retrieval.
Each session/workspace gets its own isolated collection.
"""

import os
import shutil
from langchain_community.vectorstores import Chroma
from src.embedding_manager import get_embedding_function
from config import CHROMA_BASE_DIR


def _persist_dir(session_id: str) -> str:
    return os.path.join(CHROMA_BASE_DIR, session_id, "chroma_db")


def _collection_name(session_id: str) -> str:
    return f"session_{session_id}"


def create_vector_store(chunks: list, session_id: str) -> Chroma:
    """Create a new ChromaDB collection from document chunks."""
    persist_dir = _persist_dir(session_id)
    os.makedirs(persist_dir, exist_ok=True)

    embedding_fn = get_embedding_function()
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_fn,
        persist_directory=persist_dir,
        collection_name=_collection_name(session_id),
    )
    return vector_store


def get_vector_store(session_id: str):
    """Load an existing ChromaDB collection. Returns None if it doesn't exist."""
    persist_dir = _persist_dir(session_id)
    if not os.path.exists(persist_dir):
        return None

    embedding_fn = get_embedding_function()
    return Chroma(
        persist_directory=persist_dir,
        embedding_function=embedding_fn,
        collection_name=_collection_name(session_id),
    )


def add_documents(chunks: list, session_id: str) -> Chroma:
    """Add more chunks to an existing collection, or create one if needed."""
    store = get_vector_store(session_id)
    if store is None:
        return create_vector_store(chunks, session_id)
    store.add_documents(chunks)
    return store


def delete_session_store(session_id: str) -> bool:
    """Remove all persisted data for a session."""
    persist_dir = _persist_dir(session_id)
    if os.path.exists(persist_dir):
        shutil.rmtree(persist_dir)
        return True
    return False


def get_collection_stats(session_id: str) -> dict:
    """Return basic stats about the collection (document count, etc.)."""
    store = get_vector_store(session_id)
    if store is None:
        return {"exists": False, "document_count": 0}

    collection = store._collection
    return {
        "exists": True,
        "document_count": collection.count(),
    }
