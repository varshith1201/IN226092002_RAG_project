"""
Embedding Manager
Provides a singleton HuggingFace embedding function used by the vector store and retriever.
"""

from langchain_huggingface import HuggingFaceEmbeddings
from config import EMBEDDING_MODEL

_embedding_instance = None


def get_embedding_function() -> HuggingFaceEmbeddings:
    """
    Return a cached HuggingFace embedding model.
    Runs entirely on CPU — no API key required.
    """
    global _embedding_instance
    if _embedding_instance is None:
        _embedding_instance = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embedding_instance
