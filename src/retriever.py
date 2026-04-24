"""
Retriever Module
Orchestrates similarity search and returns ranked context with confidence scoring.
"""

from src.vector_store import get_vector_store
from config import TOP_K


def _distance_to_confidence(distance: float) -> float:
    """
    Convert ChromaDB's distance metric to a 0-1 confidence score.
    ChromaDB returns L2 distance by default (lower = more similar).
    We normalize: confidence = 1 / (1 + distance)
    """
    return 1.0 / (1.0 + max(0.0, distance))


def retrieve_context(query: str, session_id: str, top_k: int = TOP_K) -> dict:
    """
    Retrieve the most relevant chunks for a query.

    Returns
    -------
    dict with keys:
        chunks     : list[str]   - raw text of matching chunks
        sources    : list[dict]  - metadata per chunk (page, source file, score)
        confidence : float       - average confidence score (0-1)
    """
    vector_store = get_vector_store(session_id)

    if vector_store is None:
        return {"chunks": [], "sources": [], "confidence": 0.0}

    try:
        results = vector_store.similarity_search_with_score(query, k=top_k)
    except Exception:
        return {"chunks": [], "sources": [], "confidence": 0.0}

    if not results:
        return {"chunks": [], "sources": [], "confidence": 0.0}

    chunks = []
    sources = []
    scores = []

    for doc, distance in results:
        confidence = _distance_to_confidence(distance)
        chunks.append(doc.page_content)
        sources.append(
            {
                "page": doc.metadata.get("page", "N/A"),
                "source": doc.metadata.get("source", "Unknown"),
                "chunk_index": doc.metadata.get("chunk_index", "N/A"),
                "score": round(confidence, 3),
            }
        )
        scores.append(confidence)

    avg_confidence = sum(scores) / len(scores) if scores else 0.0

    return {
        "chunks": chunks,
        "sources": sources,
        "confidence": round(avg_confidence, 3),
    }

