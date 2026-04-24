"""
Document Processing Module
Handles PDF loading and text chunking with metadata preservation.
"""

import os
import tempfile
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import CHUNK_SIZE, CHUNK_OVERLAP


def load_pdf(file_path: str) -> list:
    """Load a PDF from disk and return a list of LangChain Document objects."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF not found: {file_path}")
    loader = PyPDFLoader(file_path)
    return loader.load()


def load_pdf_from_bytes(file_bytes: bytes, file_name: str) -> list:
    """
    Accept raw bytes (e.g. from a Streamlit upload widget),
    write to a temp file, load, then clean up.
    """
    suffix = os.path.splitext(file_name)[1] or ".pdf"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        docs = load_pdf(tmp_path)
        # Tag every page with the original file name
        for doc in docs:
            doc.metadata["source"] = file_name
        return docs
    finally:
        os.unlink(tmp_path)


def chunk_documents(
    documents: list,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list:
    """
    Split documents into overlapping chunks suitable for embedding.

    Uses RecursiveCharacterTextSplitter which tries larger separators
    first (paragraphs → sentences → words) to keep semantic units intact.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", ", ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    # Enrich metadata with chunk index
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx

    return chunks
