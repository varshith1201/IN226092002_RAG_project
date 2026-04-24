"""
Standalone ingestion script.

Usage:
    python ingest.py path/to/document.pdf [--session-id <id>]

Loads a PDF, chunks it, and stores embeddings in ChromaDB.
Useful for pre-populating a knowledge base before launching the app.
"""

import argparse
import time
from rich.console import Console
from rich.progress import track

from src.document_processor import load_pdf, chunk_documents
from src.vector_store import add_documents, get_collection_stats
from src.utils import new_session_id

console = Console()


def main():
    parser = argparse.ArgumentParser(
        description="Ingest a PDF into the RAG vector store"
    )
    parser.add_argument("pdf_path", help="Path to the PDF file")
    parser.add_argument(
        "--session-id",
        default=None,
        help="Session ID to store under (auto-generated if omitted)",
    )
    parser.add_argument(
        "--chunk-size", type=int, default=1000, help="Chunk size in characters"
    )
    parser.add_argument(
        "--chunk-overlap", type=int, default=200, help="Overlap between chunks"
    )
    args = parser.parse_args()

    session_id = args.session_id or new_session_id()
    console.print(f"\n[bold cyan]RAG Document Ingestion[/bold cyan]")
    console.print(f"Session: [dim]{session_id}[/dim]\n")

    # Load
    t0 = time.time()
    console.print(f"📄 Loading [bold]{args.pdf_path}[/bold]…")
    docs = load_pdf(args.pdf_path)
    console.print(f"   → {len(docs)} page(s) in {time.time() - t0:.1f}s")

    # Chunk
    t1 = time.time()
    console.print(f"✂️  Chunking (size={args.chunk_size}, overlap={args.chunk_overlap})…")
    chunks = chunk_documents(docs, args.chunk_size, args.chunk_overlap)
    console.print(f"   → {len(chunks)} chunks in {time.time() - t1:.1f}s")

    # Embed & Store
    t2 = time.time()
    console.print("💾 Embedding & storing in ChromaDB…")
    for _ in track(range(1), description="Storing…"):
        add_documents(chunks, session_id)
    console.print(f"   → Done in {time.time() - t2:.1f}s")

    # Stats
    stats = get_collection_stats(session_id)
    console.print(
        f"\n✅ [bold green]Ingestion complete![/bold green]\n"
        f"   Documents in store: {stats['document_count']}\n"
        f"   Session ID: {session_id}\n"
        f"   Total time: {time.time() - t0:.1f}s\n"
    )


if __name__ == "__main__":
    main()
