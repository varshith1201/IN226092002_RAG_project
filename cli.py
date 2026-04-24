"""
RAG Customer Support Assistant — CLI Interface

Run:  python cli.py
"""

import sys
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.markdown import Markdown
from langgraph.types import Command

from src.document_processor import load_pdf, chunk_documents
from src.vector_store import add_documents, get_collection_stats
from src.graph_workflow import build_graph
from src.hitl_manager import HITLManager
from src.utils import (
    new_session_id,
    new_thread_id,
    format_sources,
    confidence_badge,
)

console = Console()


def ingest_pdf(path: str, session_id: str):
    """Load, chunk, and store a PDF."""
    console.print(f"\n📄 Loading [bold]{path}[/bold]…")
    docs = load_pdf(path)
    console.print(f"   → {len(docs)} page(s) loaded")

    chunks = chunk_documents(docs)
    console.print(f"   → {len(chunks)} chunks created")

    add_documents(chunks, session_id)
    console.print("   → Stored in ChromaDB ✅\n")
    return len(chunks)


def main():
    console.print(
        Panel.fit(
            "[bold cyan]RAG Customer Support Assistant[/bold cyan]\n"
            "[dim]CLI Mode — type 'quit' to exit, 'upload <path>' to add a PDF[/dim]",
            border_style="cyan",
        )
    )

    session_id = new_session_id()
    console.print(f"Session: [dim]{session_id}[/dim]\n")

    graph = build_graph()
    hitl_mgr = HITLManager()
    chat_history = []

    # Optionally ingest a PDF passed as argument
    if len(sys.argv) > 1:
        for path in sys.argv[1:]:
            if path.lower().endswith(".pdf"):
                ingest_pdf(path, session_id)

    while True:
        try:
            user_input = Prompt.ask("\n[bold green]You[/bold green]")
        except (KeyboardInterrupt, EOFError):
            console.print("\n👋 Goodbye!")
            break

        if user_input.lower() in ("quit", "exit", "q"):
            console.print("👋 Goodbye!")
            break

        if user_input.lower().startswith("upload "):
            path = user_input[7:].strip().strip('"').strip("'")
            try:
                ingest_pdf(path, session_id)
            except FileNotFoundError:
                console.print(f"[red]File not found:[/red] {path}")
            continue

        if user_input.lower() == "stats":
            stats = get_collection_stats(session_id)
            console.print(f"Documents in store: {stats['document_count']}")
            continue

        # Check if any documents are ingested
        stats = get_collection_stats(session_id)
        if not stats.get("exists") or stats["document_count"] == 0:
            console.print(
                "[yellow]⚠️  No documents loaded. "
                "Use 'upload <path.pdf>' first.[/yellow]"
            )
            continue

        # Run the graph
        thread_id = new_thread_id()
        config = {"configurable": {"thread_id": thread_id}}

        initial_state = {
            "query": user_input,
            "session_id": session_id,
            "chat_history": chat_history[-10:],
        }

        with console.status("Thinking…", spinner="dots"):
            result = graph.invoke(initial_state, config=config)

        # Check for interrupt (HITL)
        state_snapshot = graph.get_state(config)

        if state_snapshot.next:
            # Extract interrupt payload
            interrupt_payload = None
            for task in state_snapshot.tasks:
                if hasattr(task, "interrupts") and task.interrupts:
                    interrupt_payload = task.interrupts[0].value
                    break

            console.print(
                Panel(
                    f"[bold yellow]⚠️  ESCALATION REQUIRED[/bold yellow]\n\n"
                    f"Reason: {interrupt_payload.get('reason', 'N/A') if interrupt_payload else 'N/A'}\n"
                    f"Intent: {interrupt_payload.get('intent', 'N/A') if interrupt_payload else 'N/A'}\n"
                    f"Confidence: {interrupt_payload.get('confidence', 0) if interrupt_payload else 0:.2f}",
                    border_style="yellow",
                    title="Human-in-the-Loop",
                )
            )

            human_response = Prompt.ask(
                "[bold yellow]Agent[/bold yellow] (type response for customer)"
            )

            result = graph.invoke(
                Command(resume=human_response),
                config=config,
            )

        # Display response
        response = result.get("response", "No response generated.")
        confidence = result.get("confidence", 0)
        sources = result.get("context_sources", [])
        intent = result.get("intent", "")

        console.print(f"\n[bold blue]Assistant[/bold blue] [{confidence_badge(confidence)}]")
        console.print(Markdown(response))

        if sources:
            console.print(format_sources(sources))

        console.print(f"[dim]Intent: {intent}[/dim]")

        # Update history
        chat_history.append({"role": "user", "content": user_input})
        chat_history.append({"role": "assistant", "content": response})


if __name__ == "__main__":
    main()
