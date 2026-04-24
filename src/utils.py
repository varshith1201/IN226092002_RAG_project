"""
Shared utilities for formatting, display, and common helpers.
"""

import uuid
import textwrap


def new_session_id() -> str:
    """Generate a short, URL-safe session identifier."""
    return uuid.uuid4().hex[:12]


def new_thread_id() -> str:
    """Generate a unique thread ID for a graph invocation."""
    return uuid.uuid4().hex[:16]


def format_sources(sources: list[dict]) -> str:
    """Pretty-print source citations for terminal or chat display."""
    if not sources:
        return ""
    lines = ["\n📄 Sources:"]
    for i, s in enumerate(sources, 1):
        lines.append(
            f"  [{i}] {s.get('source', '?')} — "
            f"page {s.get('page', '?')} "
            f"(relevance: {s.get('score', 0):.0%})"
        )
    return "\n".join(lines)


def truncate(text: str, max_len: int = 200) -> str:
    """Shorten text for preview display."""
    if len(text) <= max_len:
        return text
    return textwrap.shorten(text, width=max_len, placeholder="…")


def confidence_badge(score: float) -> str:
    """Return an emoji badge for a confidence score."""
    if score >= 0.8:
        return "🟢 High"
    if score >= 0.65:
        return "🟡 Medium"
    if score >= 0.4:
        return "🟠 Low"
    return "🔴 Very Low"
