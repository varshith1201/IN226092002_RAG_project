"""
RAG Customer Support Assistant — Streamlit Web Interface

Run:  streamlit run app.py
"""

import streamlit as st
from langgraph.types import Command

from src.document_processor import load_pdf_from_bytes, chunk_documents
from src.vector_store import add_documents, get_collection_stats
from src.graph_workflow import build_graph, GraphState
from src.hitl_manager import HITLManager
from src.utils import (
    new_session_id,
    new_thread_id,
    format_sources,
    confidence_badge,
)

# ── Page config ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Support Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp {
        max-width: 1200px;
        margin: 0 auto;
    }
    .escalation-box {
        background: linear-gradient(135deg, #fff3cd 0%, #ffeeba 100%);
        border-left: 4px solid #ffc107;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        color: #333;
    }
    .source-chip {
        display: inline-block;
        background: #e8f4fd;
        color: #1976d2;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.82rem;
        margin: 2px 4px;
    }
    .confidence-bar {
        height: 6px;
        border-radius: 3px;
        margin-top: 4px;
    }
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
    div[data-testid="stSidebar"] .stMarkdown p,
    div[data-testid="stSidebar"] .stMarkdown li,
    div[data-testid="stSidebar"] .stMarkdown h1,
    div[data-testid="stSidebar"] .stMarkdown h2,
    div[data-testid="stSidebar"] .stMarkdown h3 {
        color: #e0e0e0;
    }
</style>
""", unsafe_allow_html=True)


# ── Session state init ──────────────────────────────────────────────────

def init_session():
    defaults = {
        "session_id": new_session_id(),
        "chat_history": [],
        "graph": build_graph(),
        "hitl_mgr": HITLManager(),
        "pending_escalation": False,
        "escalation_thread": None,
        "escalation_payload": None,
        "ingested_files": [],
        "total_chunks": 0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

init_session()

# ── Sidebar: PDF upload & stats ─────────────────────────────────────────

with st.sidebar:
    st.markdown("## 📚 Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload PDF(s)",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or more PDFs to build the knowledge base for this session.",
    )

    if uploaded_files:
        new_files = [
            f for f in uploaded_files
            if f.name not in st.session_state.ingested_files
        ]
        if new_files:
            with st.spinner(f"Processing {len(new_files)} PDF(s)…"):
                for uf in new_files:
                    docs = load_pdf_from_bytes(uf.read(), uf.name)
                    chunks = chunk_documents(docs)
                    add_documents(chunks, st.session_state.session_id)
                    st.session_state.ingested_files.append(uf.name)
                    st.session_state.total_chunks += len(chunks)

            st.success(f"✅ Ingested {len(new_files)} file(s)")

    # Stats
    stats = get_collection_stats(st.session_state.session_id)
    st.markdown("---")
    st.markdown("### 📊 Session Stats")
    col1, col2 = st.columns(2)
    col1.metric("Files", len(st.session_state.ingested_files))
    col2.metric("Chunks", st.session_state.total_chunks)

    if st.session_state.ingested_files:
        with st.expander("Uploaded files"):
            for fname in st.session_state.ingested_files:
                st.markdown(f"- 📄 {fname}")

    st.markdown("---")
    st.markdown("### ⚙️ Session")
    st.caption(f"ID: `{st.session_state.session_id}`")
    if st.button("🗑️ Reset Session", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()


# ── Main chat area ──────────────────────────────────────────────────────

st.markdown("# 🤖 RAG Customer Support Assistant")
st.caption(
    "Upload a PDF in the sidebar, then ask questions. "
    "The assistant answers from your documents using RAG + LangGraph."
)

# Render chat history
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📄 Sources"):
                for s in msg["sources"]:
                    st.markdown(
                        f'<span class="source-chip">'
                        f'{s["source"]} · p.{s["page"]} · {s["score"]:.0%}'
                        f'</span>',
                        unsafe_allow_html=True,
                    )
        if msg.get("confidence") is not None and msg["role"] == "assistant":
            st.caption(f"Confidence: {confidence_badge(msg['confidence'])}")
        if msg.get("intent"):
            st.caption(f"Intent: `{msg['intent']}`")


# ── HITL Escalation Panel ───────────────────────────────────────────────

if st.session_state.pending_escalation:
    payload = st.session_state.escalation_payload
    st.markdown("---")
    st.markdown(
        '<div class="escalation-box">'
        "<strong>⚠️ Escalation Required — Human Agent Input Needed</strong>"
        "</div>",
        unsafe_allow_html=True,
    )

    col_info, col_action = st.columns([2, 1])

    with col_info:
        st.markdown(f"**Customer Query:** {payload.get('query', '')}")
        st.markdown(f"**Intent:** `{payload.get('intent', 'N/A')}`")
        st.markdown(f"**Reason:** {payload.get('reason', 'N/A')}")
        st.markdown(
            f"**Confidence:** {confidence_badge(payload.get('confidence', 0))}"
        )
        if payload.get("context"):
            with st.expander("Retrieved context (preview)"):
                for i, c in enumerate(payload["context"][:3], 1):
                    st.text(f"[{i}] {c[:300]}…" if len(c) > 300 else f"[{i}] {c}")

    with col_action:
        human_input = st.text_area(
            "Agent response",
            placeholder="Type the response to send to the customer…",
            key="hitl_input",
        )
        if st.button("✅ Send Agent Response", type="primary", use_container_width=True):
            if human_input.strip():
                # Resume the graph
                thread_id = st.session_state.escalation_thread
                config = {"configurable": {"thread_id": thread_id}}
                graph = st.session_state.graph

                result = graph.invoke(
                    Command(resume=human_input.strip()),
                    config=config,
                )

                response_text = result.get("response", human_input.strip())

                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": response_text,
                        "confidence": result.get("confidence"),
                        "sources": result.get("context_sources", []),
                        "intent": result.get("intent", ""),
                    }
                )

                st.session_state.pending_escalation = False
                st.session_state.escalation_thread = None
                st.session_state.escalation_payload = None
                st.session_state.hitl_mgr.clear(thread_id)
                st.rerun()
            else:
                st.warning("Please type a response before sending.")


# ── Chat input ──────────────────────────────────────────────────────────

if prompt := st.chat_input(
    "Ask a question about your uploaded documents…",
    disabled=st.session_state.pending_escalation,
):
    if not st.session_state.ingested_files:
        st.warning("⚠️ Please upload at least one PDF in the sidebar first.")
    else:
        # Show user message
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Invoke the graph
        thread_id = new_thread_id()
        config = {"configurable": {"thread_id": thread_id}}
        graph = st.session_state.graph

        initial_state: GraphState = {
            "query": prompt,
            "session_id": st.session_state.session_id,
            "chat_history": [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.chat_history[-10:]
            ],
        }

        with st.spinner("Thinking…"):
            result = graph.invoke(initial_state, config=config)

        # Check if the graph paused at an interrupt
        state_snapshot = graph.get_state(config)

        if state_snapshot.next:
            # Graph is paused — extract interrupt payload
            interrupt_payload = None
            for task in state_snapshot.tasks:
                if hasattr(task, "interrupts") and task.interrupts:
                    interrupt_payload = task.interrupts[0].value
                    break

            if interrupt_payload is None:
                interrupt_payload = {
                    "query": prompt,
                    "intent": result.get("intent", ""),
                    "reason": result.get("escalation_reason", "Unknown"),
                    "context": result.get("context_chunks", []),
                    "confidence": result.get("confidence", 0.0),
                }

            st.session_state.pending_escalation = True
            st.session_state.escalation_thread = thread_id
            st.session_state.escalation_payload = interrupt_payload
            st.session_state.hitl_mgr.create_escalation(
                thread_id, interrupt_payload
            )
            st.rerun()
        else:
            # Graph completed normally
            response_text = result.get("response", "No response generated.")
            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "content": response_text,
                    "confidence": result.get("confidence"),
                    "sources": result.get("context_sources", []),
                    "intent": result.get("intent", ""),
                }
            )
            st.rerun()
