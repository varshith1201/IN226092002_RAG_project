# RAG Customer Support Assistant

A production-grade **Retrieval-Augmented Generation (RAG)** system built with **LangGraph**, **ChromaDB**, **Groq (Llama 3.3 70B)**, and **Streamlit**.

Users upload PDF documents, the system ingests and embeds them in real time, and a LangGraph-powered workflow answers questions grounded in the uploaded content — with automatic **Human-in-the-Loop (HITL) escalation** when confidence is low or the query requires human attention.

---

## Folder Structure

```
RAG_project/
├── app.py                        # Streamlit web UI
├── cli.py                        # Terminal (CLI) interface
├── ingest.py                     # Standalone ingestion script
├── config.py                     # All configuration & constants
├── generate_sample_pdf.py        # Creates sample knowledge_base.pdf
├── requirements.txt              # Python dependencies
├── .env.example                  # Environment variable template
├── README.md                     # This file
│
├── src/                          # Core modules
│   ├── __init__.py
│   ├── document_processor.py     # PDF loading & chunking
│   ├── embedding_manager.py      # HuggingFace embedding singleton
│   ├── vector_store.py           # ChromaDB session-isolated storage
│   ├── retriever.py              # Similarity search + confidence scoring
│   ├── llm_engine.py             # Groq LLM wrapper + prompt template
│   ├── intent_classifier.py      # LLM-based intent classification
│   ├── graph_workflow.py         # LangGraph StateGraph (6 nodes)
│   ├── hitl_manager.py           # HITL escalation ticket manager
│   └── utils.py                  # Helpers (IDs, formatting, badges)
│
├── data/
│   ├── knowledge_base.pdf        # Sample PDF (generated)
│   └── sessions/                 # Per-session ChromaDB stores
│       └── <session_id>/
│           └── chroma_db/
│
└── docs/
    ├── HLD.md                    # High-Level Design document
    ├── LLD.md                    # Low-Level Design document
    └── Technical_Documentation.md
```

---

## Quick Start

### 1. Clone / navigate to the project

```bash
cd C:\Users\varshith\OneDrive\Desktop\RAG_project
```

### 2. Create a virtual environment

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up your Groq API key

1. Go to [console.groq.com](https://console.groq.com) and sign up (free).
2. Generate an API key from the dashboard.
3. Create a `.env` file:

```bash
copy .env.example .env
# Then edit .env and paste your key
```

### 5. Generate the sample PDF (optional)

```bash
python generate_sample_pdf.py
```

### 6. Launch the Streamlit app

```bash
streamlit run app.py
```

### 7. Or use the CLI

```bash
python cli.py                          # interactive REPL
python cli.py data/knowledge_base.pdf  # pre-load a PDF
```

---

## Sample Run Flow

```
┌──────────────┐
│   User       │  ──► Upload PDF(s) via sidebar
└──────┬───────┘
       │
       ▼
┌──────────────────────────────────────────────────────┐
│  Document Ingestion Pipeline                         │
│  PDF → PyPDFLoader → RecursiveCharacterTextSplitter  │
│  → HuggingFace Embeddings → ChromaDB (session-scoped)│
└──────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────┐
│   User       │  ──► "How do I reset my password?"
└──────┬───────┘
       │
       ▼
┌──────────────────────────────────────────────────────┐
│  LangGraph Workflow                                  │
│                                                      │
│  1. classify_node  → TECHNICAL_ISSUE                 │
│  2. retrieve_node  → top-5 chunks (confidence: 0.82) │
│  3. evaluate_node  → confidence OK ✅                │
│  4. generate_node  → LLM generates grounded answer   │
│  5. response_node  → format + return                 │
└──────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────┐
│   User       │  ◄── "To reset your password: 1) Click
│              │       'Forgot Password'... [Source: p.4]"
└──────────────┘
```

### Escalation flow (HITL):
```
User: "I'm furious! Your service charged me twice and nobody is responding!"
       │
  classify_node → COMPLAINT (escalation intent)
       │
  escalation_node → interrupt() — graph PAUSES
       │
  ⚠️ UI shows escalation panel:
     • Customer query
     • Intent: COMPLAINT
     • Reason: "Query classified as COMPLAINT — requires human attention"
       │
  Human agent types response → graph RESUMES
       │
  response_node → "[Agent Response] I sincerely apologize..."
```

---

## Sample User Questions

Try these queries after uploading the sample `knowledge_base.pdf`:

| # | Question | Expected Behavior |
|---|----------|-------------------|
| 1 | "What are the pricing tiers?" | ✅ Direct answer from Section 2 |
| 2 | "How do I fix slow performance?" | ✅ Troubleshooting steps from Section 3 |
| 3 | "Can I get a refund?" | ✅ Refund policy from Section 6 |
| 4 | "What encryption does TechFlow use?" | ✅ Security details from Section 7 |
| 5 | "I want to cancel and delete all my data" | ⚠️ May escalate (ACCOUNT_SPECIFIC) |
| 6 | "Your product is terrible and I want my money back!" | ⚠️ Escalates (COMPLAINT) |
| 7 | "What's the weather today?" | ⚠️ OUT_OF_SCOPE — low confidence escalation |
| 8 | "How do I enable 2FA?" | ✅ Account management from Section 5 |
| 9 | "Show me my billing history" | ⚠️ Escalates (ACCOUNT_SPECIFIC) |
| 10 | "What integrations do you support?" | ✅ From troubleshooting/features |

---

## How PDF Isolation Works (Per Session / Workspace)

> **Every Streamlit browser tab gets its own isolated knowledge base.**

### How it works:

1. **Session ID**: When a user opens the Streamlit app, a unique `session_id` (12-char hex) is generated and stored in `st.session_state`. This ID is unique per browser tab.

2. **Isolated ChromaDB Collection**: All uploaded PDFs for that session are embedded and stored in a **session-scoped ChromaDB collection**:
   ```
   data/sessions/<session_id>/chroma_db/
   ```
   The collection is named `session_<session_id>`.

3. **No Cross-Session Leakage**: When querying, the retriever only searches the collection belonging to the current `session_id`. Documents uploaded in one tab/session are **completely invisible** to other sessions.

4. **Lifecycle**: Session data persists on disk (inside `data/sessions/`) so it survives page refreshes within the same session. The "Reset Session" button in the sidebar generates a new `session_id`, effectively starting fresh.

5. **CLI Sessions**: The CLI (`cli.py`) also generates a unique session ID per run, providing the same isolation.

### Why this design?

- **Multi-tenancy ready**: Different users/tabs never see each other's documents.
- **Dynamic knowledge base**: Users upload their own PDFs — the system adapts instantly.
- **Clean separation**: Each session's vector store can be independently created, queried, or deleted.

---

## Technology Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| LLM | Groq (Llama 3.3 70B) | Fastest inference, free tier, excellent reasoning |
| Embeddings | all-MiniLM-L6-v2 | Local, fast, no API key, 384-dim vectors |
| Vector DB | ChromaDB | Lightweight, embedded, persistent, open-source |
| Workflow | LangGraph (StateGraph) | Graph-based control flow, native HITL via `interrupt()` |
| Chunking | RecursiveCharacterTextSplitter | Semantic-aware splitting, respects paragraph/sentence boundaries |
| Web UI | Streamlit | Rapid prototyping, native chat widgets, session state |
| CLI | Rich | Beautiful terminal output with panels and colors |

---

## Architecture

```
                    ┌─────────────────────┐
                    │   Streamlit / CLI   │
                    │    (User Interface) │
                    └─────────┬───────────┘
                              │
                    ┌─────────▼───────────┐
                    │  LangGraph Engine   │
                    │  (StateGraph + HITL)│
                    └─────────┬───────────┘
                              │
            ┌─────────────────┼─────────────────┐
            │                 │                 │
   ┌────────▼──────┐  ┌──────▼───────┐  ┌──────▼───────┐
   │Intent Classifier│  │  Retriever   │  │  LLM Engine  │
   │  (Groq LLM)   │  │(ChromaDB+HF) │  │  (Groq LLM)  │
   └───────────────┘  └──────┬───────┘  └──────────────┘
                              │
                    ┌─────────▼───────────┐
                    │   Document Pipeline  │
                    │ PDF→Chunk→Embed→Store│
                    └─────────────────────┘
```

---


