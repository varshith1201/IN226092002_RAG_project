"""
Central configuration for the RAG Customer Support Assistant.
All tuneable parameters live here — no hardcoded values in modules.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# LLM — Groq
# ---------------------------------------------------------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "llama-3.3-70b-versatile"
LLM_TEMPERATURE = 0.3
LLM_MAX_TOKENS = 1024

# ---------------------------------------------------------------------------
# Document chunking
# ---------------------------------------------------------------------------
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
TOP_K = 5
CONFIDENCE_THRESHOLD = 0.35

# ---------------------------------------------------------------------------
# Embedding model (runs locally — no API key needed)
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# ---------------------------------------------------------------------------
# ChromaDB persistence
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
CHROMA_BASE_DIR = os.path.join(PROJECT_ROOT, "data", "sessions")

# ---------------------------------------------------------------------------
# Intent categories & escalation rules
# ---------------------------------------------------------------------------
INTENTS = {
    "GENERAL_INQUIRY": "General question about products or services",
    "TECHNICAL_ISSUE": "Technical problem requiring troubleshooting",
    "COMPLAINT": "Customer complaint or negative feedback",
    "ACCOUNT_SPECIFIC": "Account-specific query requiring personal data",
    "OUT_OF_SCOPE": "Query not related to the knowledge base",
}

ESCALATION_INTENTS = ["COMPLAINT", "ACCOUNT_SPECIFIC"]
