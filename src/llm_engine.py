"""
LLM Engine
Wraps Groq's ultra-fast inference API behind a clean interface.
Prompt template enforces grounded, context-only answers.
"""

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from config import GROQ_API_KEY, GROQ_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS


def get_llm() -> ChatGroq:
    """Return a configured Groq chat model."""
    if not GROQ_API_KEY:
        raise EnvironmentError(
            "GROQ_API_KEY is not set. "
            "Get a free key at https://console.groq.com and add it to .env"
        )
    return ChatGroq(
        api_key=GROQ_API_KEY,
        model=GROQ_MODEL,
        temperature=LLM_TEMPERATURE,
        max_tokens=LLM_MAX_TOKENS,
    )


SYSTEM_PROMPT = """\
You are a professional customer support assistant. Your job is to help
customers by answering their questions using ONLY the provided context.

Rules:
1. Base your answer strictly on the context below. Do NOT invent facts.
2. If the context is insufficient, clearly state what you can and cannot answer.
3. Be concise, professional, and empathetic.
4. When relevant, reference the source section or page.
5. If the question is completely outside the context, say so politely.

Context:
{context}

Conversation history:
{chat_history}"""


def generate_response(
    query: str,
    context: str,
    chat_history: str = "",
) -> str:
    """Build a prompt from context + history and call the LLM."""
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{query}"),
        ]
    )
    chain = prompt | llm
    response = chain.invoke(
        {
            "query": query,
            "context": context,
            "chat_history": chat_history,
        }
    )
    return response.content
