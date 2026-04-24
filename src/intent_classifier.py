"""
Intent Classifier
Uses the LLM to classify customer queries into predefined intent categories.
Falls back gracefully if JSON parsing fails.
"""

import json
from langchain_core.prompts import ChatPromptTemplate
from src.llm_engine import get_llm


CLASSIFICATION_PROMPT = """\
Classify the following customer query into exactly ONE of these categories:

- GENERAL_INQUIRY: General questions about products, services, features, pricing, or policies
- TECHNICAL_ISSUE: Technical problems, bugs, errors, or troubleshooting requests
- COMPLAINT: Negative feedback, dissatisfaction, frustration, or demands for resolution
- ACCOUNT_SPECIFIC: Requests involving personal account data, billing history, or account changes
- OUT_OF_SCOPE: Questions completely unrelated to customer support

Respond with ONLY a JSON object — no markdown fences, no explanation:
{{"intent": "<CATEGORY>", "reasoning": "<one-line explanation>"}}

Customer query: {query}"""


VALID_INTENTS = [
    "GENERAL_INQUIRY",
    "TECHNICAL_ISSUE",
    "COMPLAINT",
    "ACCOUNT_SPECIFIC",
    "OUT_OF_SCOPE",
]


def classify_intent(query: str) -> dict:
    """
    Return {"intent": "...", "reasoning": "..."}.
    Robust to malformed LLM output.
    """
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages(
        [("human", CLASSIFICATION_PROMPT)]
    )
    chain = prompt | llm

    try:
        response = chain.invoke({"query": query})
        content = response.content.strip()

        # Strip markdown code fences if present
        if content.startswith("```"):
            content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

        result = json.loads(content)

        if result.get("intent") in VALID_INTENTS:
            return result
    except (json.JSONDecodeError, Exception):
        pass

    # Fallback: scan raw text for a known intent keyword
    if hasattr(response, "content"):
        upper = response.content.upper()
        for intent in VALID_INTENTS:
            if intent in upper:
                return {"intent": intent, "reasoning": "Extracted from raw response"}

    return {"intent": "GENERAL_INQUIRY", "reasoning": "Default fallback"}
