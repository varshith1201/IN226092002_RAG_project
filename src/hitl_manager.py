"""
HITL Manager
Tracks escalation state across conversations.
Stores pending escalations so the UI can display and resolve them.
"""


class HITLManager:
    """Lightweight in-memory store for human-in-the-loop escalation tickets."""

    def __init__(self):
        self.pending_escalations: dict = {}

    def create_escalation(self, thread_id: str, payload: dict) -> dict:
        """Register a new escalation from a graph interrupt."""
        ticket = {
            "thread_id": thread_id,
            "query": payload.get("query", ""),
            "intent": payload.get("intent", ""),
            "reason": payload.get("reason", ""),
            "context_preview": payload.get("context", [])[:3],
            "confidence": payload.get("confidence", 0.0),
            "status": "pending",
            "human_response": None,
        }
        self.pending_escalations[thread_id] = ticket
        return ticket

    def resolve_escalation(self, thread_id: str, human_response: str) -> bool:
        """Mark an escalation as resolved with the human agent's answer."""
        if thread_id in self.pending_escalations:
            self.pending_escalations[thread_id]["status"] = "resolved"
            self.pending_escalations[thread_id]["human_response"] = human_response
            return True
        return False

    def get_escalation(self, thread_id: str) -> dict | None:
        return self.pending_escalations.get(thread_id)

    def has_pending(self, thread_id: str) -> bool:
        esc = self.pending_escalations.get(thread_id)
        return esc is not None and esc["status"] == "pending"

    def clear(self, thread_id: str):
        self.pending_escalations.pop(thread_id, None)

    def clear_all(self):
        self.pending_escalations.clear()
