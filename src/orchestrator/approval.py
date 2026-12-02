"""Human-in-the-loop approval for high-risk tool calls.

When the next step needs approval, the act node pauses the graph with
LangGraph's `interrupt(...)`, sending out an approval request. The run's state
is already saved by the checkpointer, so the process can exit. Later, anyone
with the thread id resumes it:

    graph.invoke(Command(resume={"call_id": ..., "approved": True, "by": "zak"}), config)

The decision is checked strictly, and it must name the exact call it approves
(`call_id`), so an approval meant for one action can't release another.
"""

import hashlib
import json

from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError

from orchestrator.state import ToolCall


class ApprovalError(Exception):
    """The resume value isn't a valid decision for the call that is waiting."""


class ApprovalDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_id: str
    approved: StrictBool          # "yes" or 1 is not an approval
    by: str = Field(min_length=1)  # who decided, recorded in the result
    note: str = ""


def call_id(call: ToolCall, attempt: int, thread_id: str = "") -> str:
    """A short fingerprint of one specific call: run, tool, arguments and attempt number."""
    blob = json.dumps({"thread": thread_id, "tool": call["tool"], "args": call.get("args", {}),
                       "attempt": attempt},
                      sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def approval_request(call: ToolCall, attempt: int, thread_id: str = "") -> dict:
    return {"call_id": call_id(call, attempt, thread_id), "tool": call["tool"], "args": call.get("args", {})}


def parse_decision(raw, expected_call_id: str) -> ApprovalDecision:
    try:
        decision = ApprovalDecision.model_validate(raw)
    except ValidationError as e:
        raise ApprovalError(f"invalid approval decision: {e.errors()[0]['msg']}") from None
    if decision.call_id != expected_call_id:
        raise ApprovalError(
            f"decision is for call {decision.call_id}, but call {expected_call_id} is waiting"
        )
    return decision
