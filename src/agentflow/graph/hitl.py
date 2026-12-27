"""Human-in-the-loop pipeline: draft, wait for approval, then write once.

Graph:
    START -> draft -> approval --approve--> write -> END
                         |  \\--reject-----> END
                         \\----revise-----> draft

`approval` calls interrupt(). The run pauses there until a caller resumes it
with Command(resume=...). `write` is guarded by an operation ID that includes
the draft revision, so each approved version is written once and a retry
cannot duplicate it.
"""

from collections.abc import Callable
from operator import add
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict, cast

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from agentflow.graph.effects import write_report
from agentflow.graph.operations import is_done, operation_id

Draft = Callable[[str, str | None], str]
Decision = Literal["approve", "reject", "revise"]

REPORT_STEP = "write_report"
QUESTION = "Approve this draft?"
VALID_ACTIONS: frozenset[str] = frozenset({"approve", "reject", "revise"})


class HitlState(TypedDict):
    """State for one request that may need human approval.

    `completed` is annotated with operator.add so each write appends its
    operation ID instead of replacing the list.
    """

    request: str
    note: str | None
    draft: str | None
    revision: int
    decision: Decision | None
    completed: Annotated[list[str], add]
    report_path: str | None
    thread_id: str


class ApprovalResponse(TypedDict):
    """The value a caller sends with Command(resume=...)."""

    action: Decision
    note: str | None


class ApprovalQuestion(TypedDict):
    """The payload shown to a human while the run is paused."""

    question: str
    draft: str | None
    revision: int


# Defined once, where the graph is built. Other modules import this alias.
HitlGraph = CompiledStateGraph[HitlState, None, HitlState, HitlState]


def parse_response(value: object) -> ApprovalResponse:
    """Check that a resume value has the expected shape before using it.

    The resume value comes from outside the graph, so it is checked at
    runtime rather than trusted through a cast.

    Args:
        value: The raw value returned by interrupt().

    Returns:
        A validated ApprovalResponse.

    Raises:
        ValueError: If the value is not a dict with a known action.
    """
    if not isinstance(value, dict):
        raise ValueError(f"resume value must be a dict, got {type(value).__name__}")
    action = value.get("action")
    if not isinstance(action, str) or action not in VALID_ACTIONS:
        raise ValueError(f"unknown approval action: {action!r}")
    note = value.get("note")
    if note is not None and not isinstance(note, str):
        raise ValueError("note must be a string or None")
    return {"action": cast(Decision, action), "note": note}


def build_hitl_pipeline(
    *,
    draft: Draft,
    report_dir: Path,
    checkpointer: BaseCheckpointSaver[Any],
) -> HitlGraph:
    """Build and compile the approval pipeline.

    Args:
        draft: Function (request, revision_note) -> draft text.
        report_dir: Folder where approved reports are written.
        checkpointer: Saver used to persist the paused run.

    Returns:
        A compiled graph typed as HitlGraph.
    """

    def draft_node(state: HitlState) -> dict[str, Any]:
        # Each pass through draft is a new revision. Clear the note after use
        # so a later pass cannot reuse stale feedback.
        return {
            "draft": draft(state["request"], state["note"]),
            "revision": state["revision"] + 1,
            "decision": None,
            "note": None,
        }

    def approval_node(state: HitlState) -> dict[str, Any]:
        # First run: pauses here. Resume: interrupt() returns the caller's value.
        question: ApprovalQuestion = {
            "question": QUESTION,
            "draft": state["draft"],
            "revision": state["revision"],
        }
        response = parse_response(interrupt(question))
        return {"decision": response["action"], "note": response["note"]}

    def write_node(state: HitlState) -> dict[str, Any]:
        op = operation_id(state["thread_id"], REPORT_STEP, state["revision"])
        if is_done(state["completed"], op):
            return {}  # this revision was already written on an earlier attempt
        path = write_report(report_dir, op, state["draft"] or "")
        return {"completed": [op], "report_path": str(path)}

    def route_after_approval(state: HitlState) -> str:
        match state["decision"]:
            case "approve":
                return "write"
            case "revise":
                return "draft"
            case _:
                return END

    builder: StateGraph[HitlState, None, HitlState, HitlState] = StateGraph(HitlState)
    builder.add_node("draft", draft_node)
    builder.add_node("approval", approval_node)
    builder.add_node("write", write_node)

    builder.add_edge(START, "draft")
    builder.add_edge("draft", "approval")
    builder.add_conditional_edges(
        "approval",
        route_after_approval,
        {"write": "write", "draft": "draft", END: END},
    )
    builder.add_edge("write", END)

    return builder.compile(checkpointer=checkpointer)