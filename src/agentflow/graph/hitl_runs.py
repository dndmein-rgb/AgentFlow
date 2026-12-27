"""Helpers to start, pause, resume, and decide HITL runs on a thread."""

from typing import Any, cast

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from agentflow.graph.hitl import ApprovalQuestion, ApprovalResponse, HitlGraph, HitlState


def _config(thread_id: str) -> RunnableConfig:
    """Build the run config that selects a thread.

    Args:
        thread_id: Thread to read or write.

    Returns:
        A RunnableConfig with the thread_id set.
    """
    return {"configurable": {"thread_id": thread_id}}


def start_hitl(graph: HitlGraph, thread_id: str, request: str) -> None:
    """Start a run. It stops at the approval interrupt.

    Args:
        graph: Compiled HITL pipeline with a checkpointer.
        thread_id: Thread to create.
        request: The user's request text.
    """
    initial: HitlState = {
        "request": request,
        "note": None,
        "draft": None,
        "revision": 0,
        "decision": None,
        "completed": [],
        "report_path": None,
        "thread_id": thread_id,
    }
    graph.invoke(initial, config=_config(thread_id))


def decide(graph: HitlGraph, thread_id: str, response: ApprovalResponse) -> HitlState:
    """Answer a pending approval and run until the next pause or the end.

    Args:
        graph: Compiled HITL pipeline with the same checkpointer as start.
        thread_id: Thread that is paused.
        response: The human's action and optional note.

    Returns:
        The state after the run stops.
    """
    # Command[Any]: a bare Command(...) infers Command[Unknown], which makes
    # invoke() partially unknown under strict pyright.
    resume: Command[Any] = Command(resume=response)
    result = graph.invoke(resume, config=_config(thread_id))
    return cast(HitlState, result)


def pending_question(graph: HitlGraph, thread_id: str) -> ApprovalQuestion | None:
    """Return the approval question waiting on a thread, or None.

    Args:
        graph: Compiled HITL pipeline.
        thread_id: Thread to inspect.

    Returns:
        The question payload, or None if nothing is waiting.
    """
    snapshot = graph.get_state(_config(thread_id))
    for task in snapshot.tasks:
        for interrupt_item in task.interrupts:
            return cast(ApprovalQuestion, interrupt_item.value)
    return None