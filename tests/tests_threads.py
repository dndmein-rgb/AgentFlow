"""Tests for thread isolation, resume, and history.

They use an in-memory saver and fake model functions, so no API calls are made.
"""

from langgraph.checkpoint.memory import InMemorySaver

from agentflow.graph.pipeline import build_lg_pipeline
from agentflow.graph.threads import (
    resume_thread,
    start_thread,
    thread_history,
    thread_snapshot,
)
from agentflow.schemas import TaskClassification


def _classification(requires_tools: bool) -> TaskClassification:
    return TaskClassification(
        task_type="analysis" if requires_tools else "general",
        requires_tools=requires_tools,
        explanation="test",
    )


def _graph(requires_tools: bool, pause: bool = True):  # type: ignore[no-untyped-def]
    return build_lg_pipeline(
        classify=lambda _: _classification(requires_tools),
        direct_answer=lambda _: "direct answer",
        tool_answer=lambda _: "tool answer",
        checkpointer=InMemorySaver(),
        pause_before_tools=pause,
    )


def test_tools_route_pauses_then_resumes_to_the_same_answer() -> None:
    graph = _graph(requires_tools=True)

    paused = start_thread(graph, "A", "benchmark two sorts")
    assert paused is None
    assert list(thread_snapshot(graph, "A").next) == ["tools"]

    final = resume_thread(graph, "A")
    assert final is not None
    assert final["answer"] == "tool answer"
    assert final["trace"] == ["classify", "tools", "finalize"]


def test_direct_route_does_not_pause() -> None:
    graph = _graph(requires_tools=False)

    final = start_thread(graph, "A", "capital of France")

    assert final is not None
    assert final["trace"] == ["classify", "direct", "finalize"]


def test_threads_are_isolated() -> None:
    graph = _graph(requires_tools=True)

    start_thread(graph, "A", "first request")

    assert list(thread_snapshot(graph, "A").next) == ["tools"]
    assert thread_snapshot(graph, "B").values == {}


def test_history_lists_every_checkpoint() -> None:
    graph = _graph(requires_tools=True)

    start_thread(graph, "A", "benchmark two sorts")
    resume_thread(graph, "A")

    history = list(thread_history(graph, "A"))
    assert len(history) > 1
    assert history[0].values["answer"] == "tool answer"


def test_resume_without_a_pause_is_safe() -> None:
    graph = _graph(requires_tools=False)

    start_thread(graph, "A", "capital of France")
    final = resume_thread(graph, "A")

    assert final is not None
    assert final["answer"] == "direct answer"