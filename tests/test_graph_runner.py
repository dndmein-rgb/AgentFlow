"""Tests for the graph runner. They use fake functions, so no API calls are made."""

from typing import cast

import pytest

from agentflow.graph_runner.builder import StateGraph
from agentflow.graph_runner.errors import (
    GraphError,
    GraphRoutingError,
    GraphStepLimitExceeded,
    GraphValidationError,
)
from agentflow.graph_runner.pipeline import build_pipeline
from agentflow.graph_runner.runner import END
from agentflow.graph_runner.state import GraphState, StateUpdate, initial_state, merge
from agentflow.schemas import TaskClassification


def _classification(requires_tools: bool) -> TaskClassification:
    return TaskClassification(
        task_type="analysis" if requires_tools else "general",
        requires_tools=requires_tools,
        explanation="test",
    )


def _noop(state: GraphState) -> StateUpdate:
    return {}


def test_tool_route_runs_tools_then_finalize() -> None:
    graph = build_pipeline(
        classify=lambda _: _classification(True),
        direct_answer=lambda _: "direct",
        tool_answer=lambda _: "tool answer",
    ).compile()

    final = graph.invoke(initial_state("benchmark two sorts"))

    assert final["answer"] == "tool answer"
    assert final["trace"] == ["classify", "tools", "finalize"]


def test_direct_route_skips_tools() -> None:
    graph = build_pipeline(
        classify=lambda _: _classification(False),
        direct_answer=lambda _: "direct answer",
        tool_answer=lambda _: "tool answer",
    ).compile()

    final = graph.invoke(initial_state("capital of France"))

    assert final["answer"] == "direct answer"
    assert final["trace"] == ["classify", "direct", "finalize"]


def test_merge_keeps_fields_the_update_does_not_mention() -> None:
    state = initial_state("hello")

    updated = merge(state, {"draft": "a draft"})

    assert updated["request"] == "hello"
    assert updated["draft"] == "a draft"


def test_trace_appends_instead_of_replacing() -> None:
    state = merge(initial_state("x"), {"trace": ["a"]})
    state = merge(state, {"trace": ["b"]})

    assert state["trace"] == ["a", "b"]


def test_unknown_state_key_is_rejected() -> None:
    bogus = cast(StateUpdate, {"bogus": 1})

    with pytest.raises(GraphError, match="unknown state key"):
        merge(initial_state("x"), bogus)


def test_cycle_stops_at_step_limit() -> None:
    graph = StateGraph()
    graph.add_node("loop", _noop)
    graph.set_entry("loop")
    graph.add_edge("loop", "loop")

    with pytest.raises(GraphStepLimitExceeded):
        graph.compile(max_steps=3).invoke(initial_state("x"))


def test_router_with_unknown_key_raises() -> None:
    graph = StateGraph()
    graph.add_node("start", _noop)
    graph.set_entry("start")
    graph.add_conditional_edges("start", lambda _: "nowhere", {"somewhere": END})

    with pytest.raises(GraphRoutingError):
        graph.compile().invoke(initial_state("x"))


def test_compile_rejects_missing_entry() -> None:
    graph = StateGraph()
    graph.add_node("a", _noop)
    graph.add_edge("a", END)

    with pytest.raises(GraphValidationError, match="entry"):
        graph.compile()


def test_compile_rejects_dangling_edge() -> None:
    graph = StateGraph()
    graph.add_node("a", _noop)
    graph.set_entry("a")
    graph.add_edge("a", "missing")

    with pytest.raises(GraphValidationError, match="unknown node 'missing'"):
        graph.compile()


def test_compile_rejects_node_without_outgoing_route() -> None:
    graph = StateGraph()
    graph.add_node("a", _noop)
    graph.set_entry("a")

    with pytest.raises(GraphValidationError, match="exactly one outgoing"):
        graph.compile()


def test_duplicate_node_name_is_rejected() -> None:
    graph = StateGraph()
    graph.add_node("a", _noop)

    with pytest.raises(GraphValidationError, match="duplicate"):
        graph.add_node("a", _noop)