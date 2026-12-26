"""Tests for the LangGraph pipeline. Fakes replace every model call."""

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph

from agentflow.graph.pipeline import GRAPH_RECURSION_LIMIT, build_lg_pipeline
from agentflow.graph.state import LGState, LGUpdate, initial_lg_state
from agentflow.schemas import TaskClassification


def _classification(requires_tools: bool) -> TaskClassification:
    return TaskClassification(
        task_type="analysis" if requires_tools else "general",
        requires_tools=requires_tools,
        explanation="test",
    )


def _config() -> RunnableConfig:
    return {"recursion_limit": GRAPH_RECURSION_LIMIT}


def test_tool_route_runs_tools_then_finalize() -> None:
    graph = build_lg_pipeline(
        classify=lambda _: _classification(True),
        direct_answer=lambda _: "direct",
        tool_answer=lambda _: "tool answer",
    )

    final = graph.invoke(initial_lg_state("benchmark two sorts"), config=_config())

    assert final["answer"] == "tool answer"
    assert final["trace"] == ["classify", "tools", "finalize"]


def test_direct_route_skips_tools() -> None:
    graph = build_lg_pipeline(
        classify=lambda _: _classification(False),
        direct_answer=lambda _: "direct answer",
        tool_answer=lambda _: "tool answer",
    )

    final = graph.invoke(initial_lg_state("capital of France"), config=_config())

    assert final["answer"] == "direct answer"
    assert final["trace"] == ["classify", "direct", "finalize"]


def test_cycle_hits_recursion_limit() -> None:
    def loop(state: LGState) -> LGUpdate:
        return {"trace": ["loop"]}

    builder = StateGraph(LGState)
    builder.add_node("loop", loop)
    builder.add_edge(START, "loop")
    builder.add_edge("loop", "loop")
    graph = builder.compile()

    with pytest.raises(GraphRecursionError):
        graph.invoke(initial_lg_state("x"), config={"recursion_limit": 3})


def test_missing_node_for_route_fails_at_compile() -> None:
    builder = StateGraph(LGState)

    def noop(state: LGState) -> LGUpdate:
        return {}

    builder.add_node("a", noop)
    builder.add_edge(START, "a")
    builder.add_edge("a", END)
    builder.add_edge("missing", END)

    with pytest.raises(ValueError, match="missing"):
        builder.compile()
