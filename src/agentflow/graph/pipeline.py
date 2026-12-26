"""The classify, route, answer, finalize pipeline built with LangGraph.

Graph:  START -> classify -> (direct | tools) -> finalize -> END

The model-backed work is injected as functions, the same as Phase 5.
That lets tests use fakes and scripts use Gemini.

LangGraph's invoke/stream overloads are only partially typed. The
run_once() wrapper is the one place that narrows those results to LGState,
so the rest of the code can stay strictly typed.
"""

from collections.abc import Callable, Iterator
from typing import Any, cast

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agentflow.graph.state import LGState, LGUpdate, initial_lg_state
from agentflow.schemas import TaskClassification

Classify = Callable[[str], TaskClassification]
Answer = Callable[[str], str]

CLASSIFY = "classify"
DIRECT = "direct"
TOOLS = "tools"
FINALIZE = "finalize"

GRAPH_RECURSION_LIMIT = 10

LGGraph = CompiledStateGraph[LGState, None, LGState, LGState]


def build_lg_pipeline(
    *,
    classify: Classify,
    direct_answer: Answer,
    tool_answer: Answer,
) -> LGGraph:
    """Build and compile the LangGraph version of the pipeline.

    Args:
        classify: Maps request text to a TaskClassification.
        direct_answer: Answers requests that need no tools.
        tool_answer: Answers requests that need tools.

    Returns:
        A compiled graph. Run it with run_once() so the config and the
        result type are handled in one place.
    """

    def classify_node(state: LGState) -> LGUpdate:
        return {"classification": classify(state["request"]), "trace": [CLASSIFY]}

    def direct_node(state: LGState) -> LGUpdate:
        return {"draft": direct_answer(state["request"]), "trace": [DIRECT]}

    def tools_node(state: LGState) -> LGUpdate:
        return {"draft": tool_answer(state["request"]), "trace": [TOOLS]}

    def finalize_node(state: LGState) -> LGUpdate:
        return {"answer": state["draft"], "trace": [FINALIZE]}

    def route_after_classify(state: LGState) -> str:
        classification = state["classification"]
        if classification is None:
            raise RuntimeError("routing reached before classification")
        return TOOLS if classification.requires_tools else DIRECT

    builder: StateGraph[LGState, None, LGState, LGState] = StateGraph(LGState)

    builder.add_node(CLASSIFY, classify_node)
    builder.add_node(DIRECT, direct_node)
    builder.add_node(TOOLS, tools_node)
    builder.add_node(FINALIZE, finalize_node)

    builder.add_edge(START, CLASSIFY)
    builder.add_conditional_edges(CLASSIFY, route_after_classify, {DIRECT: DIRECT, TOOLS: TOOLS})
    builder.add_edge(DIRECT, FINALIZE)
    builder.add_edge(TOOLS, FINALIZE)
    builder.add_edge(FINALIZE, END)

    return builder.compile()


def run_config() -> RunnableConfig:
    """Return the run config that sets the graph's step limit.

    Returns:
        A RunnableConfig with recursion_limit set to GRAPH_RECURSION_LIMIT.
    """
    return {"recursion_limit": GRAPH_RECURSION_LIMIT}


def run_once(graph: LGGraph, request: str) -> LGState:
    """Run the graph once for a request and return the final state.

    This is the only place that touches LangGraph's partially typed
    invoke(). The cast states the runtime shape: with the default stream
    mode, invoke() returns the state as LGState.

    Args:
        graph: A compiled pipeline from build_lg_pipeline.
        request: The user's request text.

    Returns:
        The final LGState after the graph reaches END.
    """
    return cast(LGState, graph.invoke(initial_lg_state(request), config=run_config()))

def stream_updates(graph: LGGraph, request: str) -> Iterator[dict[str, Any]]:
    """Yield one update per node as the graph runs.

    Each item maps a node name to the partial state that node returned.
    The cast is needed because LangGraph's stream() overloads are only
    partially typed. With stream_mode="updates", each item is a dict.

    Args:
        graph: A compiled pipeline from build_lg_pipeline.
        request: The user's request text.

    Yields:
        A dict from node name to that node's partial update.
    """
    return cast(
        Iterator[dict[str, Any]],
        graph.stream(
            initial_lg_state(request),
            config=run_config(),
            stream_mode="updates",
        ),
    )
