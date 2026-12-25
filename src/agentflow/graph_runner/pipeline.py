"""The Phase 3 pipeline expressed as a graph.

classify -> (direct | tools) -> finalize -> END

The model-backed work is passed in as functions, so the graph can be tested
with fakes and run with the real Gemini-backed functions.
"""

from collections.abc import Callable

from agentflow.graph_runner.builder import StateGraph
from agentflow.graph_runner.errors import GraphError
from agentflow.graph_runner.runner import END
from agentflow.graph_runner.state import GraphState, StateUpdate
from agentflow.schemas import TaskClassification

Classify = Callable[[str], TaskClassification]
Answer = Callable[[str], str]

CLASSIFY = "classify"
DIRECT = "direct"
TOOLS = "tools"
FINALIZE = "finalize"


def build_pipeline(
    *,
    classify: Classify,
    direct_answer: Answer,
    tool_answer: Answer,
) -> StateGraph:
    """Build the classify, route, answer, finalize graph.

    Args:
        classify: Maps request text to a TaskClassification.
        direct_answer: Answers requests that need no tools.
        tool_answer: Answers requests that need tools.

    Returns:
        An uncompiled StateGraph. Call .compile() before invoking.
    """

    def classify_node(state: GraphState) -> StateUpdate:
        return {"classification": classify(state["request"])}

    def direct_node(state: GraphState) -> StateUpdate:
        return {"draft": direct_answer(state["request"])}

    def tools_node(state: GraphState) -> StateUpdate:
        return {"draft": tool_answer(state["request"])}

    def finalize_node(state: GraphState) -> StateUpdate:
        draft = state["draft"]
        if draft is None:
            raise GraphError("finalize reached without a draft")
        return {"answer": draft}

    def route_after_classify(state: GraphState) -> str:
        classification = state["classification"]
        if classification is None:
            raise GraphError("routing reached before classification")
        return TOOLS if classification.requires_tools else DIRECT

    graph = StateGraph()

    graph.add_node(CLASSIFY, classify_node)
    graph.add_node(DIRECT, direct_node)
    graph.add_node(TOOLS, tools_node)
    graph.add_node(FINALIZE, finalize_node)

    graph.set_entry(CLASSIFY)

    graph.add_conditional_edges(CLASSIFY, route_after_classify, {DIRECT: DIRECT, TOOLS: TOOLS})
    graph.add_edge(DIRECT, FINALIZE)
    graph.add_edge(TOOLS, FINALIZE)
    graph.add_edge(FINALIZE, END)

    return graph
