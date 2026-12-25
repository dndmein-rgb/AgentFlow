"""Shared state for the graph runner.

GraphState is the full state. Nodes never edit it in place. A node returns a
StateUpdate (a partial dict), and merge() combines the update with the state
using one rule per field: replace by default, append for fields in APPEND_KEYS.
"""

from typing import TypedDict, cast

from agentflow.graph_runner.errors import GraphError
from agentflow.schemas import TaskClassification


class GraphState(TypedDict):
    """Everything the pipeline knows about one request."""

    request: str
    classification: TaskClassification | None
    draft: str | None
    answer: str | None
    trace: list[str]


class StateUpdate(TypedDict, total=False):
    """A partial update returned by a node. Missing keys mean "leave unchanged"."""

    request: str
    classification: TaskClassification | None
    draft: str | None
    answer: str | None
    trace: list[str]


STATE_KEYS: frozenset[str] = frozenset(GraphState.__annotations__)

# Fields whose updates are appended to the existing list instead of replacing it.
APPEND_KEYS: frozenset[str] = frozenset({"trace"})


def initial_state(request: str) -> GraphState:
    """Build the starting state for one request.

    Args:
        request: The user's request text.

    Returns:
        A GraphState with every optional field empty and an empty trace.
    """
    return GraphState(
        request=request,
        classification=None,
        draft=None,
        answer=None,
        trace=[],
    )


def merge(state: GraphState, update: StateUpdate) -> GraphState:
    """Apply a partial update to a state and return the new state.

    The input state is not modified. Unknown keys are rejected, because a
    misspelled key would otherwise be silently dropped.

    Args:
        state: The current state.
        update: Keys to change. Keys not present are left alone.

    Returns:
        A new GraphState with the update applied.

    Raises:
        GraphError: If the update contains a key that is not in GraphState.
    """

    data: dict[str, object] = dict(state)

    for key, value in update.items():
        if key not in STATE_KEYS:
            raise GraphError(f"node returned unknown state key: '{key}'")

        if key in APPEND_KEYS:
            data[key] = [*cast(list[str], data[key]), *cast(list[str], value)]
        else:
            data[key] = value

    return cast(GraphState, data)


