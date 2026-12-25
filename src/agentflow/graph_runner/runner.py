"""Execution engine: runs a compiled graph node by node, following edges.

The runner owns three things: the current node, the step count, and the
loop that ends at END. Nodes and routers are plain functions it calls.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from agentflow.graph_runner.errors import GraphRoutingError, GraphStepLimitExceeded
from agentflow.graph_runner.state import GraphState, StateUpdate, merge

END = "__end__"

Node = Callable[[GraphState], StateUpdate]
Router = Callable[[GraphState], str]


@dataclass(frozen=True)
class ConditionalEdge:
    """After its source node runs, `router` returns a key and `targets` maps it to a node."""

    router: Router
    targets: Mapping[str, str]


class CompiledGraph:
    """A validated graph ready to run. Created by StateGraph.compile()."""

    def __init__(
        self,
        *,
        nodes: Mapping[str, Node],
        edges: Mapping[str, str],
        conditional: Mapping[str, ConditionalEdge],
        entry: str,
        max_steps: int,
    ) -> None:
        """Store the validated graph parts.

        Args:
            nodes: Node functions by name.
            edges: Plain edges, source name to target name.
            conditional: Conditional edges, source name to ConditionalEdge.
            entry: Name of the first node to run.
            max_steps: Maximum number of nodes one invoke() may run.
        """

        self._nodes = dict(nodes)
        self._edges = dict(edges)
        self._conditional = dict(conditional)
        self._entry = entry
        self._max_steps = max_steps

    def invoke(self, state: GraphState) -> GraphState:
        """Run the graph from the entry node until END.

        After each node, its update is merged into the state, and the node's
        name is appended to the trace. The next node comes from a plain edge
        or from a router.

        Args:
            state: Starting state, usually from initial_state().

        Returns:
            The final state after reaching END.

        Raises:
            GraphStepLimitExceeded: If more than max_steps nodes run without reaching END.
            GraphRoutingError: If a router returns a key with no target.
        """

        current = self._entry
        steps = 0

        while current != END:
            if steps >= self._max_steps:
                raise GraphStepLimitExceeded(self._max_steps)

            steps += 1
            update = self._nodes[current](state)
            state = merge(state, update)
            state = merge(state, {"trace": [current]})
            current = self._next_node(current, state)

        return state

    def _next_node(self, current: str, state: GraphState) -> str:
        """Return the name of the node that runs after `current`.

        Args:
            current: The node that just finished.
            state: State after that node's update, which routers may read.

        Returns:
            The next node name, or END.

        Raises:
            GraphRoutingError: If a router returns a key that has no target.
        """
        if current in self._edges:
            return self._edges[current]

        conditional = self._conditional[current]
        key = conditional.router(state)

        if key not in conditional.targets:
            raise GraphRoutingError(f"router after '{current}' returned unknown key '{key}'")
        return conditional.targets[key]
