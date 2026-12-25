"""StateGraph: the mutable builder you use to describe a graph.

Call add_node / add_edge / add_conditional_edges / set_entry in any order,
then compile() once. compile() checks the whole graph and returns a
CompiledGraph that can only run. Problems are reported before any model call.
"""

from collections.abc import Mapping

from agentflow.graph_runner.errors import GraphValidationError
from agentflow.graph_runner.runner import END, CompiledGraph, ConditionalEdge, Node, Router


class StateGraph:
    """Describe nodes and edges, then compile them into a runnable graph."""

    def __init__(self) -> None:
        """Create an empty graph with no nodes, edges, or entry point."""
        self._nodes: dict[str, Node] = {}
        self._edges: dict[str, str] = {}
        self._conditional: dict[str, ConditionalEdge] = {}
        self._entry: str | None = None

    def add_node(self, name: str, node: Node) -> None:
        """Register a node function under a name.

        Args:
            name: Unique node name. Must not be END.
            node: Function from state to a partial state update.

        Raises:
            GraphValidationError: If the name is reserved or already used.
        """

        if name == END:
            raise GraphValidationError(f"'{END}' is reserved")
        if name in self._nodes:
            raise GraphValidationError(f"duplicate node: '{name}'")

        self._nodes[name] = node

    def set_entry(self, name: str) -> None:
        """Choose the node that runs first.

        Args:
            name: Name of an existing node.
        """
        self._entry = name

    def add_edge(self, source: str, target: str) -> None:
        """Always route from `source` to `target`.

        Args:
            source: Node that has this outgoing edge.
            target: Node name or END.

        Raises:
            GraphValidationError: If `source` already has an outgoing edge.
        """
        self._check_no_outgoing(source)
        self._edges[source] = target

    def add_conditional_edges(
        self,
        source: str,
        router: Router,
        targets: Mapping[str, str],
    ) -> None:
        """Route from `source` to one of several targets, chosen by `router`.

        Args:
            source: Node that has this outgoing route.
            router: Function from state to a key in `targets`.
            targets: Map from router keys to node names or END.

        Raises:
            GraphValidationError: If `source` already has an outgoing edge.
        """
        self._check_no_outgoing(source)
        self._conditional[source] = ConditionalEdge(router=router, targets=dict(targets))

    def compile(self, max_steps: int = 10) -> CompiledGraph:
        """Validate the graph and return a runnable CompiledGraph.

        Args:
            max_steps: Upper bound on nodes run per invoke(). Stops cycles.

        Returns:
            A CompiledGraph.

        Raises:
            GraphValidationError: If the graph is incomplete or inconsistent.
        """
        self._validate()
        return CompiledGraph(
            nodes=self._nodes,
            edges=self._edges,
            conditional=self._conditional,
            entry=self._entry or "",
            max_steps=max_steps,
        )

    def _check_no_outgoing(self, source: str) -> None:
        """Reject a second outgoing route from the same node."""

        if source in self._edges or source in self._conditional:
            raise GraphValidationError(f"node '{source}' already has an outgoing route")

    def _validate(self) -> None:
        """Check every reference and every node's outgoing route."""
        if self._entry is None:
            raise GraphValidationError("no entry point; call set_entry()")
        if self._entry not in self._nodes:
            raise GraphValidationError(f"entry '{self._entry}' is not a node")

        known = set(self._nodes) | {END}

        for source, target in self._edges.items():
            if source not in self._nodes:
                raise GraphValidationError(f"edge from unknown node '{source}'")
            if target not in known:
                raise GraphValidationError(f"edge to unknown node '{target}'")

        for source, edge in self._conditional.items():
            if source not in self._nodes:
                raise GraphValidationError(f"conditional edge from unknown node '{source}'")
            for target in edge.targets.values():
                if target not in known:
                    raise GraphValidationError(f"conditional edge to unknown node '{target}'")

        for name in self._nodes:
            outgoing = int(name in self._edges) + int(name in self._conditional)
            if outgoing != 1:
                raise GraphValidationError(
                    f"node '{name}' needs exactly one outgoing route, found {outgoing}"
                )
