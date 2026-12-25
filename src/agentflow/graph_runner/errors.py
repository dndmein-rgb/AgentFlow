"""Exceptions raised by the graph runner."""


class GraphError(Exception):
    """Base class for graph runner failures."""


class GraphValidationError(GraphError):
    """The graph definition is invalid. Raised by StateGraph.compile()."""


class GraphRoutingError(GraphError):
    """A router returned a key that has no matching target."""


class GraphStepLimitExceeded(GraphError):
    """The graph ran max_steps nodes without reaching END."""

    def __init__(self, max_steps: int) -> None:
        super().__init__(f"graph did not reach END within {max_steps} steps")
        self.max_steps = max_steps