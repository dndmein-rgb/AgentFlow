"""State schema for the LangGraph pipeline.

LangGraph reads the Annotated metadata on each field to pick a reducer.
Fields without metadata are replaced on every update. The trace field is
annotated with operator.add, so each update appends to it.
"""

import operator
from typing import Annotated, TypedDict

from agentflow.schemas import TaskClassification


class LGState(TypedDict):
    """Full state for one request. Every node reads from this."""

    request: str
    classification: TaskClassification | None
    draft: str | None
    answer: str | None
    trace: Annotated[list[str],operator.add]

class LGUpdate(TypedDict, total=False):
    """A partial update returned by a node. Missing keys are left unchanged."""

    classification: TaskClassification | None
    draft: str | None
    answer: str | None
    trace: list[str]

def initial_lg_state(request: str) -> LGState:
    """Build the starting state for one request.

    Args:
        request: The user's request text.

    Returns:
        An LGState with optional fields empty and an empty trace.
    """
    return LGState(
        request=request,
        classification=None,
        draft=None,
        answer=None,
        trace=[],
    )