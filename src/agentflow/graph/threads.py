"""Thread-aware helpers: start a run, resume it, and read its checkpoint history.

A thread is identified by thread_id. Every call with the same thread_id shares
checkpoints. Calls with a different thread_id never see each other's state.
"""

from collections.abc import Iterator
from typing import Any

from langgraph.types import StateSnapshot

from agentflow.graph.pipeline import LGGraph, run_config
from agentflow.graph.state import LGState, initial_lg_state


def start_thread(graph: LGGraph, thread_id: str, request: str) -> LGState | None:
    """Start a new run on a thread. Returns the state if it finished, or None if it paused.

    Args:
        graph: A compiled pipeline with a checkpointer.
        thread_id: Name of the thread to create or extend.
        request: The user's request text.

    Returns:
        The final state if the run reached END, otherwise None.
    """
    result: Any = graph.invoke(initial_lg_state(request), config=run_config(thread_id))

    return _finished(graph, thread_id, result)

def resume_thread(graph: LGGraph, thread_id: str) -> LGState | None:
    """Continue a paused or interrupted run from its latest checkpoint.

    Passing None as the input tells LangGraph to resume, not restart.

    Args:
        graph: A compiled pipeline with the same checkpointer as the original run.
        thread_id: Name of the thread to continue.

    Returns:
        The final state if the run reached END, otherwise None.
    """
    result: Any = graph.invoke(None, config=run_config(thread_id))
    return _finished(graph, thread_id, result)


def thread_snapshot(graph: LGGraph, thread_id: str) -> StateSnapshot:
    """Return the latest checkpoint for a thread.

    Args:
        graph: A compiled pipeline with a checkpointer.
        thread_id: Name of the thread to inspect.

    Returns:
        The StateSnapshot for the most recent checkpoint.
    """
    return graph.get_state(run_config(thread_id))


def thread_history(graph: LGGraph, thread_id: str) -> Iterator[StateSnapshot]:
    """Yield every checkpoint for a thread, newest first.

    Args:
        graph: A compiled pipeline with a checkpointer.
        thread_id: Name of the thread to inspect.

    Yields:
        Each StateSnapshot in the thread's history.
    """
    yield from graph.get_state_history(run_config(thread_id))


def _finished(graph: LGGraph, thread_id: str, result: Any) -> LGState | None:
    """Return the state if the thread reached END, otherwise None.

    A paused run has pending next nodes in its snapshot. A finished run does not.

    Args:
        graph: The compiled pipeline.
        thread_id: The thread that was run.
        result: The value returned by invoke.

    Returns:
        The final LGState, or None if the thread is still paused.
    """
    snapshot = thread_snapshot(graph, thread_id)
    if snapshot.next:
        return None
    return cast_state(result)


def cast_state(value: Any) -> LGState:
    """Narrow a value returned by invoke to LGState. The value is trusted to match.

    Args:
        value: The raw result of invoke.

    Returns:
        The same value, typed as LGState.
    """
    return value