"""Operation records: a way to remember which side effects already happened.

An operation ID is a deterministic string that identifies one side effect
within one thread. The ID includes a revision number, so each approved
version of a report has its own ID and its own file.
"""

from collections.abc import Iterable


def operation_id(thread_id: str, step: str, revision: int) -> str:
    """Build a stable ID for one side effect on one thread at one revision.

    Args:
        thread_id: The thread the effect belongs to.
        step: A name for the effect, such as "write_report".
        revision: The draft revision being written, starting at 1.

    Returns:
        A string that is the same every time for the same inputs.
    """
    return f"{thread_id}:{step}:r{revision}"


def is_done(completed: Iterable[str], op_id: str) -> bool:
    """Return True if an operation has already been recorded as complete.

    Args:
        completed: The list of completed operation IDs from state.
        op_id: The ID to check.

    Returns:
        True if op_id appears in completed.
    """
    return op_id in set(completed)