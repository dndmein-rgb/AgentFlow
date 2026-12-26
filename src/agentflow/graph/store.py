"""Open the SQLite checkpoint store at a fixed path.

One SqliteSaver owns one database file. Each thread is a set of rows
keyed by thread_id inside that file.
"""

import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

DEFAULT_DB = Path("data/checkpoints.db")


def open_saver(path: Path = DEFAULT_DB) -> SqliteSaver:
    """Create the database directory and return a SqliteSaver for it.

    Args:
        path: Location of the SQLite file.

    Returns:
        A SqliteSaver connected to that file. Use it as a context manager
        or close its connection when finished.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, check_same_thread=False)
    return SqliteSaver(connection)
