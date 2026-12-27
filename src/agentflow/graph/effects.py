"""Side effects that are safe to repeat.

write_report writes to a path derived from the operation ID, through a temp
file and an atomic replace. Running it twice with the same operation ID and
the same content leaves the same file, so a retry after a crash cannot create
a duplicate. Different revisions get different operation IDs, so approved
versions are kept side by side instead of overwriting each other.
"""

import os
from pathlib import Path


def write_report(directory: Path, op_id: str, content: str) -> Path:
    """Write a report file atomically under a name derived from op_id.

    Args:
        directory: Folder that receives reports.
        op_id: Operation ID. Used as the filename stem.
        content: The text to write.

    Returns:
        The path of the written file.
    """
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (op_id.replace(":", "_") + ".md")
    temp = target.with_name(target.name + ".tmp")

    temp.write_text(content, encoding="utf-8")
    os.replace(temp, target)  # atomic replace on the same filesystem
    return target


def append_report_line(path: Path, line: str) -> None:
    """Append one line to a file. Deliberately NOT idempotent.

    Used only in the experiment that shows what goes wrong without a guard.

    Args:
        path: File to append to.
        line: Text to add as a new line.
    """
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")