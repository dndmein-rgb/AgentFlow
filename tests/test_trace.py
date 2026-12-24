from pathlib import Path
from uuid import uuid4

from agentflow.observability.trace import JsonlTraceHandler


def test_tool_start_and_end_write_one_record(tmp_path: Path) -> None:
    out = tmp_path / "trace.jsonl"
    handler = JsonlTraceHandler(out)
    run_id = uuid4()

    handler.on_tool_start({"name": "calculator"}, '{"op": "add"}', run_id=run_id)
    handler.on_tool_end("5.0", run_id=run_id)

    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert '"tool": "calculator"' in lines[0]
    assert '"output": "5.0"' in lines[0]


def test_tool_error_is_recorded(tmp_path: Path) -> None:
    out = tmp_path / "trace.jsonl"
    handler = JsonlTraceHandler(out)
    run_id = uuid4()

    handler.on_tool_start({"name": "calculator"}, "{}", run_id=run_id)
    handler.on_tool_error(ValueError("bad"), run_id=run_id)

    assert '"error": "ValueError: bad"' in out.read_text(encoding="utf-8")


def test_unwritable_path_does_not_raise(tmp_path: Path) -> None:
    handler = JsonlTraceHandler(tmp_path / "missing_dir" / "trace.jsonl")
    run_id = uuid4()

    handler.on_tool_start({"name": "calculator"}, "{}", run_id=run_id)
    handler.on_tool_end("5.0", run_id=run_id)  # must not raise