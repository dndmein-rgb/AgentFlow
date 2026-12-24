from pathlib import Path

import pytest

from agentflow.evals.runner import load_cases, run_eval, write_report
from agentflow.schemas import TaskClassification


def _write(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_load_cases_reads_jsonl(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "cases.jsonl",
        ['{"id": "a", "input": "hi", "task_type": "general", "requires_tools": false}'],
    )
    cases = load_cases(path)
    assert [c.id for c in cases] == ["a"]


def test_load_cases_rejects_duplicate_ids(tmp_path: Path) -> None:
    line = '{"id": "a", "input": "hi", "task_type": "general", "requires_tools": false}'
    path = _write(tmp_path / "cases.jsonl", [line, line])
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(path)


def test_accuracy_counts_each_field_separately(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "cases.jsonl",
        [
            '{"id": "a", "input": "x", "task_type": "general", "requires_tools": false}',
            '{"id": "b", "input": "y", "task_type": "research", "requires_tools": true}',
        ],
    )
    answers = {
            "x": TaskClassification(task_type="general", requires_tools=False, explanation=""),
            "y": TaskClassification(task_type="research", requires_tools=False, explanation=""),
        }

    report = run_eval(lambda text: answers[text], load_cases(path))

    assert report.total == 2
    assert report.task_type_accuracy == 1.0
    assert report.tools_accuracy == 0.5


def test_classifier_exception_is_recorded_not_raised(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "cases.jsonl",
        ['{"id": "a", "input": "x", "task_type": "general", "requires_tools": false}'],
    )

    def broken(_: str) -> TaskClassification:
        raise RuntimeError("boom")

    report = run_eval(broken, load_cases(path))

    assert report.errors == 1
    assert report.task_type_accuracy == 0.0
    assert report.results[0].error == "RuntimeError: boom"


def test_write_report_ends_with_summary(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "cases.jsonl",
        ['{"id": "a", "input": "x", "task_type": "general", "requires_tools": false}'],
    )
    report = run_eval(
        lambda _: TaskClassification(task_type="general", requires_tools=False, explanation=""),
        load_cases(path),
    )
    out = tmp_path / "results.jsonl"
    write_report(report, out)

    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[-1].startswith('{"summary": true')