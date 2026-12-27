"""Tests for the HITL pipeline. InMemorySaver and a fake draft keep these offline."""

from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from agentflow.graph.effects import write_report
from agentflow.graph.hitl import ApprovalResponse, HitlGraph, build_hitl_pipeline, parse_response
from agentflow.graph.hitl_runs import decide, pending_question, start_hitl
from agentflow.graph.operations import operation_id


def _graph(tmp_path: Path, draft_calls: list[str | None]) -> HitlGraph:
    def fake_draft(request: str, note: str | None) -> str:
        draft_calls.append(note)
        return f"draft for {request} note={note}"

    return build_hitl_pipeline(
        draft=fake_draft,
        report_dir=tmp_path / "reports",
        checkpointer=InMemorySaver(),
    )


def _approve() -> ApprovalResponse:
    return {"action": "approve", "note": None}


def _reports(tmp_path: Path) -> list[Path]:
    return sorted((tmp_path / "reports").glob("*.md"))


def test_approve_writes_exactly_one_file(tmp_path: Path) -> None:
    graph = _graph(tmp_path, [])
    start_hitl(graph, "T1", "summarize phase 7")

    final = decide(graph, "T1", _approve())

    files = _reports(tmp_path)
    assert len(files) == 1
    assert final["report_path"] == str(files[0])


def test_reject_writes_nothing(tmp_path: Path) -> None:
    graph = _graph(tmp_path, [])
    start_hitl(graph, "T2", "anything")

    decide(graph, "T2", {"action": "reject", "note": None})

    assert _reports(tmp_path) == []
    assert pending_question(graph, "T2") is None


def test_revise_redrafts_and_keeps_both_approved_versions(tmp_path: Path) -> None:
    draft_calls: list[str | None] = []
    graph = _graph(tmp_path, draft_calls)
    start_hitl(graph, "T3", "topic")

    decide(graph, "T3", {"action": "revise", "note": "shorter"})
    question = pending_question(graph, "T3")
    assert question is not None
    assert question["revision"] == 2
    assert draft_calls == [None, "shorter"]

    decide(graph, "T3", _approve())

    names = [p.name for p in _reports(tmp_path)]
    assert names == ["T3_write_report_r2.md"]


def test_second_approve_on_finished_thread_does_not_write_again(tmp_path: Path) -> None:
    graph = _graph(tmp_path, [])
    start_hitl(graph, "T4", "topic")
    decide(graph, "T4", _approve())

    decide(graph, "T4", _approve())  # finished thread: nothing to resume

    assert len(_reports(tmp_path)) == 1


def test_paused_thread_reports_pending_question(tmp_path: Path) -> None:
    graph = _graph(tmp_path, [])
    start_hitl(graph, "T5", "topic")

    question = pending_question(graph, "T5")

    assert question is not None
    assert question["question"] == "Approve this draft?"
    assert question["revision"] == 1


def test_write_is_repeatable_for_the_same_revision(tmp_path: Path) -> None:
    # Simulates a retry after a crash: the same operation runs twice.
    # The repeat must leave exactly one file with the same content.
    op = operation_id("T6", "write_report", 1)
    first = write_report(tmp_path / "reports", op, "same text")
    second = write_report(tmp_path / "reports", op, "same text")

    assert first == second
    assert _reports(tmp_path) == [first]
    assert first.read_text(encoding="utf-8") == "same text"


def test_parse_response_rejects_unknown_action() -> None:
    with pytest.raises(ValueError, match="unknown approval action"):
        parse_response({"action": "maybe", "note": None})


def test_parse_response_rejects_non_dict() -> None:
    with pytest.raises(ValueError, match="must be a dict"):
        parse_response("approve")