import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from pydantic import ValidationError

from agentflow.lc.classifier import classify_manual
from agentflow.lc.tools import calculator
from agentflow.schemas import TaskClassification


def test_calculator_invoke_returns_string() -> None:
    assert calculator.invoke({"op": "add", "a": 2, "b": 3}) == "5.0"


def test_calculator_division_by_zero_is_returned_as_text() -> None:
    result = calculator.invoke({"op": "div", "a": 1, "b": 0})
    assert "division by zero" in str(result)


def test_manual_classifier_accepts_fenced_json() -> None:
    fake = FakeListChatModel(
        responses=[
            '```json\n{"task_type": "analysis", "requires_tools": true, '
            '"explanation": "Needs benchmarks."}\n```'
        ]
    )

    result = classify_manual(fake, "benchmark two algorithms")

    assert result == TaskClassification(
        task_type="analysis",
        requires_tools=True,
        explanation="Needs benchmarks.",
    )


def test_manual_classifier_rejects_value_outside_literal() -> None:
    fake = FakeListChatModel(
        responses=['{"task_type": "poem", "requires_tools": false, "explanation": "x"}']
    )

    with pytest.raises(ValidationError):
        classify_manual(fake, "write a poem")
