"""Load labeled classification cases, run the classifier, and report accuracy."""

import json
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from agentflow.schemas import TaskClassification

Classifier = Callable[[str], TaskClassification]


class EvalCase(BaseModel):
    """One labelled example from the eval set."""

    model_config = ConfigDict(frozen=True)
    
    id: str
    input: str
    task_type: str
    requires_tools: bool


class CaseResult(BaseModel):
    """The outcome of running one case through the classifier."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    expected_task_type: str
    predicted_task_type: str | None
    expected_requires_tools: bool
    predicted_requires_tools: bool | None
    tools_correct: bool
    task_type_correct: bool
    error: str | None


class EvalReport(BaseModel):
    """Aggregate metrics plus per-case results."""

    total: int
    task_type_accuracy: float
    tools_accuracy: float
    errors: int
    results: list[CaseResult]


def load_cases(path: Path) -> list[EvalCase]:
    """Read eval cases from a JSONL file, one case per non-empty line.

    Args:
        path: Path to the JSONL file.

    Returns:
        The parsed cases in file order.

    Raises:
        pydantic.ValidationError: If a line does not match EvalCase.
        ValueError: If two cases share an id.
    """
    cases: list[EvalCase] = []
    seen: set[str] = set()

    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        case = EvalCase.model_validate(json.loads(line))
        if case.id in seen:
            raise ValueError(f"duplicate case id: {case.id}")
        seen.add(case.id)
        cases.append(case)
    return cases


def run_eval(classify: Classifier, cases: list[EvalCase]) -> EvalReport:
    """Run the classifier on every case and compute accuracy.

    A classifier exception is recorded on that case and counted as wrong.
    It does not stop the run, so one bad response cannot hide the rest.

    Args:
        classify: Function from request text to a TaskClassification.
        cases: Labeled cases to evaluate.

    Returns:
        An EvalReport with accuracy figures and per-case results.
    """

    results: list[CaseResult] = []

    for case in cases:
        try:
            prediction = classify(case.input)
        except Exception as exc:  # noqa: BLE001 - we record any failure, by design
            results.append(
                CaseResult(
                    case_id=case.id,
                    expected_task_type=case.task_type,
                    predicted_task_type=None,
                    expected_requires_tools=case.requires_tools,
                    predicted_requires_tools=None,
                    task_type_correct=False,
                    tools_correct=False,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            continue

        results.append(
            CaseResult(
                case_id=case.id,
                expected_task_type=case.task_type,
                predicted_task_type=prediction.task_type,
                expected_requires_tools=case.requires_tools,
                predicted_requires_tools=prediction.requires_tools,
                task_type_correct=prediction.task_type == case.task_type,
                tools_correct=prediction.requires_tools == case.requires_tools,
                error=None,
            )
        )

    total = len(results)
    if total == 0:
        return EvalReport(
            total=0,
            task_type_accuracy=0.0,
            tools_accuracy=0.0,
            errors=0,
            results=[],
        )

    return EvalReport(
        total=total,
        task_type_accuracy=sum(r.task_type_correct for r in results) / total,
        tools_accuracy=sum(r.tools_correct for r in results) / total,
        errors=sum(r.error is not None for r in results),
        results=results,
    )


def write_report(report: EvalReport, path: Path) -> None:
    """Write the report as one JSON object per case, followed by a summary line.

    Args:
        report: The report to persist.
        path: Destination file. Overwritten on each run.
    """
    with path.open("w", encoding="utf-8") as handle:
        for result in report.results:
            handle.write(result.model_dump_json() + "\n")
        summary = {
            "summary": True,
            "total": report.total,
            "task_type_accuracy": report.task_type_accuracy,
            "tools_accuracy": report.tools_accuracy,
            "errors": report.errors,
        }
        handle.write(json.dumps(summary) + "\n")