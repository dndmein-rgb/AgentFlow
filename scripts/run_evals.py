"""Run the classification eval against the real model and write results."""

from pathlib import Path

from rich import print

from agentflow.config import load_settings
from agentflow.evals.runner import load_cases, run_eval, write_report
from agentflow.lc.classifier import classify_structured
from agentflow.lc.model import build_chat_model
from agentflow.observability.trace import JsonlTraceHandler

CASES = Path("evals/classification.jsonl")
RESULTS = Path("evals/results.jsonl")
TRACE = Path("evals/trace.jsonl")


def main() -> None:
    llm = build_chat_model(load_settings())
    cases = load_cases(CASES)
    tracer = JsonlTraceHandler(TRACE)
    # def classifier(text: str) -> TaskClassification:
    #     return classify_structured(
    #         llm,
    #         text,
    #         callbacks=[tracer],
    #     )
    
    # report = run_eval(classifier, cases)

    report = run_eval(lambda text: classify_structured(llm, text,callbacks=[tracer]), cases)
    write_report(report, RESULTS)

    print(f"cases={report.total}")
    print(f"task_type_accuracy={report.task_type_accuracy:.2%}")
    print(f"tools_accuracy={report.tools_accuracy:.2%}")
    print(f"errors={report.errors}")
    print(f"results written to {RESULTS}")


if __name__ == "__main__":
    main()