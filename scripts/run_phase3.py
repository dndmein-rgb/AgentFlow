"""Run each Phase 3 piece once against the real API."""

import json

from rich import print

from agentflow.config import load_settings
from agentflow.lc.chain import build_summary_chain
from agentflow.lc.classifier import classify_manual, classify_structured
from agentflow.lc.model import build_chat_model
from agentflow.lc.tool_loop import answer_with_calculator
from agentflow.lc.tools import calculator
from agentflow.tools.calculator import CalculatorArgs

REQUEST = "Compare two sorting algorithms by running benchmarks on 10,000 records."


def main() -> None:
    settings = load_settings()
    llm = build_chat_model(settings)

    print("== tool schema from @tool ==")
    print("\n", calculator.name)
    print("\n", json.dumps(calculator.args, indent=2))

    print("\n== tool schema from CalculatorArgs ==")
    print(json.dumps(CalculatorArgs.model_json_schema(), indent=2))

    print("\n== bind_tools round trip ==")
    print(answer_with_calculator(llm, "What is 123456 times 789?"))

    print("\n== classify with with_structured_output ==")
    print(classify_structured(llm, REQUEST))

    print("\n== classify manually ==")
    print(classify_manual(llm, REQUEST))

    print("\n== LCEL summary chain ==")
    chain = build_summary_chain(llm)
    print(chain.invoke({"text": "LangChain wraps model calls in standard interfaces."}))


if __name__ == "__main__":
    main()
