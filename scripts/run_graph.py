"""Run the Phase 5 graph against the real Gemini model."""

from langchain_core.messages import HumanMessage
from rich import print

from agentflow.config import load_settings
from agentflow.graph_runner.pipeline import build_pipeline
from agentflow.graph_runner.state import initial_state
from agentflow.lc.classifier import classify_structured
from agentflow.lc.model import build_chat_model
from agentflow.lc.text import message_text
from agentflow.lc.tool_loop import answer_with_calculator

REQUESTS = [
    "What is the capital of France?",
    "What is 123456 times 789? Use the calculator.",
]


def main() -> None:
    llm = build_chat_model(load_settings())

    graph = build_pipeline(
        classify=lambda text: classify_structured(llm, text),
        direct_answer=lambda text: message_text(llm.invoke([HumanMessage(content=text)])),
        tool_answer=lambda text: answer_with_calculator(llm, text),
    ).compile(max_steps=10)

    for request in REQUESTS:
        final = graph.invoke(initial_state(request))

        print(f"\n[bold]request:[/bold] {request}")
        print(f"[bold]route:[/bold] {final['trace']}")
        print(f"[bold]answer:[/bold] {final['answer']}")


if __name__ == "__main__":
    main()
