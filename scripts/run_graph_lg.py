"""Run the LangGraph pipeline against the real Gemini model."""

from langchain_core.messages import HumanMessage
from rich import print

from agentflow.config import load_settings
from agentflow.graph.pipeline import build_lg_pipeline, run_once, stream_updates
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

    graph = build_lg_pipeline(
        classify=lambda text: classify_structured(llm, text),
        direct_answer=lambda text: message_text(llm.invoke([HumanMessage(content=text)])),
        tool_answer=lambda text: answer_with_calculator(llm, text),
    )

    for request in REQUESTS:
        print(f"\n[bold]request:[/bold] {request}")

        for update in stream_updates(graph, request):
            for node_name in update:
                print(f"  [dim]ran:[/dim] {node_name}")

        final = run_once(graph, request)
        print(f"[bold]route:[/bold] {final['trace']}")
        print(f"[bold]answer:[/bold] {final['answer']}")


if __name__ == "__main__":
    main()