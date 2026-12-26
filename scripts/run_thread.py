"""Run or resume a thread against the real Gemini model, with SQLite checkpoints.

Examples:
    uv run python scripts/run_thread.py --thread A --request "What is 2 + 2 times 5?"
    uv run python scripts/run_thread.py --thread A --resume
    uv run python scripts/run_thread.py --thread A --history
"""

import argparse

from langchain_core.messages import HumanMessage
from rich import print

from agentflow.config import load_settings
from agentflow.graph.pipeline import build_lg_pipeline
from agentflow.graph.store import DEFAULT_DB, open_saver
from agentflow.graph.threads import resume_thread, start_thread, thread_history, thread_snapshot
from agentflow.lc.classifier import classify_structured
from agentflow.lc.model import build_chat_model
from agentflow.lc.text import message_text
from agentflow.lc.tool_loop import answer_with_calculator


def main() -> None:
    parser = argparse.ArgumentParser(description="Run or resume an AgentFlow thread.")
    parser.add_argument("--thread", required=True, help="thread name")
    parser.add_argument("--request", help="start a new run with this request")
    parser.add_argument("--resume", action="store_true", help="resume a paused run")
    parser.add_argument("--history", action="store_true", help="print checkpoint history")
    args = parser.parse_args()

    llm = build_chat_model(load_settings())
    saver = open_saver(DEFAULT_DB)

    graph = build_lg_pipeline(
        classify=lambda text: classify_structured(llm, text),
        direct_answer=lambda text: message_text(llm.invoke([HumanMessage(content=text)])),
        tool_answer=lambda text: answer_with_calculator(llm, text),
        checkpointer=saver,
        pause_before_tools=True,
    )

    try:
        if args.history:
            for snapshot in thread_history(graph, args.thread):
                print(
                    f"step={snapshot.metadata.get('step') if snapshot.metadata else '?'} "
                    f"next={list(snapshot.next)} trace={snapshot.values.get('trace')}"
                )
            return

        if args.request is not None:
            result = start_thread(graph, args.thread, args.request)
        elif args.resume:
            result = resume_thread(graph, args.thread)
        else:
            snapshot = thread_snapshot(graph, args.thread)
            print(f"[bold]paused before:[/bold] {list(snapshot.next)}")
            print("use --resume to continue or --request to start a new run")
            return

        if result is None:
            snapshot = thread_snapshot(graph, args.thread)
            print(f"[yellow]paused before:[/yellow] {list(snapshot.next)}")
            print("run with --resume to continue")
        else:
            print(f"[bold]route:[/bold] {result['trace']}")
            print(f"[bold]answer:[/bold] {result['answer']}")
    finally:
        saver.conn.close()


if __name__ == "__main__":
    main()