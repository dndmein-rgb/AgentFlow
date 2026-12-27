"""Drive the HITL pipeline from the command line.

Examples:
    uv run python scripts/run_hitl.py --thread R1 --request "Summarize Phase 7"
    uv run python scripts/run_hitl.py --thread R1 --approve
    uv run python scripts/run_hitl.py --thread R1 --revise "Shorter, please"
    uv run python scripts/run_hitl.py --thread R1 --reject
"""

import argparse
from pathlib import Path

from langchain_core.messages import HumanMessage
from rich import print

from agentflow.config import load_settings
from agentflow.graph.hitl import ApprovalResponse, build_hitl_pipeline
from agentflow.graph.hitl_runs import decide, pending_question, start_hitl
from agentflow.graph.store import DEFAULT_DB, open_saver
from agentflow.lc.model import build_chat_model
from agentflow.lc.text import message_text

REPORTS = Path("data/reports")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--thread", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--request", help="start a new run")
    group.add_argument("--approve", action="store_true")
    group.add_argument("--reject", action="store_true")
    group.add_argument("--revise", metavar="NOTE")
    args = parser.parse_args()

    llm = build_chat_model(load_settings())

    def draft(request: str, note: str | None) -> str:
        prompt = f"Write a short report for: {request}"
        if note:
            prompt += f"\nRevise with this feedback: {note}"
        return message_text(llm.invoke([HumanMessage(content=prompt)]))

    saver = open_saver(DEFAULT_DB)
    try:
        graph = build_hitl_pipeline(draft=draft, report_dir=REPORTS, checkpointer=saver)

        if args.request is not None:
            start_hitl(graph, args.thread, args.request)
        else:
            response: ApprovalResponse
            if args.approve:
                response = {"action": "approve", "note": None}
            elif args.reject:
                response = {"action": "reject", "note": None}
            else:
                response = {"action": "revise", "note": args.revise}

            if pending_question(graph, args.thread) is None:
                print("[red]no pending approval on this thread; decision ignored[/red]")
                return
            decide(graph, args.thread, response)

        question = pending_question(graph, args.thread)
        if question is not None:
            print(
                f"[yellow]waiting:[/yellow] {question['question']} (revision {question['revision']})"
            )
            print(f"[dim]{question['draft']}[/dim]")
        else:
            print("[green]run finished[/green]")
    finally:
        saver.conn.close()


if __name__ == "__main__":
    main()
