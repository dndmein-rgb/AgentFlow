from rich import print

from agentflow.config import load_settings
from agentflow.raw.agent_loop import run_agent
from agentflow.raw.gemini_client import GeminiChatClient
from agentflow.tools.registry import default_tools


def main() -> None:
    client = GeminiChatClient(load_settings())
    result = run_agent(
        client,
        default_tools(),
        "What is 123456 times 789? Use the calculator.",
        system="Use the calculator tool for arithmetic. Answer briefly.",
        max_steps=5,
    )
    print(result.answer)
    print(f"\nsteps={result.steps}")
    for message in result.transcript:
        print(message.model_dump_json(exclude_none=True))


if __name__ == "__main__":
    main()
