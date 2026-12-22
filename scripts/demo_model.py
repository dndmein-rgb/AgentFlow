from agentflow.config import load_settings
from agentflow.raw.model import call_model


def main() -> None:
    settings = load_settings()
    result = call_model(
        settings,
        "Explain what a token is in two sentences.",
        system="You are a concise teacher.",
        temperature=0.2,
    )
    print(result.text)
    print(
        f"finish={result.finish_reason} "
        f"prompt={result.prompt_tokens} "
        f"output={result.output_tokens} "
        f"total={result.total_tokens}"
    )


if __name__ == "__main__":
    main()
