"""Build the LangChain chat model from application settings."""

from langchain_google_genai import ChatGoogleGenerativeAI

from agentflow.config import Settings


def build_chat_model(settings: Settings) -> ChatGoogleGenerativeAI:
    """Create a Gemini chat model through LangChain.

    Temperature is 0 so classifier results are repeatable.

    Args:
        settings: Application configuration with the API key and model name.

    Returns:
        A configured ChatGoogleGenerativeAI instance.
    """

    return ChatGoogleGenerativeAI(
        model=settings.gemini_model, google_api_key=settings.gemini_api_key, temperature=0.0
    )
