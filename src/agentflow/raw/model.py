from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from agentflow.config import Settings
from agentflow.errors import (
    AuthenticationError,
    InvalidRequestError,
    ModelError,
    ProviderError,
    RateLimitError,
)
from agentflow.schemas import ModelResponse


def call_model(
    settings: Settings,
    prompt: str,
    *,
    system: str | None = None,
    temperature: float = 0.7,
    max_output_tokens: int | None = None,
) -> ModelResponse:
    client = genai.Client(
        api_key=settings.gemini_api_key.get_secret_value(),
        http_options=types.HttpOptions(api_version="v1beta"),
    )
    config = types.GenerateContentConfig(
        system_instruction=system, max_output_tokens=max_output_tokens, temperature=temperature
    )
    try:
        contents = [
            types.Content(role="user", parts=[types.Part(text=prompt)]),
        ]
        response = client.models.generate_content(  # pyright: ignore[reportUnknownMemberType]
            model=settings.gemini_model,
            contents=contents,
            config=config,
        )

    except genai_errors.APIError as exc:
        raise _map_error(exc) from exc

    usage = response.usage_metadata
    candidate = response.candidates[0] if response.candidates else None
    finish = candidate.finish_reason if candidate else None

    return ModelResponse(
        model=settings.gemini_model,
        text=response.text or "",
        finish_reason=str(finish) if finish is not None else None,
        prompt_tokens=(usage.prompt_token_count if usage else 0) or 0,
        output_tokens=(usage.candidates_token_count if usage else 0) or 0,
        total_tokens=(usage.total_token_count if usage else 0) or 0,
    )


def _map_error(exc: genai_errors.APIError) -> ModelError:
    message = str(exc.message)
    if exc.code in (401, 403):
        return AuthenticationError(message)
    if exc.code == 429:
        return RateLimitError(message)
    if exc.code == 400:
        return InvalidRequestError(message)
    return ProviderError(f"{exc.code}: {message}")
