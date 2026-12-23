from google import genai
from google.genai import types

from agentflow.config import Settings
from agentflow.schemas import Message, ModelTurn, ToolCall, ToolSpec


class GeminiChatClient:
    """Gemini implementation of the application's ChatClient interface.

    Converts provider-independent messages and tool specifications into
    Gemini API requests, then converts Gemini responses back into the
    application's standardized ModelTurn schema.
    """

    def __init__(self, settings: Settings) -> None:
        """Initialize the Gemini SDK client using application settings.

        Args:
            settings: Application configuration containing the Gemini
                API key and model name.
        """
        self._client = genai.Client(
            api_key=settings.gemini_api_key.get_secret_value(),
            http_options=types.HttpOptions(api_version="v1beta"),
        )
        self._model = settings.gemini_model

    def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
    ) -> ModelTurn:
        """Generate a model response using conversation history and tools.

        Converts application messages and tool specifications into
        Gemini-compatible objects, sends the request to Gemini, and
        normalizes the response into a ModelTurn.

        Args:
            messages: Conversation history containing user, assistant
                and tool messages.
            tools: Tool specifications that Gemini can request.

        Returns:
            A ModelTurn containing the generated text and any
            function calls requested by Gemini.
        """
        system_parts = [m.content for m in messages if m.role == "system" and m.content]
        contents = [_to_content(m) for m in messages if m.role != "system"]

        declarations = [
            types.FunctionDeclaration(
                name=t.name,
                description=t.description,
                parameters_json_schema=t.parameters,
            )
            for t in tools
        ]

        config = types.GenerateContentConfig(
            system_instruction="\n".join(system_parts) or None,
            tools=[types.Tool(function_declarations=declarations)] if declarations else None,
        )

        response = self._client.models.generate_content(  # pyright: ignore[reportUnknownMemberType]
            model=self._model,
            config=config,
            contents=contents,
        )

        calls: list[ToolCall] = []

        for index, fc in enumerate(response.function_calls or []):
            calls.append(
                ToolCall(
                    id=fc.id or f"call_{index}",
                    name=fc.name or "",
                    arguments=dict(fc.args or {}),
                )
            )

        text = extract_text(response)

        return ModelTurn(
                    text=text or None,
                    tool_calls=calls,
                )


def extract_text(response: types.GenerateContentResponse) -> str:
    """Concatenate the visible text parts of the first candidate.

    Skips thought parts and function-call parts. Unlike response.text,
    this never warns about non-text parts and never returns a surprise
    value when the candidate has no text.

    Args:
        response: Raw response from the Gemini SDK.

    Returns:The concatenated text, or an empty string if there is none.
    """
    if not response.candidates:
        return ""
    candidate = response.candidates[0]

    if candidate.content is None or not candidate.content.parts:
        return ""

    chunks: list[str] = []

    for part in candidate.content.parts:
        if part.thought or part.function_call is not None:
            continue
        if part.text:
            chunks.append(part.text)

    return "".join(chunks)


def extract_finish_reason(response: types.GenerateContentResponse) -> str:
    """Return the first candidate's finish reason as a readable string.

    Args:
        response: Raw response from the Gemini SDK.

    Returns:
        The finish reason name, or "NONE" if the response had no candidates.
    """
    if not response.candidates:
        return "NONE"

    reason = response.candidates[0].finish_reason
    return reason.name if reason is not None else "NONE"


def _to_content(message: Message) -> types.Content:
    """Convert an application Message into Gemini-compatible content.

    Maps application message roles to Gemini's role conventions:
    user messages become user content, assistant messages become
    model content, and tool responses become user content containing
    a function response part.

    System messages are handled separately by GeminiChatClient.generate().

    Args:
        message: Application-level conversation message to convert.

    Returns:
        A Gemini Content object representing the supplied message.
    """
    if message.role == "tool":
        key = "error" if message.is_error else "result"

        return types.Content(
            role="user",
            parts=[
                types.Part.from_function_response(
                    name=message.tool_name or "",
                    response={key: message.content or ""},
                )
            ],
        )

    if message.role == "assistant":
        parts: list[types.Part] = []

        if message.content:
            parts.append(types.Part(text=message.content))

        for call in message.tool_calls:
            parts.append(
                types.Part(
                    function_call=types.FunctionCall(
                        name=call.name,
                        args=call.arguments,
                    )
                )
            )

        return types.Content(role="model", parts=parts)

    return types.Content(
        role="user",
        parts=[types.Part(text=message.content or "")],
    )
