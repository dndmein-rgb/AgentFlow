from google.genai import types

from agentflow.raw.gemini_client import extract_finish_reason, extract_text


def _response(
    parts: list[types.Part] | None,
    finish: types.FinishReason | None = types.FinishReason.STOP,
) -> types.GenerateContentResponse:
    content = types.Content(role="model", parts=parts) if parts is not None else None
    candidate = types.Candidate(content=content, finish_reason=finish)
    return types.GenerateContentResponse(candidates=[candidate])


def test_extracts_plain_text() -> None:
    response = _response([types.Part(text="hello "), types.Part(text="world")])
    assert extract_text(response) == "hello world"


def test_skips_function_call_parts() -> None:
    response = _response(
        [
            types.Part(function_call=types.FunctionCall(name="calculator", args={})),
        ]
    )
    assert extract_text(response) == ""


def test_skips_thought_parts() -> None:
    response = _response(
        [
            types.Part(text="internal reasoning", thought=True),
            types.Part(text="final answer"),
        ]
    )
    assert extract_text(response) == "final answer"


def test_no_candidates_gives_empty_text() -> None:
    response = types.GenerateContentResponse(candidates=[])
    assert extract_text(response) == ""
    assert extract_finish_reason(response) == "NONE"


def test_missing_content_gives_empty_text() -> None:
    response = _response(None, finish=types.FinishReason.MAX_TOKENS)
    assert extract_text(response) == ""
    assert extract_finish_reason(response) == "MAX_TOKENS"
