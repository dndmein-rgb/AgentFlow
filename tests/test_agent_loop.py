import pytest

from agentflow.errors import MaxStepsExceeded
from agentflow.raw.agent_loop import run_agent
from agentflow.schemas import Message, ModelTurn, ToolCall
from agentflow.tools.registry import default_tools
from tests.fake_model import ScriptedClient


def _calc_call(call_id: str, op: str, a: float, b: float) -> ToolCall:
    return ToolCall(id=call_id, name="calculator", arguments={"op": op, "a": a, "b": b})


def _tool_messages(messages: list[Message]) -> list[Message]:
    return [m for m in messages if m.role == "tool"]


def test_final_answer_without_tools() -> None:
    client = ScriptedClient([ModelTurn(text="hello", tool_calls=[])])

    result = run_agent(client, default_tools(), "hi")

    assert result.answer == "hello"
    assert result.steps == 1
    assert result.transcript[-1].role == "assistant"
    assert result.transcript[-1].content == "hello"


def test_tool_call_then_answer() -> None:
    client = ScriptedClient(
        [
            ModelTurn(text=None, tool_calls=[_calc_call("c1", "add", 2, 3)]),
            ModelTurn(text="The answer is 5.0", tool_calls=[]),
        ]
    )

    result = run_agent(client, default_tools(), "what is 2 + 3?")

    assert result.answer == "The answer is 5.0"
    assert result.steps == 2

    tool_msg = _tool_messages(result.transcript)[0]
    assert tool_msg.content == "5.0"
    assert tool_msg.is_error is False

    assert result.transcript[-1].role == "assistant"
    assert result.transcript[-1].content == "The answer is 5.0"


def test_invalid_arguments_are_returned_to_model() -> None:
    bad = ToolCall(id="c1", name="calculator", arguments={"op": "power", "a": 2, "b": 3})
    client = ScriptedClient(
        [
            ModelTurn(text=None, tool_calls=[bad]),
            ModelTurn(text="I could not compute that", tool_calls=[]),
        ]
    )

    result = run_agent(client, default_tools(), "2 to the power of 3")

    tool_msg = _tool_messages(result.transcript)[0]
    assert tool_msg.is_error is True
    assert "invalid arguments" in (tool_msg.content or "")


def test_tool_error_is_returned_to_model() -> None:
    client = ScriptedClient(
        [
            ModelTurn(text=None, tool_calls=[_calc_call("c1", "div", 1, 0)]),
            ModelTurn(text="Division by zero is undefined", tool_calls=[]),
        ]
    )

    result = run_agent(client, default_tools(), "1 / 0")

    tool_msg = _tool_messages(result.transcript)[0]
    assert tool_msg.is_error is True
    assert tool_msg.content == "division by zero"


def test_unknown_tool_is_returned_to_model() -> None:
    call = ToolCall(id="c1", name="weather", arguments={})
    client = ScriptedClient(
        [
            ModelTurn(text=None, tool_calls=[call]),
            ModelTurn(text="I have no weather tool", tool_calls=[]),
        ]
    )

    result = run_agent(client, default_tools(), "weather?")

    tool_msg = _tool_messages(result.transcript)[0]
    assert tool_msg.is_error is True
    assert "unknown tool" in (tool_msg.content or "")


def test_max_steps_stops_a_loop() -> None:
    looping = ModelTurn(text=None, tool_calls=[_calc_call("c1", "add", 1, 1)])
    client = ScriptedClient([looping, looping, looping])

    with pytest.raises(MaxStepsExceeded):
        run_agent(client, default_tools(), "loop forever", max_steps=3)


def test_second_call_sees_tool_result() -> None:
    client = ScriptedClient(
        [
            ModelTurn(text=None, tool_calls=[_calc_call("c1", "mul", 4, 5)]),
            ModelTurn(text="20", tool_calls=[]),
        ]
    )

    run_agent(client, default_tools(), "4 * 5")

    second_request = client.calls[1]
    assert second_request[-1].role == "tool"
    assert second_request[-1].content == "20.0"
