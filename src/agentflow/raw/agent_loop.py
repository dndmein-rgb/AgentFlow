
from collections.abc import Mapping

from pydantic import ValidationError

from agentflow.errors import MaxStepsExceeded, ToolError
from agentflow.raw.protocols import ChatClient
from agentflow.schemas import AgentResult, Message, ToolCall
from agentflow.tools.registry import ToolDef


def run_agent(
    client: ChatClient,
    tools: Mapping[str, ToolDef],
    user_prompt: str,
    *,
    system: str | None = None,
    max_steps: int = 5,
) -> AgentResult:
    """Run an LLM-powered agent with access to registered tools.

    The agent repeatedly asks the LLM for a response. If the LLM
    requests tools, their arguments are validated and the tools are
    executed. Their results are added to the conversation history
    before asking the LLM again.

    Execution stops when the LLM returns a response without tool
    calls or when the maximum number of LLM calls is exhausted.

    Args:
        client: LLM client responsible for generating model responses.
        tools: Available tools indexed by their registered names.
        user_prompt: Initial request provided by the user.
        system: Optional system instruction for the LLM.
        max_steps: Maximum number of LLM generation calls allowed.

    Returns:
        AgentResult containing the final answer, number of LLM calls,
        and complete conversation transcript.

    Raises:
        ValueError: If max_steps is less than 1.
        MaxStepsExceeded: If the LLM does not produce a final answer
            within the allowed number of generation calls.
    """
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")

    messages: list[Message] = []

    if system is not None:
        messages.append(Message(role="system", content=system))

    messages.append(Message(role="user", content=user_prompt))

    specs = [tool.spec for tool in tools.values()]

    for step in range(1, max_steps + 1):
        turn = client.generate(messages, specs)

        if not turn.tool_calls:
            messages.append(Message(role="assistant", content=turn.text))
            return AgentResult(
                answer=turn.text or "",
                steps=step,
                transcript=list(messages),
            )

        messages.append(
            Message(
                role="assistant",
                content=turn.text,
                tool_calls=list(turn.tool_calls),
            )
        )

        for call in turn.tool_calls:
            messages.append(_run_tool_call(call, tools))

    raise MaxStepsExceeded(max_steps)


def _run_tool_call(
    call: ToolCall,
    tools: Mapping[str, ToolDef],
) -> Message:
    """Validate and execute a single tool call requested by the LLM.

    Looks up the requested tool, validates its arguments using the
    tool's Pydantic argument model, and executes the tool.

    Expected failures are converted into tool error messages so the
    LLM can receive them as part of the conversation history.

    Args:
        call: Tool execution request returned by the LLM.
        tools: Registry of available tools indexed by name.

    Returns:
        A tool Message containing either the execution result or
        an error description.
    """
    tool = tools.get(call.name)

    if tool is None:
        return _tool_message(
            call,
            f"unknown tool '{call.name}'",
            is_error=True,
        )

    try:
        args = tool.args_model.model_validate(call.arguments)
    except ValidationError as exc:
        return _tool_message(
            call,
            f"invalid arguments: {exc}",
            is_error=True,
        )

    try:
        output = tool.run(args)
    except ToolError as exc:
        return _tool_message(call, str(exc), is_error=True)

    return _tool_message(call, output, is_error=False)


def _tool_message(
    call: ToolCall,
    content: str,
    *,
    is_error: bool,
) -> Message:
    """Create a standardized message containing a tool result.

    Associates the result with the original tool call so the LLM
    client can match the response to its corresponding request.

    Args:
        call: Original tool call returned by the LLM.
        content: Tool output or error description.
        is_error: Whether the tool execution failed.

    Returns:
        A Message with role="tool" and the corresponding call metadata.
    """
    return Message(
        role="tool",
        content=content,
        tool_call_id=call.id,
        tool_name=call.name,
        is_error=is_error,
    )
