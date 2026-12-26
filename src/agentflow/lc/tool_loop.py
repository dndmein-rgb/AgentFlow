"""One tool round trip using bind_tools and LangChain messages."""

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage

from agentflow.lc.text import message_text
from agentflow.lc.tools import calculator

TOOL_SYSTEM = "Use the calculator tool for arithmetic. Answer briefly."


def answer_with_calculator(llm: BaseChatModel, question: str) -> str:
    """Ask the model a question it may answer with the calculator tool.

    Sends the tool schema, runs any requested tool, returns the result
    to the model, and asks for the final answer.

    Args:
        llm: A chat model that supports bind_tools.
        question: The user's question.

    Returns:
        The model's final answer text.
    """
    bound = llm.bind_tools([calculator])

    messages: list[BaseMessage] = [
        SystemMessage(content=TOOL_SYSTEM),
        HumanMessage(content=question),
    ]

    first = bound.invoke(messages)

    if not first.tool_calls:
        return message_text(first)

    messages.append(first)

    for call in first.tool_calls:
        result = calculator.invoke(call["args"])
        print("TOOL RESULT:", repr(result), "ID:", repr(call["id"]))
        messages.append(ToolMessage(content=str(result), tool_call_id=call["id"] or ""))
    messages.append(
        HumanMessage(
            content="Using the calculator result, answer the original question in one sentence."
        )
    )
    final = bound.invoke(messages)
    text = message_text(final)
    if not text:
        raise RuntimeError(
            f"model returned no text; finish_reason={final.response_metadata.get('finish_reason')}"
        )
    return text
