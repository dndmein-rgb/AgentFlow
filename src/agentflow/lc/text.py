"""Helpers for reading plain text from LangChain messages."""

from langchain_core.messages import BaseMessage


def message_text(message: BaseMessage) -> str:
    """Return the text content of a message as a single string.

    LangChain message content can be a plain string or a list of content
    blocks. This joins the text blocks and ignores everything else.

    Args:
        message: Any LangChain message returned by a model.

    Returns:
        The concatenated text, or an empty string if there is none.
    """
    if isinstance(message.content, str):
        return message.content

    parts: list[str] = []

    for block in message.content:
        if isinstance(block, str):
            parts.append(block)
        else:
            text = block.get("text")

            if isinstance(text, str):
                parts.append(text)
    return "".join(parts)
