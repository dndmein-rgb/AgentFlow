from typing import Protocol

from agentflow.schemas import Message, ModelTurn, ToolSpec


class ChatClient(Protocol):
    """Anything that can take a transcript and return the model's next turn."""

    def generate(self, messages: list[Message], tools: list[ToolSpec]) -> ModelTurn: ...
