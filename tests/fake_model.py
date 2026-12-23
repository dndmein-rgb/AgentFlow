from agentflow.schemas import Message, ModelTurn, ToolSpec


class ScriptedClient:
    """A fake ChatClient that returns pre-written turns. Tests never hit the API."""

    def __init__(self, turns: list[ModelTurn]) -> None:
        self._turns = list(turns)
        self.calls: list[list[Message]] = []

    def generate(self, messages: list[Message], tools: list[ToolSpec]) -> ModelTurn:
        self.calls.append(list(messages))
        if not self._turns:
            raise AssertionError("ScriptedClient ran out of scripted turns")
        return self._turns.pop(0)
