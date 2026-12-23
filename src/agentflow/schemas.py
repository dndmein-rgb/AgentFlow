from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

JsonSchema = dict[str, object]


class ModelResponse(BaseModel):
    """Response metadata and content returned by the model."""

    model_config = ConfigDict(frozen=True)

    model: str
    text: str
    finish_reason: str | None
    prompt_tokens: int
    output_tokens: int
    total_tokens: int


class ToolSpec(BaseModel):
    """What the model sees about a tool: name, description, and argument schema."""

    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    parameters: JsonSchema


class ToolCall(BaseModel):
    """A request from the model to run a tool. The model never runs it itself."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    arguments: dict[str, object]


class Message(BaseModel):
    """One entry in the conversation transcript."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list[ToolCall])
    tool_call_id: str | None = None
    tool_name: str | None = None
    is_error: bool = False


class ModelTurn(BaseModel):
    """What the model returned for one call: optional text and optional tool calls."""

    model_config = ConfigDict(frozen=True)

    text: str | None
    tool_calls: list[ToolCall] = Field(default_factory=list[ToolCall])


class AgentResult(BaseModel):
    """Final result of an agent execution."""

    answer: str
    steps: int
    transcript: list[Message]


class TaskClassification(BaseModel):
    """Structured label the classifier must return for a user request."""

    task_type: Literal["general", "research", "analysis", "complex"]
    requires_tools: bool
    explanation: str
