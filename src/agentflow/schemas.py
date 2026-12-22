from pydantic import BaseModel, ConfigDict


class ModelResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str
    text: str
    finish_reason: str | None
    prompt_tokens: int
    output_tokens: int
    total_tokens: int
