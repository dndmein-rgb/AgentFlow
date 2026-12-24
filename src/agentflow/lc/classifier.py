"""Classify a user request into a TaskClassification, two ways."""

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from agentflow.lc.text import message_text
from agentflow.schemas import TaskClassification

CLASSIFY_SYSTEM = (
    "Classify the user's request. task_type is one of: general, research, "
    "analysis, complex. requires_tools is true only if the request needs an "
    "external tool. Give a one-sentence explanation."
)

JSON_RULE = (
    " Respond with only a JSON object with keys task_type, requires_tools, "
    "and explanation. No prose, no markdown."
)


def classify_structured(
    llm: BaseChatModel,
    request: str,
    *,
    callbacks: list[BaseCallbackHandler] | None = None,
) -> TaskClassification:
    """Classify a request using with_structured_output.

    The model is asked for a TaskClassification directly. The result is
    already a validated object.

    Args:
        llm: A chat model that supports with_structured_output.
        request: The user's request text.

    Returns:
        A validated TaskClassification.

    Raises:
        TypeError: If the runnable returns something other than the schema.
    """
    structured = llm.with_structured_output(TaskClassification)
    result = structured.invoke(
        [SystemMessage(content=CLASSIFY_SYSTEM), HumanMessage(content=request)],
        config={"callbacks": callbacks or []},
    )
    if not isinstance(result, TaskClassification):
        raise TypeError(f"expected TaskClassification, got {type(result).__name__}")
    return result


def classify_manual(llm: BaseChatModel, request: str) -> TaskClassification:
    """Classify a request by asking for JSON and validating it ourselves.

    Args:
        llm: Any chat model.
        request: The user's request text.

    Returns:
        A validated TaskClassification.

    Raises:
        pydantic.ValidationError: If the text is not valid JSON for the schema.
    """
    message = llm.invoke(
        [SystemMessage(content=CLASSIFY_SYSTEM + JSON_RULE), HumanMessage(content=request)]
    )

    return TaskClassification.model_validate_json(_strip_fences(message_text(message)))


def _strip_fences(text: str) -> str:
    """Remove a surrounding markdown code fence if the model added one.

    Args:
        text: Raw model text.

    Returns:
        The text without the opening and closing ``` lines.
    """
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else ""
        cleaned = cleaned.rsplit("```", 1)[0]
    return cleaned.strip()
