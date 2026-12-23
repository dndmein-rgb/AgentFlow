"""A minimal LCEL chain: prompt | llm | parser."""

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable


def build_summary_chain(llm: BaseChatModel) -> Runnable[dict[str, str], str]:
    """Build a chain that summarizes text in one sentence.

    Input: {"text": "..."}
    Output: a plain str.

    Args:
        llm: The chat model to use.

    Returns:
        A runnable chain with the standard invoke interface.
    """
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Summarize the user's text in one sentence."),
            ("human", "{text}"),
        ]
    )

    return prompt | llm | StrOutputParser()
