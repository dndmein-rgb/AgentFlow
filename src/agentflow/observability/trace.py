"""A LangChain callback handler that writes one JSONL record per event."""

import json
import time
from pathlib import Path
from typing import Any, cast
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult


class JsonlTraceHandler(BaseCallbackHandler):
    """Record model and tool calls to a JSONL file.

    Each finished call becomes one line with its name, inputs, outputs,
    latency in milliseconds, and token usage when the provider reports it.

    Tracing is best effort. Any failure while writing is swallowed here
    so that observing a run can never break the run.
    """

    def __init__(self, path: Path) -> None:
        """Create the handler and the file it writes to.

        Args:
            path: JSONL file to append trace records to.
        """
        super().__init__()
        self._path = path
        self._starts: dict[UUID, float] = {}
        self._pending: dict[UUID, dict[str, Any]] = {}

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """Remember the start time and the prompt for a model call."""
        self._starts[run_id] = time.perf_counter()
        prompt = [
            {"type": m.type, "content": _as_text(m.content)} for m in messages[0]
        ]
        self._pending[run_id] = {"kind": "model", "prompt": prompt}

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        """Finish a model call and write its record."""
        record = self._pending.pop(run_id, {"kind": "model"})
        generation = response.generations[0][0] if response.generations else None
        text = generation.text if generation is not None else ""
        usage = _usage(generation)
        record.update(
            {
                "output": text,
                "latency_ms": self._elapsed_ms(run_id),
                **usage,
            }
        )
        self._write(run_id, record)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        """Record a failed model call so failures appear in the trace."""
        record = self._pending.pop(run_id, {"kind": "model"})
        record.update(
            {
                "error": f"{type(error).__name__}: {error}",
                "latency_ms": self._elapsed_ms(run_id),
            }
        )
        self._write(run_id, record)

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """Remember the start time and input for a tool call."""
        self._starts[run_id] = time.perf_counter()
        name = serialized.get("name", "unknown")
        self._pending[run_id] = {"kind": "tool", "tool": name, "input": input_str}

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        """Finish a tool call and write its record."""
        record = self._pending.pop(run_id, {"kind": "tool"})
        record.update({"output": str(output), "latency_ms": self._elapsed_ms(run_id)})
        self._write(run_id, record)

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        """Record a failed tool call."""
        record = self._pending.pop(run_id, {"kind": "tool"})
        record.update(
            {
                "error": f"{type(error).__name__}: {error}",
                "latency_ms": self._elapsed_ms(run_id),
            }
        )
        self._write(run_id, record)

    def _elapsed_ms(self, run_id: UUID) -> float | None:
        """Return milliseconds since the matching start event, if we saw one."""
        started = self._starts.pop(run_id, None)
        if started is None:
            return None
        return round((time.perf_counter() - started) * 1000, 2)

    def _write(self, run_id: UUID, record: dict[str, Any]) -> None:
        """Append one record. Never raises."""
        record["run_id"] = str(run_id)
        try:
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, default=str) + "\n")
        except OSError:
            # Tracing must not break the agent. A lost line is acceptable here.
            pass


def _usage(generation: Any) -> dict[str, int | None]:
    """Read token counts from a generation if the provider reported them.

    Args:
        generation: A LangChain generation object, or None.

    Returns:
        A dict with input_tokens, output_tokens, and total_tokens. Values
        are None when the provider did not report them.
    """
    message = getattr(generation, "message", None)
    usage = cast(
        dict[str, int | None],
        getattr(message, "usage_metadata", None) or {},
    )

    return {
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "total_tokens": usage.get("total_tokens"),
    }


def _as_text(content: Any) -> str:
    """Flatten message content to a string for the trace."""
    if isinstance(content, str):
        return content
    return json.dumps(content, default=str)