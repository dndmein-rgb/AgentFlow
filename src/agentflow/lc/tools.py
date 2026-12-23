"""LangChain version of the Phase 2 calculator tool.

Behavior matches tools/calculator.py. The difference is that @tool
generates the description and wires the tool into LangChain.
"""

from typing import Literal

from langchain_core.tools import ToolException, tool

from agentflow.errors import ToolError
from agentflow.tools.calculator import CalculatorArgs, calculate


@tool(name_or_callable="calculator", args_schema=CalculatorArgs)
def calculator(op: Literal["add", "sub", "mul", "div"], a: float, b: float) -> str:
    """Perform basic arithmetic on two numbers. op is one of add, sub, mul, div."""
    try:
        return str(calculate(CalculatorArgs(op=op, a=a, b=b)))
    except ToolError as exc:
        # handle_tool_error=True turns this into an error ToolMessage.
        raise ToolException(str(exc)) from exc


calculator.handle_tool_error = True
