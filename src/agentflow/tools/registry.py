from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel

from agentflow.schemas import ToolSpec
from agentflow.tools.calculator import CALCULATOR_SPEC, CalculatorArgs, run_calculator


@dataclass(frozen=True)
class ToolDef:
    spec: ToolSpec
    args_model: type[BaseModel]
    run: Callable[[BaseModel], str]


def default_tools() -> dict[str, ToolDef]:
    calc = ToolDef(spec=CALCULATOR_SPEC, args_model=CalculatorArgs, run=run_calculator)
    return {calc.spec.name: calc}
