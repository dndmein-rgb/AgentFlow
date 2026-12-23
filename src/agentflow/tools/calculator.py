from typing import Literal

from pydantic import BaseModel

from agentflow.errors import ToolError
from agentflow.schemas import ToolSpec


class CalculatorArgs(BaseModel):
    op: Literal["add", "sub", "mul", "div"]
    a: float
    b: float


def calculate(args: CalculatorArgs) -> float:
    match args.op:
        case "add":
            return args.a + args.b
        case "sub":
            return args.a - args.b
        case "mul":
            return args.a * args.b
        case "div":
            if args.b == 0:
                raise ToolError("division by zero")
            return args.a / args.b


def run_calculator(args: BaseModel) -> str:
    if not isinstance(args, CalculatorArgs):
        raise TypeError(f"expected CalculatorArgs, got {type(args).__name__}")
    return str(calculate(args))


CALCULATOR_SPEC = ToolSpec(
    name="calculator",
    description="Perform basic arithmetic on two numbers. op is one of add, sub, mul, div.",
    parameters=CalculatorArgs.model_json_schema(),
)
