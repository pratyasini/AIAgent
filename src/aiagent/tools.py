"""Tools made available to the agent."""

from __future__ import annotations

import ast
import datetime as _dt
import operator
from typing import Callable

from langchain_core.tools import tool

_ALLOWED_BINOPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_ALLOWED_UNARYOPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_node(node: ast.AST) -> float:
    """Safely evaluate a parsed arithmetic expression node."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        return _ALLOWED_BINOPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
        return _ALLOWED_UNARYOPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("Unsupported or unsafe expression.")


@tool
def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression.

    Supports +, -, *, /, //, %, ** and parentheses. Example: "3 * (4 + 5)".
    """
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_node(tree.body)
    except (ValueError, SyntaxError, ZeroDivisionError) as exc:
        return f"Could not evaluate '{expression}': {exc}"
    return str(result)


@tool
def current_datetime() -> str:
    """Return the current UTC date and time in ISO 8601 format."""
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def get_tools() -> list:
    """Return the list of tools available to the agent."""
    return [calculator, current_datetime]
