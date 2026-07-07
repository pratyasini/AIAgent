"""Tools exposed to the LangChain agent.

Each tool is a plain Python function decorated with ``@tool`` so the agent
can decide when to call it. Keep tools small, deterministic, and well
documented -- the docstring is what the model reads to decide how to use them.
"""

from __future__ import annotations

import ast
import datetime as _dt
import operator
from typing import List

from langchain_core.tools import BaseTool, tool

# Operators allowed inside the calculator. Anything outside this set is
# rejected so we never fall back to ``eval`` on untrusted input.
_ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPERATORS:
        return _ALLOWED_OPERATORS[type(node.op)](
            _eval_node(node.left), _eval_node(node.right)
        )
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPERATORS:
        return _ALLOWED_OPERATORS[type(node.op)](_eval_node(node.operand))
    raise ValueError("Unsupported expression.")


@tool
def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression and return the result.

    Supports +, -, *, /, %, ** and parentheses, e.g. "3 * (4 + 5)".
    """
    try:
        tree = ast.parse(expression, mode="eval")
        return str(_eval_node(tree))
    except (ValueError, SyntaxError, ZeroDivisionError, TypeError) as exc:
        return f"Error: could not evaluate '{expression}' ({exc})."


@tool
def current_time() -> str:
    """Return the current UTC date and time in ISO 8601 format."""
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def get_tools() -> List[BaseTool]:
    """Return the list of tools available to the agent."""
    return [calculator, current_time]
