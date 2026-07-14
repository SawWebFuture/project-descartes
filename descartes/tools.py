"""Pydantic-schemed tools — the only admissible evidence in this loop."""

from __future__ import annotations

import ast
import io
import math
import operator
from contextlib import redirect_stdout
from typing import Any

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Schemas — type-safe LLM ↔ Python boundary
# ---------------------------------------------------------------------------


class ExecutePythonArgs(BaseModel):
    """Run a short Python snippet and return stdout + the final expression value."""

    code: str = Field(
        ...,
        description=(
            "Python source to execute. Prefer pure computation. "
            "`math` is preloaded — do not import. "
            "Print values you need to observe. The last expression's value is also returned."
        ),
        min_length=1,
        max_length=4000,
    )

    @field_validator("code")
    @classmethod
    def reject_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("code must not be empty")
        return value


class CalculateArgs(BaseModel):
    """Evaluate a single arithmetic expression with operators + - * / ** // % and parentheses."""

    expression: str = Field(
        ...,
        description="Arithmetic expression, e.g. '(2 ** 10) / 3 + 7'.",
        min_length=1,
        max_length=500,
    )


# ---------------------------------------------------------------------------
# Implementations — physical proofs, not opinions
# ---------------------------------------------------------------------------

_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "sum": sum,
    "len": len,
    "range": range,
    "enumerate": enumerate,
    "zip": zip,
    "sorted": sorted,
    "list": list,
    "dict": dict,
    "set": set,
    "tuple": tuple,
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "print": print,
    "pow": pow,
}

_SAFE_GLOBALS: dict[str, Any] = {
    "__builtins__": _SAFE_BUILTINS,
    "math": math,
}


def execute_python(args: ExecutePythonArgs) -> str:
    """Execute code in a restricted Python runtime and return observed output."""
    try:
        tree = ast.parse(args.code, mode="exec")
    except SyntaxError as exc:
        return f"error: {exc}"

    body = tree.body
    last_value: Any = None
    buffer = io.StringIO()
    local_ns: dict[str, Any] = {}

    try:
        with redirect_stdout(buffer):
            if body and isinstance(body[-1], ast.Expr):
                # Run all-but-last as statements, eval the final expression.
                preamble = ast.Module(body=body[:-1], type_ignores=[])
                exec(compile(preamble, "<descartes>", "exec"), _SAFE_GLOBALS, local_ns)
                last_expr = ast.Expression(body[-1].value)
                last_value = eval(
                    compile(last_expr, "<descartes>", "eval"),
                    _SAFE_GLOBALS,
                    local_ns,
                )
            else:
                exec(compile(tree, "<descartes>", "exec"), _SAFE_GLOBALS, local_ns)
    except Exception as exc:  # noqa: BLE001 — surface raw proof failure to the model
        return f"error: {exc}"

    stdout = buffer.getvalue()
    parts: list[str] = []
    if stdout:
        parts.append(f"stdout:\n{stdout.rstrip()}")
    if last_value is not None:
        parts.append(f"result: {last_value!r}")
    if not parts:
        parts.append("(no stdout, no result)")
    return "\n".join(parts)


_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_arith(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_arith(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_arith(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_arith(node.left)
        right = _eval_arith(node.right)
        return _BIN_OPS[type(node.op)](left, right)
    raise ValueError(f"disallowed node in expression: {type(node).__name__}")


def calculate(args: CalculateArgs) -> str:
    """Evaluate a pure arithmetic expression and return the numeric result."""
    try:
        tree = ast.parse(args.expression, mode="eval")
        value = _eval_arith(tree)
    except Exception as exc:  # noqa: BLE001 — surface raw proof failure to the model
        return f"error: {exc}"
    return f"result: {value!r}"
