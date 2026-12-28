"""Calculations in exact decimals, for the models: a language model guesses the digits (MLX-273).

The text comes from a model. It is read, never run as code: only what is listed here is known.
"""

from __future__ import annotations

import ast
import decimal
from collections.abc import Callable
from decimal import Decimal

LONGEST = 1000
# Enough for the exact product of two numbers of 100 digits.
_DIGITS = 200
# A result that is not exact is shown with fewer digits.
_ROUNDED_DIGITS = 30
_LARGEST_POWER_OF_TEN = 9999
_PI = Decimal("3.14159265358979323846264338327950288419716939937511")
_AS_TYPED = str.maketrans({"×": "*", "·": "*", "÷": "/", "−": "-", "–": "-", "^": "**", "\u00a0": " ", "\u202f": " "})
_PERCENT = "Do not use %: write 15/100 for 15 percent, and mod(a, b) for a remainder."
_KNOWN = "Use + - * / ** ( ) and"


class MathError(ValueError):
    """A calculation that cannot be done, with what the model can change."""


def calculate(text: str) -> tuple[str, bool]:
    """The result, and whether it is exact.

    Raises:
        MathError: with the reason for the model.
    """
    text = text.translate(_AS_TYPED).strip()
    if not text or len(text) > LONGEST:
        raise MathError(f"Write a calculation of 1 to {LONGEST} characters.")
    if "%" in text:
        raise MathError(_PERCENT)
    context = decimal.Context(
        prec=_DIGITS, rounding=decimal.ROUND_HALF_UP, Emin=-_LARGEST_POWER_OF_TEN, Emax=_LARGEST_POWER_OF_TEN,
        traps=[decimal.InvalidOperation, decimal.DivisionByZero, decimal.Overflow],
    )
    with decimal.localcontext(context) as now:
        try:
            result = _value(ast.parse(text, mode="eval").body, text)
        except (SyntaxError, RecursionError, MemoryError):
            raise MathError("This calculation cannot be read. Write it like (12.5 + 3) * 2, without units nor equals sign.") from None
        except decimal.DivisionByZero:
            raise MathError("A division by zero has no result.") from None
        except decimal.Overflow:
            raise MathError("The result is too large.") from None
        except decimal.InvalidOperation:
            raise MathError("This has no result, for example the square root of a negative number.") from None
        is_exact = not now.flags[decimal.Inexact]
        return _written(result if is_exact else _with_digits(result, _ROUNDED_DIGITS)), is_exact


def _with_digits(value: Decimal, digits: int) -> Decimal:
    return decimal.Context(prec=digits, rounding=decimal.ROUND_HALF_UP).plus(value)


def _written(value: Decimal) -> str:
    if not value:
        return "0"
    value = value.normalize()
    return f"{value:f}" if abs(value.adjusted()) <= _DIGITS else str(value)


def _value(node: ast.expr, text: str) -> Decimal:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        # As it is written: 0.1 as a binary number is not 0.1.
        return _number(ast.get_source_segment(text, node) or "")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _value(node.operand, text)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and (operation := _OPERATIONS.get(type(node.op))):
        return operation(_value(node.left, text), _value(node.right, text))
    if isinstance(node, ast.Name) and node.id == "pi":
        decimal.getcontext().flags[decimal.Inexact] = True
        return _PI
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS and not node.keywords:
        return _call(node.func.id, node.args, text)
    if isinstance(node, ast.Tuple):
        raise MathError("Write 1234.5, not 1,234.5: a comma only separates the values of a function.")
    raise MathError(f"{_KNOWN} {', '.join(_FUNCTIONS)}, pi.")


def _number(written: str) -> Decimal:
    try:
        return Decimal(written)
    except decimal.InvalidOperation:
        raise MathError(f"{written[:40]} is not a decimal number.") from None


def _call(name: str, given: list[ast.expr], text: str) -> Decimal:
    nodes = [part for node in given for part in (node.elts if isinstance(node, (ast.List, ast.Tuple)) else [node])]
    function, fewest, most = _FUNCTIONS[name]
    if not fewest <= len(nodes) <= (most or len(nodes)):
        wanted = f"{fewest} value{'s' if fewest > 1 else ''}" if most == fewest else f"{fewest} or more" if most is None else f"{fewest} or {most}"
        raise MathError(f"{name} takes {wanted}, not {len(nodes)}.")
    return function(*(_value(node, text) for node in nodes))


# --- What a calculation can use ---


def _power(base: Decimal, exponent: Decimal) -> Decimal:
    # Those two are exact when they can be, which a general power does not say.
    if exponent == Decimal("0.5"):
        return base.sqrt()
    if exponent < 0 and exponent == exponent.to_integral_value():
        return 1 / base**-exponent
    return base**exponent


def _remainder(value: Decimal, divisor: Decimal) -> Decimal:
    """With the sign of the divisor, as a clock does: mod(-1, 12) is 11."""
    rest = value % divisor
    return rest + divisor if rest and (rest < 0) != (divisor < 0) else rest


def _round(value: Decimal, digits: Decimal = Decimal(0)) -> Decimal:
    if digits != digits.to_integral_value() or abs(digits) > _DIGITS:
        raise MathError("round(value, digits): the digits are a whole number.")
    # Asked for: it does not make the result less exact.
    with decimal.localcontext():
        return value.quantize(Decimal(1).scaleb(-int(digits)))


def _sum(*values: Decimal) -> Decimal:
    return sum(values, Decimal(0))


_OPERATIONS: dict[type[ast.operator], Callable[[Decimal, Decimal], Decimal]] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: _power,
}
# With the fewest and the most values that each one takes. None: no limit.
_FUNCTIONS: dict[str, tuple[Callable[..., Decimal], int, int | None]] = {
    "sqrt": (Decimal.sqrt, 1, 1),
    "round": (_round, 1, 2),
    "floor": (lambda value: value.to_integral_value(decimal.ROUND_FLOOR), 1, 1),
    "ceil": (lambda value: value.to_integral_value(decimal.ROUND_CEILING), 1, 1),
    "abs": (abs, 1, 1),
    "mod": (_remainder, 2, 2),
    "min": (min, 1, None),
    "max": (max, 1, None),
    "sum": (_sum, 1, None),
    "avg": (lambda *values: _sum(*values) / len(values), 1, None),
    "ln": (Decimal.ln, 1, 1),
    "log10": (Decimal.log10, 1, 1),
    "exp": (Decimal.exp, 1, 1),
}
