"""Bounded worker for exact polynomial identities and closed arithmetic expressions."""

import ast
import itertools
import json
import re
import resource
import sys
from typing import Any

if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024**2,) * 2)
    resource.setrlimit(resource.RLIMIT_CPU, (4, 4))

import sympy as sp


def expression(text: str, symbolic: bool) -> Any:
    if not re.fullmatch(r"[a-zA-Z0-9. +*/()^-]{1,240}", text):
        raise ValueError
    text = text.replace("^", "**")
    tree = ast.parse(text.strip(), mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 96:
        raise ValueError

    def build(node: ast.expr) -> Any:
        match node:
            case ast.Constant():
                raw = ast.get_source_segment(text.strip(), node) or ""
                if not re.fullmatch(r"(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d{1,2})?", raw):
                    raise ValueError
                return sp.Rational(raw)
            case ast.Name(id=name) if symbolic and re.fullmatch("[a-zA-Z]", name):
                return sp.Symbol(name, real=True)  # type: ignore[no-untyped-call]
            case ast.UnaryOp(op=ast.USub(), operand=value):
                return -build(value)
            case ast.UnaryOp(op=ast.UAdd(), operand=value):
                return build(value)
            case ast.BinOp(left=a, op=ast.Add(), right=b):
                return build(a) + build(b)
            case ast.BinOp(left=a, op=ast.Sub(), right=b):
                return build(a) - build(b)
            case ast.BinOp(left=a, op=ast.Mult(), right=b):
                return build(a) * build(b)
            case ast.BinOp(left=a, op=ast.Div(), right=b):
                denominator = build(b)
                if denominator.free_symbols or denominator.is_zero is not False:
                    raise ValueError
                return build(a) / denominator
            case ast.BinOp(left=a, op=ast.Pow(), right=ast.Constant(value=n)) if (
                type(n) is int and 1 <= n <= 12
            ):
                return build(a) ** n
            case ast.Call(func=ast.Name(id=f), args=[arg], keywords=[]) if not symbolic:
                functions = {
                    "sqrt": sp.sqrt,
                    "sin": sp.sin,
                    "cos": sp.cos,
                    "exp": sp.exp,
                    "log": sp.log,
                }
                value = functions[f](build(arg))
                if value.is_real is not True or value.is_finite is not True:
                    raise ValueError
                return value
        raise ValueError

    return build(tree.body)


def rounded(statement: str, absolute: float, relative: float) -> tuple[str, str]:
    """Check a calculation from a sentence, where '=' often means a rounded result."""
    left, right = statement.removeprefix("rounded:").split("=")
    a, b = expression(left, False), expression(right, False)
    places = re.fullmatch(r"\s*-?\d*\.(\d+)(?:[eE]([-+]?\d+))?\s*", right)
    half = sp.Rational(0)
    if places:
        half = sp.Rational(10) ** (int(places[2] or 0) - len(places[1])) / 2
    scale = max(abs(a.evalf(50)), abs(b.evalf(50)))
    limit = max(half, sp.Rational(str(absolute)), sp.Rational(str(relative)) * scale)
    # Floating-point output differs from the exact result in its last digits.
    passed = abs((a - b).evalf(50)) <= limit
    return ("passed" if passed else "failed"), "Recomputed at 50 digits."


def check(statement: str, absolute: float, relative: float) -> tuple[str, str]:
    if statement.startswith("rounded:"):
        return rounded(statement, absolute, relative)
    identity = statement.startswith("identity:")
    left, op, right = re.split(r"(~=|≈|==|=)", statement.removeprefix("identity:").strip())
    a, b = expression(left, identity), expression(right, identity)
    diff = a - b
    if identity:
        if op not in {"=", "=="} or len(diff.free_symbols) > 3:
            raise ValueError
        expanded = sp.expand(diff)  # type: ignore[no-untyped-call]
        if expanded == 0:
            return "passed", "Exact polynomial expansion gave zero over the reals."
        symbols = sorted(expanded.free_symbols, key=str)
        for point in itertools.product((0, 1, -1, 2, -2, 3), repeat=len(symbols)):
            sample = dict(zip(symbols, point, strict=True))
            error = expanded.subs(sample)
            if error != 0:
                return "failed", f"Counterexample {sample} gives residual {error}."[:240]
        return "failed", "Exact polynomial expansion gave a nonzero polynomial."
    if op in {"=", "=="}:
        if diff.is_zero is None:
            raise ValueError
        if diff.is_zero:
            return "passed", "Independent exact recomputation gave zero residual."
        return "failed", f"Independent exact recomputation gave residual {diff}."[:240]

    error = abs(diff.evalf(50, strict=True))
    scale = max(abs(a.evalf(50, strict=True)), abs(b.evalf(50, strict=True)))
    limit = max(sp.Rational(str(absolute)), sp.Rational(str(relative)) * scale)
    passed = error <= limit
    return ("passed" if passed else "failed"), (
        f"Independent recomputation at 50 digits. Residual {error.evalf(8)}, "
        f"limit {limit.evalf(8)} (atol={absolute}, rtol={relative})."
    )


if __name__ == "__main__":
    statements, absolute, relative = json.load(sys.stdin)
    results = []
    for statement in statements:
        try:
            results.append(check(statement, absolute, relative))
        except Exception:  # noqa: BLE001
            results.append(("inconclusive", "Unsupported expression or undefined operation."))
    print(json.dumps(results))
