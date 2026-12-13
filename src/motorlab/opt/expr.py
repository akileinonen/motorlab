"""Small, safe arithmetic expressions for study specifications.

A study file may define geometry relations (``"geometry.tooth_width":
"tooth_ratio * 2*pi*geometry.stator_gap_radius / geometry.slots"``) and
derived metrics (``"op_loss_copper_dc_W / op_loss_total_W"``).  Expressions
are parsed with :mod:`ast` and only arithmetic, comparisons, conditional
expressions and a fixed set of maths functions are allowed, so a spec written
by an agent or loaded from disk cannot execute code.

Names may be dotted (``geometry.slots``); they are resolved by a callback.
"""
from __future__ import annotations

import ast
import math
import operator as op
from typing import Callable

_BIN = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
        ast.FloorDiv: op.floordiv, ast.Mod: op.mod, ast.Pow: op.pow}
_UNARY = {ast.UAdd: op.pos, ast.USub: op.neg, ast.Not: op.not_}
_CMP = {ast.Lt: op.lt, ast.LtE: op.le, ast.Gt: op.gt, ast.GtE: op.ge, ast.Eq: op.eq,
        ast.NotEq: op.ne}
FUNCTIONS = {
    "min": min, "max": max, "abs": abs, "round": round, "sqrt": math.sqrt, "exp": math.exp,
    "log": math.log, "log10": math.log10, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan, "atan2": math.atan2,
    "floor": math.floor, "ceil": math.ceil, "hypot": math.hypot, "radians": math.radians,
    "degrees": math.degrees,
}
CONSTANTS = {"pi": math.pi, "e": math.e, "mu0": 4e-7 * math.pi}


class ExpressionError(ValueError):
    pass


def _dotted(node) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return None if base is None else f"{base}.{node.attr}"
    return None


class Expression:
    """A parsed expression; ``names`` lists the (dotted) names it reads."""

    def __init__(self, source):
        self.source = str(source)
        try:
            self._tree = ast.parse(self.source.strip(), mode="eval").body
        except SyntaxError as exc:
            raise ExpressionError(f"cannot parse {self.source!r}: {exc.msg}") from None
        self.names: set[str] = set()
        self._check(self._tree)

    def _check(self, n) -> None:
        if isinstance(n, ast.Constant):
            if not isinstance(n.value, (int, float, bool)):
                raise ExpressionError(f"only numbers are allowed in {self.source!r}")
        elif isinstance(n, (ast.Name, ast.Attribute)):
            name = _dotted(n)
            if name is None or name.startswith("_") or "._" in name:
                raise ExpressionError(f"invalid name in {self.source!r}")
            if name not in CONSTANTS:
                self.names.add(name)
        elif isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            self._check(n.left), self._check(n.right)
        elif isinstance(n, ast.UnaryOp) and type(n.op) in _UNARY:
            self._check(n.operand)
        elif isinstance(n, ast.BoolOp):
            [self._check(v) for v in n.values]
        elif isinstance(n, ast.Compare) and all(type(o) in _CMP for o in n.ops):
            self._check(n.left), [self._check(c) for c in n.comparators]
        elif isinstance(n, ast.IfExp):
            self._check(n.test), self._check(n.body), self._check(n.orelse)
        elif isinstance(n, ast.Call):
            if not isinstance(n.func, ast.Name) or n.func.id not in FUNCTIONS or n.keywords:
                raise ExpressionError(f"unknown function in {self.source!r}; "
                                      f"allowed: {sorted(FUNCTIONS)}")
            [self._check(a) for a in n.args]
        else:
            raise ExpressionError(f"unsupported syntax ({type(n).__name__}) in {self.source!r}")

    def __call__(self, resolve: Callable[[str], object]):
        try:
            return self._eval(self._tree, resolve)
        except (KeyError, TypeError) as exc:
            raise ExpressionError(f"cannot evaluate {self.source!r}: {exc}") from None

    def _eval(self, n, r):
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, (ast.Name, ast.Attribute)):
            name = _dotted(n)
            return CONSTANTS[name] if name in CONSTANTS else r(name)
        if isinstance(n, ast.BinOp):
            a, b = self._eval(n.left, r), self._eval(n.right, r)
            if isinstance(n.op, ast.Pow) and abs(b) > 64:
                raise ExpressionError("exponent too large")
            return _BIN[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp):
            return _UNARY[type(n.op)](self._eval(n.operand, r))
        if isinstance(n, ast.BoolOp):
            vals = (self._eval(v, r) for v in n.values)
            return all(vals) if isinstance(n.op, ast.And) else any(vals)
        if isinstance(n, ast.Compare):
            left = self._eval(n.left, r)
            for o, c in zip(n.ops, n.comparators):
                right = self._eval(c, r)
                if not _CMP[type(o)](left, right):
                    return False
                left = right
            return True
        if isinstance(n, ast.IfExp):
            return self._eval(n.body if self._eval(n.test, r) else n.orelse, r)
        if isinstance(n, ast.Call):
            return FUNCTIONS[n.func.id](*[self._eval(a, r) for a in n.args])
        raise ExpressionError("unsupported syntax")          # pragma: no cover


def evaluate(source, resolve: Callable[[str], object]):
    return Expression(source)(resolve)
