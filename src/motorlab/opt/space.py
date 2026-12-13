"""Design-variable spaces.

Every optimizer works in the unit hypercube ``u in [0, 1]^d``; the space maps
``u`` to a design dictionary (``decode``) and back (``encode``).  Discrete
variables (integers, catalogue choices such as wire gauges) occupy equal-width
bins of their axis, so any continuous optimizer can be used unchanged and the
decoded design is always a buildable one.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import log, exp
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class Real:
    """Continuous variable on [lo, hi]; ``log=True`` spaces it logarithmically."""
    name: str
    lo: float
    hi: float
    log: bool = False
    unit: str = ""
    doc: str = ""

    kind = "real"
    discrete = False

    def __post_init__(self):
        if not self.hi > self.lo:
            raise ValueError(f"{self.name}: need hi > lo")
        if self.log and self.lo <= 0:
            raise ValueError(f"{self.name}: log scale needs lo > 0")

    def decode(self, u: float) -> float:
        u = min(max(float(u), 0.0), 1.0)
        if self.log:
            return exp(log(self.lo) + u * (log(self.hi) - log(self.lo)))
        return self.lo + u * (self.hi - self.lo)

    def encode(self, v: float) -> float:
        if self.log:
            u = (log(v) - log(self.lo)) / (log(self.hi) - log(self.lo))
        else:
            u = (v - self.lo) / (self.hi - self.lo)
        if not -1e-9 <= u <= 1 + 1e-9:
            raise ValueError(f"{self.name}={v} outside [{self.lo}, {self.hi}]")
        return min(max(u, 0.0), 1.0)

    def to_dict(self) -> dict:
        return {"type": "real", "name": self.name, "lo": self.lo, "hi": self.hi,
                "log": self.log, "unit": self.unit, "doc": self.doc}


class _Binned:
    """Shared behaviour of variables with n discrete levels on [0, 1]."""
    discrete = True

    @property
    def n(self) -> int:  # pragma: no cover - overridden
        raise NotImplementedError

    def index(self, u: float) -> int:
        return min(max(int(np.floor(float(u) * self.n)), 0), self.n - 1)

    def centre(self, i: int) -> float:
        return (i + 0.5) / self.n


@dataclass(frozen=True)
class Integer(_Binned):
    """Integer variable on lo..hi inclusive (optionally in steps)."""
    name: str
    lo: int
    hi: int
    step: int = 1
    unit: str = ""
    doc: str = ""

    kind = "integer"

    def __post_init__(self):
        if self.step < 1 or self.hi < self.lo or (self.hi - self.lo) % self.step:
            raise ValueError(f"{self.name}: need lo <= hi with hi - lo a multiple of step")

    @property
    def n(self) -> int:
        return (self.hi - self.lo) // self.step + 1

    def decode(self, u: float) -> int:
        return self.lo + self.step * self.index(u)

    def encode(self, v: int) -> float:
        i, r = divmod(int(v) - self.lo, self.step)
        if int(v) != v or r or not 0 <= i < self.n:
            raise ValueError(f"{self.name}={v} is not an allowed level")
        return self.centre(i)

    def to_dict(self) -> dict:
        return {"type": "integer", "name": self.name, "lo": self.lo, "hi": self.hi,
                "step": self.step, "unit": self.unit, "doc": self.doc}


@dataclass(frozen=True)
class Choice(_Binned):
    """One value out of a catalogue (wire sizes, magnet grades, ...).

    Order the values so that neighbours are similar (e.g. ascending diameter):
    optimizers treat the axis as ordinal.
    """
    name: str
    values: tuple
    unit: str = ""
    doc: str = ""

    kind = "choice"

    def __post_init__(self):
        object.__setattr__(self, "values", tuple(self.values))
        if len(self.values) < 1 or len(set(self.values)) != len(self.values):
            raise ValueError(f"{self.name}: values must be non-empty and unique")

    @property
    def n(self) -> int:
        return len(self.values)

    def decode(self, u: float) -> Any:
        return self.values[self.index(u)]

    def encode(self, v: Any) -> float:
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            for i, x in enumerate(self.values):
                if isinstance(x, (int, float)) and abs(x - v) <= 1e-9 * max(1.0, abs(x)):
                    return self.centre(i)
        elif v in self.values:
            return self.centre(self.values.index(v))
        raise ValueError(f"{self.name}={v!r} is not one of the allowed values")

    def to_dict(self) -> dict:
        return {"type": "choice", "name": self.name, "values": list(self.values),
                "unit": self.unit, "doc": self.doc}


Variable = Real | Integer | Choice


def variable_from_dict(d: dict) -> Variable:
    d = dict(d)
    t = d.pop("type")
    cls = {"real": Real, "integer": Integer, "choice": Choice}[t]
    return cls(**d)


class Space:
    """Ordered collection of design variables."""

    def __init__(self, variables: Sequence[Variable]):
        self.variables = list(variables)
        names = [v.name for v in self.variables]
        if len(set(names)) != len(names):
            raise ValueError("duplicate variable names")
        if not names:
            raise ValueError("a space needs at least one variable")
        self.names = names

    @property
    def dim(self) -> int:
        return len(self.variables)

    @property
    def discrete_mask(self) -> np.ndarray:
        return np.array([v.discrete for v in self.variables])

    def __getitem__(self, name: str) -> Variable:
        return self.variables[self.names.index(name)]

    def decode(self, u) -> dict:
        u = np.asarray(u, dtype=float)
        if u.shape != (self.dim,):
            raise ValueError(f"expected a vector of length {self.dim}")
        return {v.name: v.decode(x) for v, x in zip(self.variables, u)}

    def encode(self, design: dict) -> np.ndarray:
        missing = [n for n in self.names if n not in design]
        if missing:
            raise ValueError(f"design is missing variables: {missing}")
        return np.array([v.encode(design[v.name]) for v in self.variables])

    def snap(self, u) -> np.ndarray:
        """Project ``u`` onto the cube and move discrete coordinates to bin centres.

        ``decode(snap(u)) == decode(u)``; two vectors with the same snapped
        value are the same design.
        """
        u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        out = u.copy()
        for i, v in enumerate(self.variables):
            if v.discrete:
                out[..., i] = (np.minimum(np.floor(u[..., i] * v.n), v.n - 1) + 0.5) / v.n
        return out

    def sample(self, n: int, seed=None, method: str = "lhs") -> np.ndarray:
        """``n`` points in the unit cube: "lhs", "sobol" or "uniform"."""
        from .sampling import sample_unit
        return sample_unit(n, self.dim, seed, method)

    def to_dict(self) -> list[dict]:
        return [v.to_dict() for v in self.variables]

    @classmethod
    def from_dict(cls, items: list[dict]) -> "Space":
        return cls([variable_from_dict(d) for d in items])
