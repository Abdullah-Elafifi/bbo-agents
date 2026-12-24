"""Search spaces. Optimizers work in the unit cube; everything else is a view on it."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Param:
    name: str
    low: float
    high: float
    log: bool = False
    integer: bool = False

    def from_unit(self, u: float) -> float:
        """Map [0, 1] to the native scale, without rounding integers."""
        u = min(max(float(u), 0.0), 1.0)
        if self.log:
            return math.exp(math.log(self.low) + u * (math.log(self.high) - math.log(self.low)))
        return self.low + u * (self.high - self.low)

    def to_unit(self, value: float) -> float:
        value = min(max(float(value), self.low), self.high)
        if self.log:
            span = math.log(self.high) - math.log(self.low)
            return (math.log(value) - math.log(self.low)) / span
        return (value - self.low) / (self.high - self.low)


@dataclass(frozen=True)
class Space:
    params: tuple[Param, ...]

    @property
    def dim(self) -> int:
        return len(self.params)

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.params]

    def decode(self, u: np.ndarray) -> dict[str, float]:
        """Unit vector to a runnable configuration (integers rounded)."""
        out = {}
        for p, x in zip(self.params, u, strict=True):
            v = p.from_unit(x)
            out[p.name] = float(round(v)) if p.integer else v
        return out
