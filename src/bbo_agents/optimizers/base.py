from __future__ import annotations

from typing import Any, Protocol

import numpy as np


class Optimizer(Protocol):
    """Sequential maximizer on the unit cube."""

    def tell(self, u: np.ndarray, y: float) -> None: ...

    def ask(self) -> tuple[np.ndarray, dict[str, Any]]:
        """Next point to evaluate, plus metadata worth logging."""
        ...


class History:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.points: list[np.ndarray] = []
        self.values: list[float] = []

    def tell(self, u: np.ndarray, y: float) -> None:
        self.points.append(np.asarray(u, dtype=float))
        self.values.append(float(y))

    @property
    def x(self) -> np.ndarray:
        return np.array(self.points).reshape(-1, self.dim)

    @property
    def y(self) -> np.ndarray:
        return np.array(self.values)


class Handoff:
    """Let ``first`` make the opening proposals, then switch to ``second``."""

    def __init__(self, first: Optimizer, second: Optimizer, after: int) -> None:
        self.first, self.second, self.left = first, second, after

    def tell(self, u: np.ndarray, y: float) -> None:
        self.first.tell(u, y)
        self.second.tell(u, y)

    def ask(self) -> tuple[np.ndarray, dict[str, Any]]:
        if self.left > 0:
            self.left -= 1
            return self.first.ask()
        return self.second.ask()
