"""What the agent is told about each coordinate.

A lens pairs every true coordinate with a label (name, range, scale). The objective never
changes, only the label does:

* ``true``      each coordinate carries its own label
* ``anonymous`` labels are x1..xd on [0, 1]
* ``permuted``  labels are real but attached to the wrong coordinates

Values are shown on the label's scale and mapped back through it, so a point keeps its
position in the unit cube under every lens.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np

from .space import Param, Space

LensName = Literal["true", "anonymous", "permuted"]
LENSES: tuple[LensName, ...] = get_args(LensName)


def derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform random permutation with no fixed point."""
    if n < 2:
        raise ValueError("a derangement needs at least two items")
    while True:
        perm = rng.permutation(n)
        if not np.any(perm == np.arange(n)):
            return perm


@dataclass(frozen=True)
class Lens:
    labels: tuple[Param, ...]  # labels[i] is what coordinate i is called
    order: tuple[int, ...]  # order in which coordinates are listed to the agent

    @classmethod
    def build(cls, name: LensName, space: Space, seed: int) -> Lens:
        rng = np.random.default_rng([seed, 7919])
        own = tuple(range(space.dim))
        if name == "true":
            return cls(space.params, own)
        if name == "anonymous":
            return cls(tuple(Param(f"x{i + 1}", 0.0, 1.0) for i in own), own)
        if name == "permuted":
            perm = derangement(space.dim, rng)
            labels = tuple(space.params[j] for j in perm)
            # List labels in their usual order so the prompt looks like the true one.
            return cls(labels, tuple(int(i) for i in np.argsort(perm)))
        raise ValueError(f"unknown lens: {name}")

    @property
    def listed(self) -> list[Param]:
        return [self.labels[i] for i in self.order]

    def show(self, u: np.ndarray) -> dict[str, float]:
        return {self.labels[i].name: self.labels[i].from_unit(u[i]) for i in self.order}

    def read(self, shown: Mapping[str, float]) -> np.ndarray:
        return np.array([p.to_unit(shown[p.name]) for p in self.labels])
