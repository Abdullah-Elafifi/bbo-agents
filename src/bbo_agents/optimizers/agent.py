"""LLM agent that proposes the next configuration from the labelled history."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..lens import Lens
from ..llm import ChatClient
from ..space import Param
from .base import History

SYSTEM = (
    "You are an expert at optimizing expensive black-box functions. "
    "You choose one configuration at a time to maximize the score. "
    "Balance trying new regions against refining the best results so far, "
    "and never repeat a configuration that has already been evaluated."
)


def fmt(v: float) -> str:
    return f"{v:.4g}"


def describe(p: Param) -> str:
    return f"- {p.name}: {fmt(p.low)} to {fmt(p.high)}" + (" (log scale)" if p.log else "")


class LLMAgent(History):
    def __init__(
        self,
        lens: Lens,
        subject: str,
        client: ChatClient,
        seed: int,
        budget: int,
        temperature: float = 0.7,
    ) -> None:
        super().__init__(len(lens.labels))
        self.lens, self.subject, self.client = lens, subject, client
        self.seed, self.budget, self.temperature = seed, budget, temperature
        self.rng = np.random.default_rng([seed, 4])

    def messages(self) -> list[dict[str, str]]:
        head = "\n".join(
            [
                f"Objective: maximize the score of {self.subject}. Scores lie between 0 and 1.",
                "Parameters:",
                *(describe(p) for p in self.lens.listed),
                "",
                "Evaluations so far, oldest first:",
            ]
        )
        rows = [
            ", ".join(f"{k}={fmt(v)}" for k, v in self.lens.show(u).items()) + f" -> {y:.4f}"
            for u, y in zip(self.points, self.values, strict=True)
        ]
        tail = f"\nEvaluations left: {self.budget - len(self.values)}. "
        if self.values:
            tail += f"Best score so far: {max(self.values):.4f}. "
        tail += "Reply with the next configuration as JSON."
        return [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "\n".join([head, *rows, tail])},
        ]

    def schema(self) -> dict[str, Any]:
        names = [p.name for p in self.lens.listed]
        return {
            "type": "object",
            "properties": {n: {"type": "number"} for n in names},
            "required": names,
            "additionalProperties": False,
        }

    def ask(self) -> tuple[np.ndarray, dict[str, Any]]:
        step = len(self.values)
        meta: dict[str, Any] = {}
        try:
            reply, tokens = self.client.complete_json(
                self.messages(), self.schema(), self.temperature, seed=self.seed * 1000 + step
            )
            meta.update(tokens)
            shown = {p.name: float(reply[p.name]) for p in self.lens.labels}
            if not all(np.isfinite(v) for v in shown.values()):
                raise ValueError("non-finite value")
        except (ValueError, KeyError, TypeError) as e:
            # An unusable reply costs an evaluation, as it would in practice.
            return self.rng.random(self.dim), {**meta, "invalid": str(e)}
        meta["clipped"] = sum(
            not (p.low * (1 - 1e-3) <= shown[p.name] <= p.high * (1 + 1e-3))
            for p in self.lens.labels
        )
        u = self.lens.read(shown)
        meta["duplicate"] = bool(self.points and np.min(np.max(np.abs(self.x - u), axis=1)) < 1e-3)
        return u, meta
