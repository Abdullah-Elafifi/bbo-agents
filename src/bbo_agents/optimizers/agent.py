"""LLM agent that proposes the next configuration from the labelled history."""

from __future__ import annotations

import json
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

REPEATED = (
    "That configuration has already been evaluated, so running it again gives no information. "
    "Propose one that differs from every row above."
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
        max_retries: int = 3,
        plan: bool = True,
    ) -> None:
        super().__init__(len(lens.labels))
        self.lens, self.subject, self.client = lens, subject, client
        self.seed, self.budget, self.temperature = seed, budget, temperature
        self.max_retries, self.plan = max_retries, plan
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
        tail += (
            "Reply with JSON: a one-sentence plan, then the next configuration."
            if self.plan
            else "Reply with the next configuration as JSON."
        )
        return [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "\n".join([head, *rows, tail])},
        ]

    def schema(self) -> dict[str, Any]:
        names = [p.name for p in self.lens.listed]
        config = {
            "type": "object",
            "properties": {n: {"type": "number"} for n in names},
            "required": names,
            "additionalProperties": False,
        }
        fields: dict[str, Any] = {"config": config}
        if self.plan:
            fields = {"plan": {"type": "string", "maxLength": 200}, **fields}
        return {
            "type": "object",
            "properties": fields,
            "required": list(fields),
            "additionalProperties": False,
        }

    def _parse(self, reply: dict[str, Any]) -> tuple[np.ndarray, int]:
        shown = {p.name: float(reply["config"][p.name]) for p in self.lens.labels}
        if not all(np.isfinite(v) for v in shown.values()):
            raise ValueError("non-finite value")
        outside = sum(
            not (p.low * (1 - 1e-3) <= shown[p.name] <= p.high * (1 + 1e-3))
            for p in self.lens.labels
        )
        return self.lens.read(shown), outside

    def _seen(self, u: np.ndarray) -> bool:
        return bool(self.points) and float(np.min(np.max(np.abs(self.x - u), axis=1))) < 1e-3

    def ask(self) -> tuple[np.ndarray, dict[str, Any]]:
        messages = self.messages()
        meta: dict[str, Any] = {"prompt_tokens": 0, "completion_tokens": 0, "retries": 0}
        u = None
        for attempt in range(self.max_retries + 1):
            meta["retries"] = attempt
            try:
                reply, tokens = self.client.complete_json(
                    messages,
                    self.schema(),
                    min(self.temperature + 0.2 * attempt, 1.3),
                    seed=self.seed * 100_000 + len(self.values) * 100 + attempt,
                )
                for k, v in tokens.items():
                    meta[k] += v
                u, meta["clipped"] = self._parse(reply)
            except (ValueError, KeyError, TypeError) as e:
                meta["error"] = str(e)
                continue
            if not self._seen(u):
                return u, meta
            if attempt == 0:
                messages = [
                    *messages,
                    {"role": "assistant", "content": json.dumps(reply)},
                    {"role": "user", "content": REPEATED},
                ]
        if u is None:
            # Nothing usable came back. It still costs an evaluation, as it would in practice.
            return self.rng.random(self.dim), {**meta, "invalid": True}
        return u, {**meta, "duplicate": True}
