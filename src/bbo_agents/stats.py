"""Regret and paired inference. The task is the unit of replication, not the seed."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd


def sign_flip_test(diff: np.ndarray, n: int = 100_000, seed: int = 0) -> float:
    """Two-sided paired permutation p-value for a zero mean difference."""
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n, len(diff)))
    null = np.abs(signs @ diff) / len(diff)
    return float((1 + np.sum(null >= abs(diff.mean()) - 1e-12)) / (n + 1))


def bootstrap_ci(
    diff: np.ndarray, strata: Sequence[str], n: int = 20_000, seed: int = 0, level: float = 0.95
) -> tuple[float, float]:
    """Percentile interval for the mean, resampling tasks within each scenario."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(strata)
    total = np.zeros(n)
    for s in np.unique(labels):
        d = diff[labels == s]
        total += rng.choice(d, size=(n, len(d))).sum(axis=1)
    lo, hi = np.quantile(total / len(diff), [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def holm(p: Sequence[float]) -> list[float]:
    order = np.argsort(p)
    out = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        out[i] = min(running, 1.0)
    return out.tolist()


def regret_table(records: list[dict[str, Any]], refs: dict[str, dict[str, float]]) -> pd.DataFrame:
    """One row per run and step, with best-so-far normalized regret.

    0 is the best score known for the task and 1 is the median random configuration.
    """
    best = {k: v["best"] for k, v in refs.items()}
    for r in records:
        key = f"{r['scenario']}/{r['task_id']}"
        best[key] = max(best[key], *r["values"])
    rows = []
    for r in records:
        key = f"{r['scenario']}/{r['task_id']}"
        gap = best[key] - refs[key]["median"]
        for step, v in enumerate(np.maximum.accumulate(r["values"]), 1):
            rows.append((r["method"], r["scenario"], key, r["seed"], step, (best[key] - v) / gap))
    return pd.DataFrame(rows, columns=["method", "scenario", "task", "seed", "step", "regret"])


def summarize(table: pd.DataFrame, n_init: int) -> pd.DataFrame:
    """Per-task scores: mean regret after the initial design, and final regret."""
    searched = table[table.step > n_init]
    keys = ["scenario", "task", "method"]
    anytime = searched.groupby(keys).regret.mean().rename("anytime")
    final = table[table.step == table.step.max()].groupby(keys).regret.mean().rename("final")
    return pd.concat([anytime, final], axis=1).reset_index()


def compare(
    scores: pd.DataFrame, pairs: Sequence[tuple[str, str]], metric: str = "anytime"
) -> pd.DataFrame:
    """Paired differences a - b. Negative means a has lower regret."""
    wide = scores.pivot(index=["scenario", "task"], columns="method", values=metric)
    rows = []
    for a, b in pairs:
        d = (wide[a] - wide[b]).dropna()
        diff = d.to_numpy()
        lo, hi = bootstrap_ci(diff, d.index.get_level_values("scenario").tolist())
        rows.append(
            {
                "a": a, "b": b, "tasks": len(diff), "diff": diff.mean(), "lo": lo, "hi": hi,
                "a_wins": int((diff < 0).sum()), "p": sign_flip_test(diff),
            }
        )  # fmt: skip
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p.tolist())
    return out
