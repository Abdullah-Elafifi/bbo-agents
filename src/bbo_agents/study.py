"""The fixed study design: which tasks, which references, which comparisons."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .benchmarks import SCENARIOS, Task, task_ids
from .optimizers.classical import sobol_design
from .runner import METHODS, Job

TASKS_PER_SCENARIO = 8
SEEDS = (0, 1, 2)
MIN_GAP = 0.02

PRIMARY = (
    ("llm-permuted", "llm-anonymous"),
    ("llm-true", "llm-anonymous"),
    ("llm-true", "gp"),
)
SECONDARY = (
    ("llm-true", "random"),
    ("llm-anonymous", "random"),
    ("llm-permuted", "random"),
    ("gp", "random"),
    ("llm-gp", "gp"),
    ("llm-gp", "llm-true"),
)
POST_HOC = (("llm-true", "llm-permuted"),)  # added after seeing the results


def reference(task: Task, n: int = 2**14, rounds: int = 8) -> dict[str, float]:
    """Median random score, and the best score from a large sample plus local refinement."""
    u = sobol_design(task.space.dim, n, seed=99)
    y = task.evaluate_many(u)
    median = float(np.median(y))
    rng = np.random.default_rng(99)
    top = u[np.argsort(-y)[:32]]
    best = float(y.max())
    for k in range(rounds):
        noise = rng.normal(0, 0.15 * 0.6**k, (32, len(top), task.space.dim))
        cand = np.vstack([top, np.clip(top + noise, 0, 1).reshape(-1, task.space.dim)])
        score = task.evaluate_many(cand)
        top = cand[np.argsort(-score)[:32]]
        best = max(best, float(score.max()))
    return {"median": median, "best": best}


def choose_tasks(seed: int = 2026) -> dict[str, dict[str, float]]:
    """Random draw of tasks where tuning matters (best beats median by at least MIN_GAP)."""
    rng = np.random.default_rng(seed)
    out: dict[str, dict[str, float]] = {}
    for scenario in SCENARIOS:
        kept = 0
        for tid in rng.permutation(task_ids(scenario)):
            ref = reference(Task(scenario, str(tid)))
            if ref["best"] - ref["median"] >= MIN_GAP:
                out[f"{scenario}/{tid}"] = ref
                kept += 1
            if kept == TASKS_PER_SCENARIO:
                break
    return out


def load_tasks(path: Path) -> dict[str, dict[str, float]]:
    return json.loads(path.read_text(encoding="utf-8"))


def jobs(tasks: dict[str, dict[str, float]], methods: tuple[str, ...] = METHODS) -> list[Job]:
    """Seeds vary slowest so that an interrupted run still covers every task."""
    out = []
    for seed in SEEDS:
        for key in tasks:
            scenario, task_id = key.split("/")
            out += [Job(m, scenario, task_id, seed) for m in methods]
    return out
