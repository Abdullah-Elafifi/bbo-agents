"""Run studies. Every method starts a (task, seed) pair from the same initial design."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .benchmarks import Task
from .lens import LENSES, Lens
from .llm import ChatClient
from .optimizers.agent import LLMAgent
from .optimizers.base import Handoff, Optimizer
from .optimizers.classical import CMAES, TPE, GaussianProcessEI, RandomSearch, sobol_design

log = logging.getLogger(__name__)

N_INIT = 5
BUDGET = 25

CLASSICAL: dict[str, Callable[[int, int], Optimizer]] = {
    "random": RandomSearch,
    "gp": GaussianProcessEI,
    "tpe": TPE,
    "cmaes": CMAES,
}
AGENTS = {f"llm-{lens}": lens for lens in LENSES}
HYBRID = "llm-gp"  # true labels for the first proposals, then the GP
HANDOFF = 5
METHODS = (*CLASSICAL, *AGENTS, HYBRID)


@dataclass(frozen=True)
class Job:
    method: str
    scenario: str
    task_id: str
    seed: int

    @property
    def key(self) -> str:
        return f"{self.method}|{self.scenario}|{self.task_id}|{self.seed}"


def make_optimizer(job: Job, task: Task, client: ChatClient | None, budget: int) -> Optimizer:
    if job.method in CLASSICAL:
        return CLASSICAL[job.method](task.space.dim, job.seed)
    lens_name = AGENTS.get(job.method, "true")
    if client is None:
        raise ValueError("LLM methods need a client")
    subject = (
        "an unknown function"
        if lens_name == "anonymous"
        else f"a {task.title}, measured as validation accuracy"
    )
    lens = Lens.build(lens_name, task.space, job.seed)
    agent = LLMAgent(lens, subject, client, job.seed, budget)
    if job.method == HYBRID:
        return Handoff(agent, GaussianProcessEI(task.space.dim, job.seed), HANDOFF)
    return agent


def run_job(
    job: Job, client: ChatClient | None = None, budget: int = BUDGET, n_init: int = N_INIT
) -> dict[str, Any]:
    task = Task(job.scenario, job.task_id)
    opt = make_optimizer(job, task, client, budget)
    start = time.perf_counter()
    points, values, meta = [], [], []
    for u in sobol_design(task.space.dim, n_init, job.seed):
        y = task.evaluate(u)
        opt.tell(u, y)
        points.append(u)
        values.append(y)
    while len(values) < budget:
        u, info = opt.ask()
        y = task.evaluate(u)
        opt.tell(u, y)
        points.append(u)
        values.append(y)
        meta.append(info)
    return {
        **asdict(job),
        "values": [round(v, 6) for v in values],
        "points": np.round(points, 5).tolist(),
        "meta": meta,
        "seconds": round(time.perf_counter() - start, 2),
    }


def read_results(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_all(
    jobs: Iterable[Job], out: Path, client: ChatClient | None = None, workers: int = 4
) -> int:
    """Run the jobs that are not in ``out`` yet. Safe to interrupt and restart."""
    done = {Job(r["method"], r["scenario"], r["task_id"], r["seed"]).key for r in read_results(out)}
    todo = [j for j in jobs if j.key not in done]
    out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    failed = 0
    with ThreadPoolExecutor(workers) as pool, out.open("a", encoding="utf-8") as f:
        futures = {pool.submit(run_job, j, client): j for j in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                record = fut.result()
            except Exception:
                failed += 1
                log.exception("failed: %s", futures[fut].key)
                continue
            with lock:
                f.write(json.dumps(record, separators=(",", ":")) + "\n")
                f.flush()
            log.info("%d/%d %s best=%.4f", i, len(todo), futures[fut].key, max(record["values"]))
    return failed
