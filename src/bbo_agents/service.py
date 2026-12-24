"""Ask/tell HTTP API, so any training job can use these optimizers.

Studies live in memory: run a single worker, and treat a restart as a reset.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from typing import Annotated, Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from .lens import Lens
from .llm import ChatClient, LLMError
from .optimizers.agent import LLMAgent
from .optimizers.base import Handoff, Optimizer
from .optimizers.classical import CMAES, TPE, GaussianProcessEI, RandomSearch, sobol_design
from .space import Param, Space

MAX_STUDIES = 1000


class ParamIn(BaseModel):
    name: Annotated[str, Field(min_length=1, max_length=100)]
    low: FiniteFloat
    high: FiniteFloat
    log: bool = False
    integer: bool = False

    @model_validator(mode="after")
    def check_range(self) -> ParamIn:
        if self.low >= self.high:
            raise ValueError("low must be below high")
        if self.log and self.low <= 0:
            raise ValueError("log scale needs a positive lower bound")
        return self


class StudyIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    params: Annotated[list[ParamIn], Field(min_length=1, max_length=50)]
    method: Literal["random", "gp", "tpe", "cmaes", "llm", "llm-gp"] = "gp"
    subject: Annotated[str, Field(max_length=300)] = "a machine learning model"
    budget: Annotated[int, Field(ge=1, le=1000)] = 25
    n_init: Annotated[int, Field(ge=1, le=100)] = 5
    seed: Annotated[int, Field(ge=0)] = 0

    @model_validator(mode="after")
    def unique_names(self) -> StudyIn:
        if len({p.name for p in self.params}) != len(self.params):
            raise ValueError("parameter names must be unique")
        return self


class Observation(BaseModel):
    config: dict[str, FiniteFloat]
    score: FiniteFloat


@dataclass
class Study:
    space: Space
    optimizer: Optimizer
    init: list[np.ndarray]
    best: Observation | None = None
    n: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


def build(spec: StudyIn) -> Study:
    space = Space(tuple(Param(**p.model_dump()) for p in spec.params))
    classical = {"random": RandomSearch, "gp": GaussianProcessEI, "tpe": TPE, "cmaes": CMAES}
    optimizer: Optimizer
    if spec.method in classical:
        optimizer = classical[spec.method](space.dim, spec.seed)
    else:
        lens = Lens.build("true", space, spec.seed)
        optimizer = LLMAgent(lens, spec.subject, ChatClient(), spec.seed, spec.budget)
        if spec.method == "llm-gp":
            optimizer = Handoff(optimizer, GaussianProcessEI(space.dim, spec.seed), after=5)
    return Study(space, optimizer, list(sobol_design(space.dim, spec.n_init, spec.seed)))


app = FastAPI(title="bbo-agents", version="0.1.0")
studies: dict[str, Study] = {}


def find(study_id: str) -> Study:
    try:
        return studies[study_id]
    except KeyError:
        raise HTTPException(404, "study not found") from None


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/studies", status_code=201)
def create(spec: StudyIn) -> dict[str, str]:
    if len(studies) >= MAX_STUDIES:
        raise HTTPException(429, "too many open studies")
    study_id = uuid.uuid4().hex
    studies[study_id] = build(spec)
    return {"id": study_id}


@app.post("/studies/{study_id}/ask")
def ask(study_id: str) -> dict[str, dict[str, float]]:
    study = find(study_id)
    with study.lock:
        try:
            u = study.init.pop(0) if study.init else study.optimizer.ask()[0]
        except LLMError as e:
            raise HTTPException(502, "language model unavailable") from e
    return {"config": study.space.decode(u)}


@app.post("/studies/{study_id}/tell")
def tell(study_id: str, obs: Observation) -> dict[str, object]:
    study = find(study_id)
    if set(obs.config) != set(study.space.names):
        raise HTTPException(422, "config must contain exactly the study parameters")
    u = np.array([p.to_unit(obs.config[p.name]) for p in study.space.params])
    with study.lock:
        study.optimizer.tell(u, obs.score)
        study.n += 1
        if study.best is None or obs.score > study.best.score:
            study.best = obs
        return {"evaluations": study.n, "best": study.best}


@app.delete("/studies/{study_id}", status_code=204)
def delete(study_id: str) -> None:
    find(study_id)
    del studies[study_id]
