"""Hyperparameter tuning tasks backed by the YAHPO Gym surrogates (Pfisterer et al., 2022)."""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .space import Param, Space

COMMIT = "efdab9072f63bd680396cd4b78b927c4a0caaad3"
BASE_URL = f"https://raw.githubusercontent.com/slds-lmu/yahpo_data/{COMMIT}"
FILES = ("model.onnx", "encoding.json", "config_space.json")


def data_dir() -> Path:
    return Path(os.environ.get("BBO_DATA_DIR", ".local/yahpo"))


@dataclass(frozen=True)
class Scenario:
    key: str
    title: str
    source: str
    cat_order: tuple[str, ...]
    cont_order: tuple[str, ...]
    task_column: str
    target_index: int
    tunable: tuple[str, ...]
    fixed: dict[str, float | str] = field(default_factory=dict)
    scale: float = 1.0  # divides the raw target so that scores are in [0, 1]


SCENARIOS = {
    s.key: s
    for s in (
        Scenario(
            key="mlp",
            title="feed-forward neural network",
            source="lcbench",
            cat_order=("OpenML_task_id",),
            cont_order=(
                "epoch", "batch_size", "learning_rate", "momentum",
                "weight_decay", "num_layers", "max_units", "max_dropout",
            ),
            task_column="OpenML_task_id",
            target_index=1,
            tunable=(
                "batch_size", "learning_rate", "momentum", "weight_decay",
                "num_layers", "max_units", "max_dropout",
            ),
            fixed={"epoch": 52},
            scale=100.0,
        ),
        Scenario(
            key="xgboost",
            title="gradient-boosted tree ensemble",
            source="rbv2_xgboost",
            cat_order=("task_id", "booster", "num.impute.selected.cpo"),
            cont_order=(
                "nrounds", "eta", "gamma", "lambda", "alpha", "subsample", "max_depth",
                "min_child_weight", "colsample_bytree", "colsample_bylevel", "rate_drop",
                "skip_drop", "trainsize", "repl",
            ),
            task_column="task_id",
            target_index=0,
            tunable=(
                "nrounds", "eta", "gamma", "lambda", "alpha", "subsample", "max_depth",
                "min_child_weight", "colsample_bytree", "colsample_bylevel",
            ),
            fixed={
                "booster": "gbtree", "num.impute.selected.cpo": "impute.mean",
                "trainsize": 1.0, "repl": 10,
            },
        ),
        Scenario(
            key="svm",
            title="support vector machine with an RBF kernel",
            source="rbv2_svm",
            cat_order=("task_id", "kernel", "num.impute.selected.cpo"),
            cont_order=("cost", "gamma", "tolerance", "degree", "trainsize", "repl"),
            task_column="task_id",
            target_index=0,
            tunable=("cost", "gamma", "tolerance"),
            fixed={
                "kernel": "radial", "num.impute.selected.cpo": "impute.mean",
                "trainsize": 1.0, "repl": 10,
            },
        ),
    )
}  # fmt: skip


def download(root: Path | None = None) -> None:
    root = root or data_dir()
    for s in SCENARIOS.values():
        for name in FILES:
            dest = root / s.source / name
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_suffix(dest.suffix + ".part")
            urllib.request.urlretrieve(f"{BASE_URL}/{s.source}/{name}", part)
            part.replace(dest)


@cache
def _session(source: str) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    path = data_dir() / source / "model.onnx"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing, run `bbo download` first")
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


@cache
def _json(source: str, name: str) -> dict:
    return json.loads((data_dir() / source / name).read_text())


def task_ids(scenario: str) -> list[str]:
    s = SCENARIOS[scenario]
    for hp in _json(s.source, "config_space.json")["hyperparameters"]:
        if hp["name"] == s.task_column:
            return sorted(hp["choices"], key=int)
    raise KeyError(s.task_column)


@dataclass(frozen=True)
class Task:
    """Validation accuracy of one learner on one OpenML dataset, as a function of [0, 1]^d."""

    scenario: str
    task_id: str

    @property
    def key(self) -> str:
        return f"{self.scenario}/{self.task_id}"

    @property
    def title(self) -> str:
        return SCENARIOS[self.scenario].title

    @property
    def space(self) -> Space:
        return _space(self.scenario)

    def evaluate(self, u: np.ndarray) -> float:
        return float(self.evaluate_many(np.atleast_2d(u))[0])

    def evaluate_many(self, units: np.ndarray) -> np.ndarray:
        s = SCENARIOS[self.scenario]
        enc = _json(s.source, "encoding.json")
        base = {**s.fixed, s.task_column: self.task_id}
        cat = np.array([[enc[c][base[c]] for c in s.cat_order]], dtype=np.int32)
        rows = []
        for u in units:
            cfg = {**base, **self.space.decode(u)}
            rows.append([cfg.get(c, 0.0) for c in s.cont_order])
        out = _session(s.source).run(
            None,
            {
                "x_cat": np.repeat(cat, len(rows), axis=0),
                "x_cont": np.array(rows, dtype=np.float32),
            },
        )[0]
        return np.asarray(out[:, s.target_index], dtype=float) / s.scale


@cache
def _space(scenario: str) -> Space:
    s = SCENARIOS[scenario]
    hps = {h["name"]: h for h in _json(s.source, "config_space.json")["hyperparameters"]}
    return Space(
        tuple(
            Param(
                name=n,
                low=float(hps[n]["lower"]),
                high=float(hps[n]["upper"]),
                log=bool(hps[n]["log"]),
                integer=hps[n]["type"] == "uniform_int",
            )
            for n in s.tunable
        )
    )
