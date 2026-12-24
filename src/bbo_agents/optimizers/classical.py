"""Numerical baselines."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import optuna
from cmaes import CMA
from scipy.optimize import minimize
from scipy.special import erfcx, log_ndtr
from scipy.stats import qmc
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from .base import History

optuna.logging.set_verbosity(optuna.logging.ERROR)


class RandomSearch(History):
    def __init__(self, dim: int, seed: int) -> None:
        super().__init__(dim)
        self.rng = np.random.default_rng([seed, 1])

    def ask(self) -> tuple[np.ndarray, dict[str, Any]]:
        return self.rng.random(self.dim), {}


def log_ei(mean: np.ndarray, std: np.ndarray, best: float) -> np.ndarray:
    """Log expected improvement for maximization, stable far below the incumbent.

    Uses phi(z) + z * Phi(z) = phi(z) * (1 + z * Phi(z) / phi(z)); see Ament et al. (2023).
    """
    z = (mean - best) / std
    log_phi = -0.5 * z**2 - 0.5 * np.log(2 * np.pi)
    out = np.empty_like(z)
    hi = z > -1
    out[hi] = np.log(np.exp(log_phi[hi]) + z[hi] * np.exp(log_ndtr(z[hi])))
    lo = ~hi
    ratio = np.sqrt(np.pi / 2) * erfcx(-z[lo] / np.sqrt(2))
    # For very negative z the bracket tends to 1 / z^2 and the subtraction loses precision.
    inner = np.where(z[lo] > -1e3, 1 + z[lo] * ratio, 1 / z[lo] ** 2)
    out[lo] = log_phi[lo] + np.log(np.maximum(inner, 1e-300))
    return out + np.log(std)


class GaussianProcessEI(History):
    """GP with an ARD Matern-5/2 kernel and expected improvement."""

    def __init__(self, dim: int, seed: int, n_candidates: int = 1024) -> None:
        super().__init__(dim)
        self.seed = seed
        self.rng = np.random.default_rng([seed, 2])
        self.n_candidates = n_candidates

    def ask(self) -> tuple[np.ndarray, dict[str, Any]]:
        y = self.y
        scale = y.std()
        if len(y) < 2 or scale < 1e-12:
            return self.rng.random(self.dim), {"fallback": True}
        z = (y - y.mean()) / scale
        kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(
            np.full(self.dim, 0.5), (0.05, 10.0), nu=2.5
        ) + WhiteKernel(1e-3, (1e-6, 1e-1))
        gp = GaussianProcessRegressor(
            kernel, n_restarts_optimizer=2, random_state=self.seed * 1000 + len(y)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            gp.fit(self.x, z)

        def acquisition(u: np.ndarray) -> np.ndarray:
            mean, std = gp.predict(np.atleast_2d(u), return_std=True)
            return log_ei(mean, np.maximum(std, 1e-9), float(z.max()))

        best = self.x[np.argmax(y)]
        local = np.clip(best + self.rng.normal(0, 0.1, (self.n_candidates // 4, self.dim)), 0, 1)
        cand = np.vstack([self.rng.random((self.n_candidates, self.dim)), local])
        score = acquisition(cand)
        top = cand[np.argsort(-score)[:3]]
        found = [
            minimize(
                lambda u: -float(acquisition(u)[0]),
                start,
                method="L-BFGS-B",
                bounds=[(0, 1)] * self.dim,
                options={"maxiter": 30},
            )
            for start in top
        ]
        winner = min(found, key=lambda r: r.fun)
        point = winner.x if -winner.fun >= score.max() else top[0]
        return np.clip(point, 0, 1), {}


class TPE(History):
    """Tree-structured Parzen estimator, from Optuna."""

    def __init__(self, dim: int, seed: int) -> None:
        super().__init__(dim)
        sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=5, multivariate=False)
        self.study = optuna.create_study(direction="maximize", sampler=sampler)
        self.dists: dict[str, optuna.distributions.BaseDistribution] = {
            f"x{i}": optuna.distributions.FloatDistribution(0.0, 1.0) for i in range(dim)
        }

    def tell(self, u: np.ndarray, y: float) -> None:
        super().tell(u, y)
        params = {f"x{i}": float(v) for i, v in enumerate(u)}
        self.study.add_trial(
            optuna.trial.create_trial(params=params, distributions=self.dists, value=float(y))
        )

    def ask(self) -> tuple[np.ndarray, dict[str, Any]]:
        trial = self.study.ask(self.dists)
        u = np.array([trial.params[f"x{i}"] for i in range(self.dim)])
        # The result comes back through tell(), so close the pending trial.
        self.study.tell(trial, state=optuna.trial.TrialState.FAIL)
        return u, {}


class CMAES(History):
    """CMA-ES started from the best initial point."""

    def __init__(self, dim: int, seed: int, sigma: float = 0.25) -> None:
        super().__init__(dim)
        self.seed, self.sigma = seed, sigma
        self.cma: CMA | None = None
        self.batch: list[tuple[np.ndarray, float]] = []

    def tell(self, u: np.ndarray, y: float) -> None:
        super().tell(u, y)
        if self.cma is None:
            return
        self.batch.append((np.asarray(u, dtype=float), -float(y)))
        if len(self.batch) == self.cma.population_size:
            self.cma.tell(self.batch)
            self.batch = []

    def ask(self) -> tuple[np.ndarray, dict[str, Any]]:
        if self.cma is None:
            start = self.x[np.argmax(self.y)] if self.values else np.full(self.dim, 0.5)
            self.cma = CMA(
                mean=np.clip(start, 0.02, 0.98),
                sigma=self.sigma,
                bounds=np.array([[0.0, 1.0]] * self.dim),
                seed=self.seed,
            )
        return self.cma.ask(), {}


def sobol_design(dim: int, n: int, seed: int) -> np.ndarray:
    m = int(np.ceil(np.log2(max(n, 1))))
    return qmc.Sobol(dim, scramble=True, rng=np.random.default_rng([seed, 3])).random_base2(m)[:n]
