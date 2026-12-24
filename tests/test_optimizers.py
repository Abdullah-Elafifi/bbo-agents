import numpy as np
import pytest
from scipy.stats import norm

from bbo_agents.optimizers.base import Handoff
from bbo_agents.optimizers.classical import log_ei, sobol_design
from bbo_agents.runner import CLASSICAL


def drive(opt, f, dim, seed, budget=25):
    for u in sobol_design(dim, 5, seed):
        opt.tell(u, f(u))
    while len(opt.values) < budget:
        u, _ = opt.ask()
        assert u.shape == (dim,) and np.all((u >= 0) & (u <= 1))
        opt.tell(u, f(u))
    return max(opt.values)


def bowl(u):
    return 1 - float(np.sum((u - 0.3) ** 2))


@pytest.mark.parametrize("name", CLASSICAL)
def test_same_seed_same_run(name):
    a, b = (CLASSICAL[name](3, 7) for _ in range(2))
    drive(a, bowl, 3, 7, budget=12)
    drive(b, bowl, 3, 7, budget=12)
    np.testing.assert_allclose(a.x, b.x)


@pytest.mark.parametrize("name", ["gp", "tpe", "cmaes"])
def test_beats_random_on_a_smooth_bowl(name):
    seeds = range(5)
    mine = np.mean([drive(CLASSICAL[name](4, s), bowl, 4, s) for s in seeds])
    rand = np.mean([drive(CLASSICAL["random"](4, s), bowl, 4, s) for s in seeds])
    assert mine > rand


def test_gp_survives_a_flat_objective():
    drive(CLASSICAL["gp"](2, 0), lambda u: 0.5, 2, 0, budget=8)


def test_log_ei_matches_closed_form_and_stays_finite():
    z = np.linspace(-5, 4, 50)
    want = np.log(norm.pdf(z) + z * norm.cdf(z))
    np.testing.assert_allclose(log_ei(z, np.ones_like(z), 0.0), want, rtol=1e-5)
    far = log_ei(np.array([-50.0, -500.0, -5000.0]), np.ones(3), 0.0)
    assert np.all(np.isfinite(far)) and np.all(np.diff(far) < 0)


def test_handoff_switches_and_shares_history():
    first, second = CLASSICAL["random"](2, 0), CLASSICAL["cmaes"](2, 0)
    opt = Handoff(first, second, after=2)
    for _ in range(5):
        u, _ = opt.ask()
        opt.tell(u, bowl(u))
    assert len(first.values) == len(second.values) == 5
    assert second.cma is not None
