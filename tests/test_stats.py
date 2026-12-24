import numpy as np
import pandas as pd
import pytest

from bbo_agents.stats import bootstrap_ci, compare, holm, regret_table, sign_flip_test, summarize


def test_holm_known_values():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_sign_flip_is_calibrated_under_the_null():
    rng = np.random.default_rng(0)
    p = [sign_flip_test(rng.normal(size=15), n=2000, seed=i) for i in range(400)]
    assert 0.02 < np.mean(np.array(p) < 0.05) < 0.09


def test_sign_flip_finds_a_clear_effect():
    assert sign_flip_test(np.random.default_rng(1).normal(1, 0.5, 20)) < 0.001


def test_bootstrap_covers_the_mean():
    d = np.random.default_rng(2).normal(0.3, 0.1, 24)
    lo, hi = bootstrap_ci(d, ["a"] * 12 + ["b"] * 12)
    assert lo < d.mean() < hi


def test_regret_runs_from_median_to_best():
    rec = {"method": "m", "scenario": "s", "task_id": "1", "seed": 0, "values": [0.5, 0.4, 0.9]}
    t = regret_table([rec], {"s/1": {"median": 0.5, "best": 0.9}})
    assert t.regret.tolist() == pytest.approx([1.0, 1.0, 0.0])
    assert summarize(t, n_init=1).anytime.item() == pytest.approx(0.5)


def test_compare_sign_convention():
    rows = [("s", f"t{i}", m, v, v) for i in range(6) for m, v in (("good", 0.1), ("bad", 0.3))]
    scores = pd.DataFrame(rows, columns=["scenario", "task", "method", "anytime", "final"])
    out = compare(scores, [("good", "bad")]).iloc[0]
    assert out["diff"] == pytest.approx(-0.2) and out.a_wins == 6
