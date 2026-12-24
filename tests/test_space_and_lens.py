import numpy as np
import pytest

from bbo_agents.lens import LENSES, Lens, derangement
from bbo_agents.space import Param, Space

SPACE = Space(
    (
        Param("learning_rate", 1e-4, 0.1, log=True),
        Param("layers", 1, 5, integer=True),
        Param("dropout", 0.0, 1.0),
        Param("units", 64, 1024, log=True, integer=True),
    )
)


@pytest.mark.parametrize("lens", LENSES)
def test_lens_round_trip_keeps_position(lens):
    rng = np.random.default_rng(0)
    for seed in range(20):
        view = Lens.build(lens, SPACE, seed)
        u = rng.random(SPACE.dim)
        np.testing.assert_allclose(view.read(view.show(u)), u, atol=1e-9)


def test_permuted_labels_look_true_but_never_match():
    for seed in range(50):
        view = Lens.build("permuted", SPACE, seed)
        assert [p.name for p in view.listed] == SPACE.names
        assert all(a.name != b.name for a, b in zip(view.labels, SPACE.params, strict=True))


def test_anonymous_labels_leak_nothing():
    view = Lens.build("anonymous", SPACE, 0)
    assert {(p.low, p.high, p.log, p.integer) for p in view.labels} == {(0.0, 1.0, False, False)}


def test_out_of_range_values_are_clipped():
    view = Lens.build("true", SPACE, 0)
    u = view.read({"learning_rate": 5, "layers": -1, "dropout": 2, "units": 64})
    assert u.tolist() == [1.0, 0.0, 1.0, 0.0]


def test_decode_rounds_integers():
    assert SPACE.decode(np.full(4, 0.55))["layers"] == 3.0


def test_derangement_needs_two():
    with pytest.raises(ValueError):
        derangement(1, np.random.default_rng(0))
