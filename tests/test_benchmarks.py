import numpy as np
import pytest

from bbo_agents.benchmarks import SCENARIOS, Task, data_dir, task_ids

pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(not (data_dir() / "rbv2_svm" / "model.onnx").exists(), reason="no data"),
]


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_scores_are_bounded_and_vary(scenario):
    task = Task(scenario, task_ids(scenario)[0])
    y = task.evaluate_many(np.random.default_rng(0).random((200, task.space.dim)))
    assert y.min() >= 0 and y.max() <= 1
    assert y.std() > 1e-3


def test_single_and_batch_agree():
    task = Task("svm", task_ids("svm")[3])
    u = np.random.default_rng(1).random((5, 3))
    np.testing.assert_allclose([task.evaluate(x) for x in u], task.evaluate_many(u), atol=1e-6)
