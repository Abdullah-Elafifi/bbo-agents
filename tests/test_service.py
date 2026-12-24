import pytest
from fastapi.testclient import TestClient

from bbo_agents.service import app

PARAMS = [
    {"name": "lr", "low": 1e-4, "high": 0.1, "log": True},
    {"name": "drop", "low": 0, "high": 1},
]
http = TestClient(app)


@pytest.mark.parametrize("method", ["random", "gp", "tpe", "cmaes"])
def test_full_loop(method):
    sid = http.post("/studies", json={"params": PARAMS, "method": method}).json()["id"]
    for i in range(8):
        cfg = http.post(f"/studies/{sid}/ask").json()["config"]
        assert 1e-4 <= cfg["lr"] <= 0.1 + 1e-9
        r = http.post(
            f"/studies/{sid}/tell", json={"config": cfg, "score": -((cfg["drop"] - 0.4) ** 2)}
        )
        assert r.json()["evaluations"] == i + 1
    assert http.delete(f"/studies/{sid}").status_code == 204
    assert http.post(f"/studies/{sid}/ask").status_code == 404


@pytest.mark.parametrize(
    "bad",
    [
        {"params": []},
        {"params": [{"name": "a", "low": 1, "high": 0}]},
        {"params": [{"name": "a", "low": 0, "high": 1, "log": True}]},
        {"params": [PARAMS[0], PARAMS[0]]},
    ],
)
def test_bad_specs_are_rejected(bad):
    assert http.post("/studies", json=bad).status_code == 422


def test_tell_checks_parameter_names():
    sid = http.post("/studies", json={"params": PARAMS}).json()["id"]
    r = http.post(f"/studies/{sid}/tell", json={"config": {"lr": 0.01}, "score": 1})
    assert r.status_code == 422


def test_llm_outage_is_reported(monkeypatch):
    monkeypatch.setenv("BBO_LLM_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setattr("bbo_agents.llm.time.sleep", lambda _: None)
    sid = http.post("/studies", json={"params": PARAMS, "method": "llm", "n_init": 1}).json()["id"]
    http.post(f"/studies/{sid}/ask")
    assert http.post(f"/studies/{sid}/ask").status_code == 502
