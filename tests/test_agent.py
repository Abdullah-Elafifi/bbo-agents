import json
import re

import httpx
import numpy as np
import pytest

from bbo_agents.lens import Lens
from bbo_agents.llm import ChatClient, LLMError
from bbo_agents.optimizers.agent import LLMAgent
from bbo_agents.space import Param, Space

SPACE = Space((Param("lr", 1e-4, 0.1, log=True), Param("dropout", 0, 1), Param("depth", 1, 9)))


def client(reply, status=200):
    seen = []

    def handle(request):
        seen.append(json.loads(request.content))
        content = reply if isinstance(reply, str) else json.dumps(reply)
        return httpx.Response(status, json={"choices": [{"message": {"content": content}}]})

    c = ChatClient(base_url="http://test/v1", transport=httpx.MockTransport(handle), retries=1)
    return c, seen


def agent(lens, c):
    a = LLMAgent(Lens.build(lens, SPACE, 0), "a model", c, seed=0, budget=10)
    a.tell(np.array([0.5, 0.5, 0.5]), 0.8)
    return a


def test_reply_is_mapped_back_through_the_lens():
    c, seen = client({"lr": 0.1, "dropout": 0.25, "depth": 1})
    u, meta = agent("true", c).ask()
    np.testing.assert_allclose(u, [1, 0.25, 0])
    assert meta["clipped"] == 0 and not meta["duplicate"]
    assert "lr: 0.0001 to 0.1 (log scale)" in seen[0]["messages"][1]["content"]


def test_permuted_reply_lands_on_another_coordinate():
    c, _ = client({"lr": 0.1, "dropout": 0.0, "depth": 1})
    u, _ = agent("permuted", c).ask()
    assert u[0] == 0 and sorted(u) == [0, 0, 1]


def test_anonymous_prompt_hides_names():
    c, seen = client({"x1": 0.1, "x2": 0.2, "x3": 0.3})
    agent("anonymous", c).ask()
    text = json.dumps(seen[0])
    assert not any(re.search(rf"\b{name}\b", text) for name in SPACE.names)


def test_repeat_is_flagged():
    c, _ = client({"x1": 0.5, "x2": 0.5, "x3": 0.5})
    assert agent("anonymous", c).ask()[1]["duplicate"]


@pytest.mark.parametrize("bad", ["not json", "[1, 2]", {"lr": 0.1}])
def test_unusable_reply_falls_back_to_random(bad):
    c, _ = client(bad)
    u, meta = agent("true", c).ask()
    assert "invalid" in meta and np.all((u >= 0) & (u <= 1))


def test_server_failure_is_not_hidden():
    c, _ = client({}, status=500)
    with pytest.raises(LLMError):
        agent("true", c).ask()
