"""Minimal client for any OpenAI-compatible chat endpoint."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

import httpx


class LLMError(RuntimeError):
    pass


@dataclass
class ChatClient:
    base_url: str = field(
        default_factory=lambda: os.environ.get("BBO_LLM_URL", "http://127.0.0.1:8080/v1")
    )
    model: str = field(default_factory=lambda: os.environ.get("BBO_LLM_MODEL", "qwen3-4b"))
    api_key: str = field(default_factory=lambda: os.environ.get("BBO_LLM_KEY", ""), repr=False)
    timeout: float = 120.0
    retries: int = 3
    extra: dict[str, Any] = field(
        default_factory=lambda: {"chat_template_kwargs": {"enable_thinking": False}}
    )
    transport: httpx.BaseTransport | None = None

    def __post_init__(self) -> None:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        self._http = httpx.Client(
            timeout=self.timeout, headers=headers, transport=self.transport, trust_env=False
        )

    def complete_json(
        self,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        temperature: float,
        seed: int,
        max_tokens: int = 400,
    ) -> tuple[dict[str, Any], dict[str, int]]:
        """Return the parsed reply and token usage. Only transport errors are retried."""
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "seed": seed,
            "max_tokens": max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "proposal", "strict": True, "schema": schema},
            },
            **self.extra,
        }
        last: Exception | None = None
        for attempt in range(self.retries):
            try:
                r = self._http.post(f"{self.base_url}/chat/completions", json=body)
                if r.status_code < 500 and r.status_code != 429:
                    break
                last = LLMError(f"HTTP {r.status_code}: {r.text[:200]}")
            except httpx.TransportError as e:
                last = e
            if attempt < self.retries - 1:
                time.sleep(2**attempt)
        else:
            raise LLMError(f"no reply after {self.retries} attempts") from last
        if r.status_code != 200:
            raise LLMError(f"HTTP {r.status_code}: {r.text[:200]}")
        payload = r.json()
        usage = payload.get("usage") or {}
        tokens = {k: int(usage.get(k, 0)) for k in ("prompt_tokens", "completion_tokens")}
        try:
            reply = json.loads(payload["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as e:
            raise ValueError("model reply is not valid JSON") from e
        if not isinstance(reply, dict):
            raise ValueError("model reply is not a JSON object")
        return reply, tokens
