"""Minimal HTTP LLM client for Ollama structured outputs plus a test fake."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any, Protocol

import httpx

logger = logging.getLogger(__name__)


class LLM(Protocol):
    """Protocol for structured JSON generation backends."""

    def generate(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Generate structured JSON conforming to ``schema``."""
        ...


class OllamaLLM:
    """Plain-HTTP Ollama /api/chat client using JSON-schema constrained decoding."""

    def __init__(
        self,
        model: str = "qwen2.5:7b-instruct",
        host: str = "http://localhost:11434",
        *,
        num_ctx: int = 4096,
        keep_alive: str = "30m",
        timeout: float = 300.0,
        seed: int = 42,
        warn_ctx_ratio: float = 0.85,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive
        self.timeout = timeout
        self.seed = seed
        self.warn_ctx_ratio = warn_ctx_ratio
        self._client = client

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.host}{path}"
        if self._client is not None:
            resp = self._client.post(url, json=payload, timeout=self.timeout)
        else:
            resp = httpx.post(url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        return dict(resp.json())

    def warmup(self) -> float:
        """Load the model into memory and keep it alive; returns duration in ms."""
        body = self._post(
            "/api/chat",
            {
                "model": self.model,
                "stream": False,
                "keep_alive": self.keep_alive,
                "options": {"temperature": 0, "seed": self.seed, "num_ctx": self.num_ctx},
                "messages": [{"role": "user", "content": "ping"}],
            },
        )
        return float(body.get("total_duration", 0)) / 1e6

    def generate(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Run a deterministic structured-output chat completion against Ollama."""
        body = self._post(
            "/api/chat",
            {
                "model": self.model,
                "stream": False,
                "keep_alive": self.keep_alive,
                "format": schema,
                "options": {
                    "temperature": 0,
                    "seed": self.seed,
                    "num_ctx": self.num_ctx,
                },
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )

        prompt_tokens = body.get("prompt_eval_count")
        output_tokens = body.get("eval_count")
        gen_ms = float(body.get("total_duration", 0)) / 1e6

        if isinstance(prompt_tokens, int) and prompt_tokens >= int(
            self.num_ctx * self.warn_ctx_ratio
        ):
            logger.warning(
                "Ollama prompt_tokens (%d) is close to or exceeds num_ctx (%d) for model %s; "
                "input context may be truncated.",
                prompt_tokens,
                self.num_ctx,
                self.model,
            )

        raw_content = body["message"]["content"]
        parsed = json.loads(raw_content) if isinstance(raw_content, str) else raw_content
        return {
            "data": parsed,
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "gen_ms": gen_ms,
        }


def is_ollama_reachable(host: str = "http://localhost:11434", timeout: float = 2.0) -> bool:
    """Return True if an Ollama server responds to GET /api/version."""
    try:
        resp = httpx.get(f"{host.rstrip('/')}/api/version", timeout=timeout)
        return resp.status_code == 200
    except httpx.HTTPError:
        return False


class FakeLLM:
    """Deterministic in-memory LLM stub for unit/integration tests and CI."""

    def __init__(
        self,
        data: dict[str, Any] | Callable[[str, str, dict[str, Any]], dict[str, Any]],
    ) -> None:
        self._data = data
        self.calls: list[dict[str, Any]] = []

    def generate(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        self.calls.append({"system": system, "user": user, "schema": schema})
        out = self._data(system, user, schema) if callable(self._data) else self._data
        return {
            "data": out,
            "prompt_tokens": 0,
            "output_tokens": 0,
            "gen_ms": 0.0,
        }
