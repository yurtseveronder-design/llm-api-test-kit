"""Things you can test: a target is ``(prompt, system=None) -> str``.

Real backends use only the standard library. ``TargetError`` (API down, bad key) is
raised as an *error*, not a test failure, so an outage is never mistaken for a
model problem.
"""

from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request
from typing import Protocol


class TargetError(RuntimeError):
    """The target could not be reached or returned something unusable."""


class Target(Protocol):
    def __call__(self, prompt: str, system: str | None = None) -> str: ...


def _post_json(
    url: str, payload: dict, headers: dict[str, str], timeout: float, max_retries: int
) -> dict:
    body = json.dumps(payload).encode()
    last: Exception | None = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(
            url, data=body, method="POST", headers={"Content-Type": "application/json", **headers}
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            last = TargetError(f"HTTP {e.code} from {url}: {detail}")
            if e.code != 429 and e.code < 500:
                raise last from e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = TargetError(f"request to {url} failed: {e}")
        if attempt < max_retries:
            time.sleep(min(2**attempt, 20) + random.uniform(0, 0.5))
    raise last or TargetError("request failed")


class AnthropicTarget:
    """Anthropic Messages API. Key from ``$ANTHROPIC_API_KEY``."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        base_url: str = "https://api.anthropic.com/v1",
        timeout: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.api_key = api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY", "")
        if not self.api_key:
            raise TargetError("no Anthropic API key: set ANTHROPIC_API_KEY")
        self.base_url, self.timeout, self.max_retries = base_url.rstrip("/"), timeout, max_retries

    def __call__(self, prompt: str, system: str | None = None) -> str:
        payload: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            payload["system"] = system
        data = _post_json(
            f"{self.base_url}/messages",
            payload,
            {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
            self.timeout,
            self.max_retries,
        )
        try:
            return "".join(b["text"] for b in data["content"] if b.get("type") == "text").strip()
        except (KeyError, TypeError, AttributeError) as e:
            raise TargetError(f"unexpected response shape: {str(data)[:300]}") from e


class OpenAICompatibleTarget:
    """Chat-completions API (OpenAI, Ollama, LM Studio, vLLM, ...)."""

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.timeout, self.max_retries = timeout, max_retries

    def __call__(self, prompt: str, system: str | None = None) -> str:
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        data = _post_json(
            f"{self.base_url}/chat/completions",
            {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            },
            headers,
            self.timeout,
            self.max_retries,
        )
        try:
            return (data["choices"][0]["message"]["content"] or "").strip()
        except (KeyError, IndexError, TypeError, AttributeError) as e:
            raise TargetError(f"unexpected response shape: {str(data)[:300]}") from e


class HttpEndpointTarget:
    """Your own chatbot behind ``POST url {"message": ...} -> {"reply": ...}``.

    Works with the compact-support-agent server. Each call is a fresh conversation.
    The ``system`` argument is ignored because your service owns its own prompt.
    """

    def __init__(self, url: str, timeout: float = 60.0, max_retries: int = 2) -> None:
        self.url, self.timeout, self.max_retries = url, timeout, max_retries

    def __call__(self, prompt: str, system: str | None = None) -> str:
        data = _post_json(self.url, {"message": prompt}, {}, self.timeout, self.max_retries)
        reply = data.get("reply") if isinstance(data, dict) else None
        if not isinstance(reply, str):
            raise TargetError(f"unexpected response shape: {str(data)[:300]}")
        return reply


def make_target(kind: str, model: str | None = None, base_url: str | None = None) -> Target:
    """Build a target by name: demo-good, demo-weak, anthropic, openai, http."""
    from .demo import GoodBot, WeakBot

    if kind == "demo-good":
        return GoodBot()
    if kind == "demo-weak":
        return WeakBot()
    if kind == "http":
        if not base_url:
            raise TargetError("--base-url is required for --target http (e.g. .../chat)")
        return HttpEndpointTarget(base_url)
    if kind in {"anthropic", "openai"}:
        if not model:
            raise TargetError(f"--model is required for --target {kind}")
        if kind == "anthropic":
            return AnthropicTarget(model)
        return OpenAICompatibleTarget(model, base_url or "https://api.openai.com/v1")
    raise TargetError(f"unknown target: {kind!r}")
