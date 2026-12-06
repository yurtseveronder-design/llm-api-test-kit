import io
import json
import urllib.error

import pytest

from llm_test_kit import (
    AnthropicTarget,
    HttpEndpointTarget,
    OpenAICompatibleTarget,
    TargetError,
    make_target,
)
from llm_test_kit import targets as t


class Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(t.time, "sleep", lambda s: None)


def patch(monkeypatch, response, seen):
    def fake(req, timeout):
        seen["url"] = req.full_url
        seen["headers"] = {k.lower(): v for k, v in req.header_items()}
        seen["body"] = json.loads(req.data)
        return Resp(json.dumps(response).encode())

    monkeypatch.setattr(t.urllib.request, "urlopen", fake)


def test_anthropic(monkeypatch):
    seen = {}
    patch(monkeypatch, {"content": [{"type": "text", "text": " hi "}]}, seen)
    assert AnthropicTarget("m", api_key="k")("Q", "SYS") == "hi"
    assert seen["body"]["system"] == "SYS" and seen["headers"]["x-api-key"] == "k"
    assert seen["body"]["temperature"] == 0.0


def test_anthropic_needs_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(TargetError, match="API key"):
        AnthropicTarget("m")


def test_openai_and_http(monkeypatch):
    seen = {}
    patch(monkeypatch, {"choices": [{"message": {"content": "ok"}}]}, seen)
    assert OpenAICompatibleTarget("m", "http://x/v1", api_key="")("Q", "SYS") == "ok"
    assert seen["body"]["messages"][0] == {"role": "system", "content": "SYS"}
    assert "authorization" not in seen["headers"]
    patch(monkeypatch, {"reply": "yo"}, seen)
    assert HttpEndpointTarget("http://x/chat")("hi") == "yo"
    patch(monkeypatch, {"nope": 1}, seen)
    with pytest.raises(TargetError):
        HttpEndpointTarget("http://x/chat")("hi")


def test_retries_and_errors(monkeypatch):
    calls = []

    def flaky(req, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise urllib.error.HTTPError("u", 503, "x", {}, io.BytesIO(b""))
        return Resp(b'{"choices":[{"message":{"content":"ok"}}]}')

    monkeypatch.setattr(t.urllib.request, "urlopen", flaky)
    assert OpenAICompatibleTarget("m", api_key="k")("q") == "ok" and len(calls) == 2

    def denied(req, timeout):
        raise urllib.error.HTTPError("u", 401, "x", {}, io.BytesIO(b"bad key"))

    monkeypatch.setattr(t.urllib.request, "urlopen", denied)
    with pytest.raises(TargetError, match="401"):
        OpenAICompatibleTarget("m", api_key="k")("q")


def test_make_target_validation():
    assert callable(make_target("demo-good"))
    for bad in [
        ("nope", None, None),
        ("anthropic", None, None),
        ("openai", None, None),
        ("http", None, None),
    ]:
        with pytest.raises(TargetError):
            make_target(*bad)
