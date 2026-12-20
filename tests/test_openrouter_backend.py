"""Exercise OpenRouter through the real SDK with a local in-memory HTTP transport."""

import json
from unittest.mock import Mock

import httpx
import pytest

from src.core import retry, run_logging
from src.llm import backends


@pytest.fixture
def route(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-secret")
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_MODEL", "paid-model")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unexpected.invalid")
    monkeypatch.setattr(retry.random, "uniform", lambda low, high: (low + high) / 2)
    responses = []
    requests = []

    def handle(request):
        assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
        requests.append(json.loads(request.content))
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    original = backends.OpenAI
    client = httpx.Client(transport=httpx.MockTransport(handle))
    monkeypatch.setattr(backends, "OpenAI", lambda **kw: original(http_client=client, **kw))
    run_logging.configure_run_log(tmp_path / "run.log")
    try:
        yield backends.make_backend(), responses, requests
    finally:
        run_logging.clear_run_log()
        client.close()


def _ok():
    return httpx.Response(
        200,
        json={
            "choices": [
                {"message": {"role": "assistant", "content": '{"ok":true}'}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17, "cost": 0},
        },
    )


def test_fixed_route_and_usage(route, tmp_path):
    backend, responses, requests = route
    responses.append(_ok())
    assert backend.chat_json("system", "private input", max_tokens=32) == '{"ok":true}'
    assert backend.model_pool() == ["openai/gpt-oss-120b:free"]
    assert not backend.multi_model_mode()
    assert len(requests) == 1
    body = requests[0]
    assert body["model"] == backends.OPENROUTER_MODEL
    assert "models" not in body
    assert body["provider"] == {
        "allow_fallbacks": False,
        "max_price": {"prompt": 0, "completion": 0, "request": 0},
    }
    assert body["max_tokens"] == 32 and body["response_format"] == {"type": "json_object"}
    log = (tmp_path / "openrouter_calls.jsonl").read_text()
    assert "fixture-secret" not in log and "private input" not in log
    row = json.loads(log)
    assert [row[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens", "cost")] == [12, 5, 17, 0]


@pytest.mark.parametrize("status", [408, 429, 500, 503])
def test_transient_failures_retry_same_route(route, status, monkeypatch, tmp_path):
    backend, responses, requests = route
    responses.extend(
        [
            httpx.Response(
                status, headers={"retry-after": "3"}, json={"error": {"message": "fixture-secret"}}
            ),
            _ok(),
        ]
    )
    sleep = Mock()
    monkeypatch.setattr(retry.time, "sleep", sleep)
    assert (
        retry.call_with_backoff(lambda: backend.chat_json("system", "task"), max_retries=1) == '{"ok":true}'
    )
    sleep.assert_called_once()
    sleep.assert_called_once_with(3.375)
    assert len(requests) == 2 and requests[0] == requests[1]
    log = (tmp_path / "openrouter_calls.jsonl").read_text()
    assert len(log.splitlines()) == 2 and "fixture-secret" not in log
    assert str(status) in json.loads(log.splitlines()[0])["error"]


def test_404_is_sanitized_and_terminal(route):
    backend, responses, requests = route
    responses.append(httpx.Response(404, json={"error": {"message": "fixture-secret"}}))
    with pytest.raises(backends.OpenRouterError, match="^OpenRouter HTTP 404$"):
        retry.call_with_backoff(lambda: backend.chat_json("a", "b"))
    assert len(requests) == 1 and backend.failover_events() == []


def test_rejects_alternate_model_and_missing_key(monkeypatch):
    with pytest.raises(ValueError, match="restricted"):
        backends.make_backend("openrouter", "openai/gpt-oss-120b")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY missing"):
        backends.make_backend("openrouter")


def test_azure_and_fireworks_still_route_separately(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://azure.invalid")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("FIREWORKS_API_KEY", "dummy")
    monkeypatch.setattr(backends, "OpenAI", Mock())
    monkeypatch.setattr(backends, "AzureOpenAI", Mock())
    assert isinstance(backends.make_backend("azure"), backends.AzureBackend)
    assert isinstance(backends.make_backend("fireworks"), backends.FireworksBackend)


def test_connection_failure_uses_existing_retry_policy(route, monkeypatch):
    backend, responses, requests = route
    responses.extend([httpx.ConnectTimeout("timed out"), httpx.ConnectError("reset")])
    monkeypatch.setattr(retry.time, "sleep", Mock())
    with pytest.raises(backends.OpenRouterError, match="connection"):
        retry.call_with_backoff(lambda: backend.chat_json("sys", "prompt"), max_retries=1)
    assert len(requests) == 2
