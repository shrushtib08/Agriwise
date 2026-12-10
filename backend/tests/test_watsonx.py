"""Unit and integration tests for the IBM watsonx.ai & LLM client."""

from __future__ import annotations

import io
import json
import os
import urllib.error

import pytest

from app.llm import (
    LLMClientError,
    LLMConfigurationError,
    LLMProviderConfig,
    chat_completion,
    clear_iam_token_cache,
    is_watsonx_endpoint,
)


class _FakeHTTPResponse:
    def __init__(self, payload: dict):
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


def _watsonx_config() -> LLMProviderConfig:
    return LLMProviderConfig(
        api_key="fake-iam-api-key-1234567890",
        base_url="https://au-syd.ml.cloud.ibm.com/ml/v1",
        model="ibm/granite-3-8b-instruct",
        project_id="test-project-id",
    )


def test_is_watsonx_endpoint_detection():
    assert is_watsonx_endpoint("https://au-syd.ml.cloud.ibm.com/ml/v1") is True
    assert is_watsonx_endpoint("https://us-south.ml.cloud.ibm.com/ml/v1") is True
    assert is_watsonx_endpoint("https://api.openai.com/v1") is False


def test_watsonx_requires_project_id():
    cfg = LLMProviderConfig(
        api_key="fake-key",
        base_url="https://au-syd.ml.cloud.ibm.com/ml/v1",
        model="ibm/granite-3-8b-instruct",
        project_id="",
    )
    assert cfg.is_configured is False
    with pytest.raises(LLMConfigurationError, match="AGRIWISE_LLM_PROJECT_ID"):
        chat_completion([{"role": "user", "content": "Hello"}], config=cfg)


def test_watsonx_iam_exchange_cached_and_chat_payload(monkeypatch):
    clear_iam_token_cache()
    calls: list[tuple[str, dict | None, str | None]] = []

    def fake_urlopen(request, timeout=None):
        url = request.full_url
        auth = request.get_header("Authorization")
        if "iam.cloud.ibm.com" in url:
            calls.append((url, None, auth))
            return _FakeHTTPResponse({"access_token": "iam-bearer-abc", "expires_in": 3600})
        body = json.loads(request.data.decode("utf-8"))
        calls.append((url, body, auth))
        return _FakeHTTPResponse({
            "choices": [{"message": {"role": "assistant", "content": "Use clean seed and monitor leaves."}}],
            "usage": {"total_tokens": 25},
        })

    monkeypatch.setattr("app.llm.watsonx.urllib.request.urlopen", fake_urlopen)
    cfg = _watsonx_config()

    res1 = chat_completion([{"role": "user", "content": "First"}], config=cfg)
    res2 = chat_completion([{"role": "user", "content": "Second"}], config=cfg)

    assert res1["provider"] == "ibm_watsonx"
    assert res1["message"]["content"] == "Use clean seed and monitor leaves."
    assert res2["provider"] == "ibm_watsonx"

    iam_calls = [c for c in calls if "iam.cloud.ibm.com" in c[0]]
    chat_calls = [c for c in calls if "/text/chat" in c[0]]
    assert len(iam_calls) == 1  # cached across calls
    assert len(chat_calls) == 2
    assert chat_calls[0][1]["model_id"] == "ibm/granite-3-8b-instruct"
    assert chat_calls[0][1]["project_id"] == "test-project-id"
    assert chat_calls[0][2] == "Bearer iam-bearer-abc"


def test_watsonx_retries_once_on_401_and_refreshes_token(monkeypatch):
    clear_iam_token_cache()
    iam_counter = [0]
    chat_counter = [0]

    def fake_urlopen(request, timeout=None):
        url = request.full_url
        if "iam.cloud.ibm.com" in url:
            iam_counter[0] += 1
            return _FakeHTTPResponse({"access_token": f"token-{iam_counter[0]}", "expires_in": 3600})
        chat_counter[0] += 1
        if chat_counter[0] == 1:
            raise urllib.error.HTTPError(
                url, 401, "Unauthorized", {}, io.BytesIO(b'{"errors":[{"message":"expired"}]}')
            )
        return _FakeHTTPResponse({
            "choices": [{"message": {"role": "assistant", "content": "Recovered after refresh"}}],
        })

    monkeypatch.setattr("app.llm.watsonx.urllib.request.urlopen", fake_urlopen)
    result = chat_completion([{"role": "user", "content": "Test"}], config=_watsonx_config())

    assert result["message"]["content"] == "Recovered after refresh"
    assert iam_counter[0] == 2
    assert chat_counter[0] == 2


def test_watsonx_handles_rate_limit_and_timeout(monkeypatch):
    clear_iam_token_cache()
    monkeypatch.setattr("app.llm.watsonx.time.sleep", lambda *_: None)

    def fake_rate_limit(request, timeout=None):
        if "iam.cloud.ibm.com" in request.full_url:
            return _FakeHTTPResponse({"access_token": "tok", "expires_in": 3600})
        raise urllib.error.HTTPError(
            request.full_url, 429, "Too Many Requests", {}, io.BytesIO(b'{"message":"rate limit"}')
        )

    monkeypatch.setattr("app.llm.watsonx.urllib.request.urlopen", fake_rate_limit)
    with pytest.raises(LLMClientError) as exc_info:
        chat_completion([{"role": "user", "content": "Test"}], config=_watsonx_config())
    assert exc_info.value.status_code == 429
    assert exc_info.value.retryable is True

    def fake_timeout(request, timeout=None):
        if "iam.cloud.ibm.com" in request.full_url:
            return _FakeHTTPResponse({"access_token": "tok", "expires_in": 3600})
        raise TimeoutError("timed out")

    monkeypatch.setattr("app.llm.watsonx.urllib.request.urlopen", fake_timeout)
    with pytest.raises(LLMClientError, match="TimeoutError"):
        chat_completion([{"role": "user", "content": "Test"}], config=_watsonx_config())


def test_openai_compatible_mode(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["auth"] = request.get_header("Authorization")
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return _FakeHTTPResponse({
            "choices": [{"message": {"role": "assistant", "content": "OpenAI ok"}}],
        })

    monkeypatch.setattr("app.llm.watsonx.urllib.request.urlopen", fake_urlopen)
    cfg = LLMProviderConfig(
        api_key="sk-test-12345",
        base_url="https://api.openai.com/v1",
        model="gpt-4o-mini",
    )
    res = chat_completion([{"role": "user", "content": "Hi"}], config=cfg)
    assert res["provider"] == "openai_compatible"
    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    assert captured["auth"] == "Bearer sk-test-12345"
    assert captured["body"]["model"] == "gpt-4o-mini"


@pytest.mark.skipif(
    not os.getenv("RUN_IBM_WATSONX_LIVE_TEST"),
    reason="Set RUN_IBM_WATSONX_LIVE_TEST=1 to run a live IBM watsonx.ai call.",
)
def test_watsonx_live_integration():
    res = chat_completion(
        [{"role": "user", "content": "Reply with one sentence about crop rotation."}],
        max_tokens=60,
    )
    assert res["provider"] == "ibm_watsonx"
    assert res["message"]["content"]
