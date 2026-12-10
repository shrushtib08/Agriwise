"""IBM watsonx.ai and OpenAI-compatible LLM client with IAM token caching."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

logger = logging.getLogger("agriwise.llm")

DEFAULT_IAM_TOKEN_URL = "https://iam.cloud.ibm.com/identity/token"
DEFAULT_WATSONX_VERSION = "2024-05-31"
_TOKEN_REFRESH_BUFFER_SECONDS = 60

_iam_lock = threading.Lock()
_iam_cache: dict[str, tuple[str, float]] = {}


class LLMClientError(RuntimeError):
    """Raised when an LLM provider call fails safely."""

    def __init__(self, message: str, *, status_code: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class LLMConfigurationError(LLMClientError):
    """Raised when required provider settings are missing."""


@dataclass(frozen=True)
class LLMProviderConfig:
    api_key: str
    base_url: str
    model: str
    project_id: str = ""
    iam_url: str = DEFAULT_IAM_TOKEN_URL
    watsonx_version: str = DEFAULT_WATSONX_VERSION

    @property
    def is_configured(self) -> bool:
        if not (self.api_key and self.base_url and self.model):
            return False
        if self.is_watsonx and not self.project_id:
            return False
        return True

    @property
    def is_watsonx(self) -> bool:
        return is_watsonx_endpoint(self.base_url)

    @property
    def provider_name(self) -> str:
        return "ibm_watsonx" if self.is_watsonx else "openai_compatible"


def is_watsonx_endpoint(base_url: str) -> bool:
    normalized = (base_url or "").strip().lower()
    return "ml.cloud.ibm.com" in normalized or "/ml/v1" in normalized


def get_llm_config() -> LLMProviderConfig:
    return LLMProviderConfig(
        api_key=os.getenv("AGRIWISE_LLM_API_KEY", "").strip(),
        base_url=os.getenv("AGRIWISE_LLM_BASE_URL", "").strip().rstrip("/"),
        model=os.getenv("AGRIWISE_LLM_MODEL", "").strip(),
        project_id=os.getenv("AGRIWISE_LLM_PROJECT_ID", "").strip(),
        iam_url=os.getenv("AGRIWISE_IBM_IAM_URL", DEFAULT_IAM_TOKEN_URL).strip() or DEFAULT_IAM_TOKEN_URL,
        watsonx_version=os.getenv("AGRIWISE_WATSONX_VERSION", DEFAULT_WATSONX_VERSION).strip() or DEFAULT_WATSONX_VERSION,
    )


def clear_iam_token_cache() -> None:
    with _iam_lock:
        _iam_cache.clear()


def _fetch_iam_access_token(api_key: str, iam_url: str, timeout: float = 15.0) -> str:
    now = time.time()
    cache_key = f"{iam_url}:{hash(api_key)}"
    with _iam_lock:
        cached = _iam_cache.get(cache_key)
        if cached and cached[1] - _TOKEN_REFRESH_BUFFER_SECONDS > now:
            return cached[0]

    form_body = urllib.parse.urlencode({
        "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
        "apikey": api_key,
    }).encode("utf-8")
    request = urllib.request.Request(
        iam_url,
        data=form_body,
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        status_code = getattr(exc, "code", None)
        logger.warning("IBM IAM token exchange failed with HTTP %s", status_code)
        raise LLMClientError(
            f"IBM IAM authentication failed (HTTP {status_code}).",
            status_code=status_code,
            retryable=status_code in (429, 500, 502, 503, 504),
        ) from exc
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        logger.warning("IBM IAM token exchange error: %s", type(exc).__name__)
        raise LLMClientError(
            f"IBM IAM token service unavailable: {type(exc).__name__}.",
            retryable=True,
        ) from exc

    access_token = payload.get("access_token")
    if not isinstance(access_token, str) or not access_token.strip():
        raise LLMClientError("IBM IAM token response did not contain an access_token.")

    expires_in = payload.get("expires_in", 3600)
    try:
        expires_at = now + max(120.0, float(expires_in))
    except (TypeError, ValueError):
        expires_at = now + 3600.0

    with _iam_lock:
        _iam_cache[cache_key] = (access_token, expires_at)
    return access_token


def _parse_http_error(exc: urllib.error.HTTPError) -> tuple[int | None, str]:
    status_code = getattr(exc, "code", None)
    detail = ""
    try:
        raw = exc.read().decode("utf-8", errors="replace")
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            if "errors" in parsed and isinstance(parsed["errors"], list) and parsed["errors"]:
                first = parsed["errors"][0]
                if isinstance(first, dict):
                    detail = str(first.get("message") or first.get("code") or "")
            elif "error" in parsed:
                err = parsed["error"]
                detail = str(err.get("message") if isinstance(err, dict) else err)
            elif "message" in parsed:
                detail = str(parsed["message"])
    except Exception:
        detail = ""
    return status_code, detail


def _build_request(
    config: LLMProviderConfig,
    messages: list[dict],
    *,
    temperature: float,
    max_tokens: int,
    tools: list[dict] | None,
    tool_choice: str | None,
    timeout: float,
) -> tuple[str, dict, dict[str, str]]:
    if config.is_watsonx:
        token = _fetch_iam_access_token(config.api_key, config.iam_url, timeout=min(timeout, 15.0))
        query = urllib.parse.urlencode({"version": config.watsonx_version})
        url = f"{config.base_url}/text/chat?{query}"
        body: dict = {
            "model_id": config.model,
            "project_id": config.project_id,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            body["tools"] = tools
            if tool_choice:
                body["tool_choice_option"] = tool_choice
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        return url, body, headers

    url = f"{config.base_url}/chat/completions"
    body = {
        "model": config.model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if config.project_id:
        body["project_id"] = config.project_id
    if tools:
        body["tools"] = tools
        if tool_choice:
            body["tool_choice"] = tool_choice
    headers = {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
    }
    return url, body, headers


def chat_completion(
    messages: list[dict],
    *,
    temperature: float = 0.3,
    max_tokens: int = 900,
    tools: list[dict] | None = None,
    tool_choice: str | None = None,
    timeout: float = 30.0,
    config: LLMProviderConfig | None = None,
) -> dict:
    """Execute a chat completion call against IBM watsonx.ai or an OpenAI-compatible API.

    Returns a normalized dict with keys:
      - provider: 'ibm_watsonx' | 'openai_compatible'
      - model: configured model id
      - message: assistant message dict (role, content, optional tool_calls)
      - usage: token usage dict when returned
    """
    cfg = config or get_llm_config()
    if not cfg.is_configured:
        missing = []
        if not cfg.api_key:
            missing.append("AGRIWISE_LLM_API_KEY")
        if not cfg.base_url:
            missing.append("AGRIWISE_LLM_BASE_URL")
        if not cfg.model:
            missing.append("AGRIWISE_LLM_MODEL")
        if cfg.is_watsonx and not cfg.project_id:
            missing.append("AGRIWISE_LLM_PROJECT_ID")
        raise LLMConfigurationError(f"LLM provider is not fully configured (missing: {', '.join(missing)}).")

    url, body, headers = _build_request(
        cfg,
        messages,
        temperature=temperature,
        max_tokens=max_tokens,
        tools=tools,
        tool_choice=tool_choice,
        timeout=timeout,
    )

    max_attempts = 2
    last_error: LLMClientError | None = None
    for attempt in range(max_attempts):
        request = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            choices = payload.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                raise LLMClientError("LLM provider returned no choices.")
            assistant_message = choices[0].get("message")
            if not isinstance(assistant_message, dict):
                raise LLMClientError("LLM provider returned an invalid assistant message.")
            return {
                "provider": cfg.provider_name,
                "model": cfg.model,
                "message": assistant_message,
                "usage": payload.get("usage") or {},
            }
        except urllib.error.HTTPError as exc:
            status_code, detail = _parse_http_error(exc)
            logger.warning(
                "LLM provider %s returned HTTP %s%s",
                cfg.provider_name,
                status_code,
                f": {detail}" if detail else "",
            )
            if status_code == 401 and cfg.is_watsonx and attempt == 0:
                clear_iam_token_cache()
                token = _fetch_iam_access_token(cfg.api_key, cfg.iam_url, timeout=min(timeout, 15.0))
                headers["Authorization"] = f"Bearer {token}"
                continue
            retryable = status_code in (429, 500, 502, 503, 504)
            msg = f"LLM provider HTTP {status_code}" + (f": {detail}" if detail else "")
            last_error = LLMClientError(msg, status_code=status_code, retryable=retryable)
            if retryable and attempt + 1 < max_attempts:
                time.sleep(0.5)
                continue
            raise last_error from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            logger.warning("LLM provider %s request failed: %s", cfg.provider_name, type(exc).__name__)
            last_error = LLMClientError(
                f"LLM provider request failed: {type(exc).__name__}.",
                retryable=True,
            )
            if attempt + 1 < max_attempts:
                time.sleep(0.3)
                continue
            raise last_error from exc

    raise last_error or LLMClientError("LLM provider call failed.")
