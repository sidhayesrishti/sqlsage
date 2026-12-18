"""LLM clients: Ollama (default, fully local) and any OpenAI-compatible server.

Both implement :class:`~sqlsage.core.interfaces.LLMClient` and are selected by
``llm.provider``. "OpenAI-compatible" covers llama.cpp's server, vLLM, LM
Studio, LocalAI and hosted APIs alike, so the same pipeline can be pointed at
a bigger model without code changes.

Transient failures (connection errors, timeouts, 429/5xx) are retried with a
short exponential backoff; everything else surfaces as an :class:`LLMError`
with an actionable message.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import httpx

from sqlsage.core.config import LLMConfig, SQLSageConfig
from sqlsage.core.errors import LLMError
from sqlsage.core.interfaces import LLMClient
from sqlsage.core.logging import get_logger
from sqlsage.core.types import ChatMessage, LLMResponse

log = get_logger(__name__)

_RETRY_STATUS = {408, 429, 500, 502, 503, 504}


class _HTTPLLMClient(LLMClient):
    """Shared HTTP plumbing: retries, timing and error translation."""

    provider_label = "LLM"

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout_s: float = 120.0,
        max_retries: int = 2,
        client: httpx.Client | None = None,
    ) -> None:
        self._model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self._client = client or httpx.Client(timeout=httpx.Timeout(timeout_s, connect=10.0))

    @property
    def model_name(self) -> str:
        return self._model

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop: Sequence[str] | None = None,
    ) -> LLMResponse:
        url, payload, headers = self._request(
            messages,
            temperature=self.temperature if temperature is None else temperature,
            max_tokens=max_tokens or self.max_tokens,
            stop=list(stop) if stop else None,
        )
        started = time.perf_counter()
        data = self._post_with_retries(url, payload, headers)
        latency_ms = (time.perf_counter() - started) * 1000
        response = self._parse(data)
        response.latency_ms = latency_ms
        log.debug(
            "llm.complete",
            provider=self.provider_label,
            model=self._model,
            latency_ms=round(latency_ms, 1),
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
        )
        return response

    def close(self) -> None:
        self._client.close()

    # -- provider hooks ---------------------------------------------------

    def _request(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float,
        max_tokens: int,
        stop: list[str] | None,
    ) -> tuple[str, dict[str, Any], dict[str, str]]:
        raise NotImplementedError

    def _parse(self, data: dict[str, Any]) -> LLMResponse:
        raise NotImplementedError

    def _http_error(self, response: httpx.Response) -> LLMError:
        return LLMError(
            f"{self.provider_label} request failed with HTTP {response.status_code}: "
            f"{response.text[:300]}"
        )

    # -- internals --------------------------------------------------------

    def _post_with_retries(
        self, url: str, payload: dict[str, Any], headers: dict[str, str]
    ) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            if attempt:
                time.sleep(min(0.5 * 2 ** (attempt - 1), 4.0))
            try:
                response = self._client.post(url, json=payload, headers=headers)
            except httpx.TimeoutException as exc:
                last_error = LLMError(f"{self.provider_label} request to {url} timed out")
                last_error.__cause__ = exc
                continue
            except httpx.TransportError as exc:
                last_error = LLMError(
                    f"Cannot reach {self.provider_label} at {self.base_url} ({exc}). "
                    f"{self._unreachable_hint()}"
                )
                last_error.__cause__ = exc
                continue
            if response.status_code in _RETRY_STATUS:
                last_error = self._http_error(response)
                continue
            if response.status_code >= 400:
                raise self._http_error(response)
            try:
                data = response.json()
            except ValueError as exc:
                raise LLMError(f"{self.provider_label} returned non-JSON response") from exc
            if not isinstance(data, dict):
                raise LLMError(f"{self.provider_label} returned unexpected payload: {data!r:.200}")
            return data
        assert last_error is not None
        raise last_error

    def _unreachable_hint(self) -> str:
        return "Check llm.base_url."


class OllamaClient(_HTTPLLMClient):
    provider_label = "Ollama"

    def __init__(self, *, num_ctx: int = 8192, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.num_ctx = num_ctx

    @classmethod
    def from_config(cls, config: SQLSageConfig, **deps: Any) -> OllamaClient:
        llm: LLMConfig = config.llm
        return cls(
            model=llm.model,
            base_url=llm.base_url,
            temperature=llm.temperature,
            max_tokens=llm.max_tokens,
            timeout_s=llm.timeout_s,
            num_ctx=llm.num_ctx,
            client=deps.get("http_client"),
        )

    def _request(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float,
        max_tokens: int,
        stop: list[str] | None,
    ) -> tuple[str, dict[str, Any], dict[str, str]]:
        options: dict[str, Any] = {
            "temperature": temperature,
            "num_predict": max_tokens,
            "num_ctx": self.num_ctx,
        }
        if stop:
            options["stop"] = stop
        payload = {
            "model": self._model,
            "messages": [m.model_dump() for m in messages],
            "stream": False,
            "options": options,
        }
        return f"{self.base_url}/api/chat", payload, {}

    def _parse(self, data: dict[str, Any]) -> LLMResponse:
        message = data.get("message")
        if not isinstance(message, dict) or "content" not in message:
            raise LLMError(f"Unexpected Ollama response: {str(data)[:200]}")
        return LLMResponse(
            text=str(message["content"]),
            model=str(data.get("model", self._model)),
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
        )

    def _http_error(self, response: httpx.Response) -> LLMError:
        if response.status_code == 404 and "not found" in response.text.lower():
            return LLMError(
                f"Ollama model {self._model!r} is not available. Run: ollama pull {self._model}"
            )
        return super()._http_error(response)

    def _unreachable_hint(self) -> str:
        return "Is Ollama running? Start it with `ollama serve`."


class OpenAICompatibleClient(_HTTPLLMClient):
    provider_label = "OpenAI-compatible server"

    def __init__(self, *, api_key: str | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.api_key = api_key

    @classmethod
    def from_config(cls, config: SQLSageConfig, **deps: Any) -> OpenAICompatibleClient:
        llm = config.llm
        return cls(
            model=llm.model,
            base_url=llm.base_url,
            api_key=llm.api_key,
            temperature=llm.temperature,
            max_tokens=llm.max_tokens,
            timeout_s=llm.timeout_s,
            client=deps.get("http_client"),
        )

    def _request(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float,
        max_tokens: int,
        stop: list[str] | None,
    ) -> tuple[str, dict[str, Any], dict[str, str]]:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [m.model_dump() for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if stop:
            payload["stop"] = stop
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        # base_url is expected to include the version prefix, e.g. http://host:8080/v1
        return f"{self.base_url}/chat/completions", payload, headers

    def _parse(self, data: dict[str, Any]) -> LLMResponse:
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected chat completion response: {str(data)[:200]}") from exc
        usage = data.get("usage") or {}
        return LLMResponse(
            text=str(text or ""),
            model=str(data.get("model", self._model)),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )
