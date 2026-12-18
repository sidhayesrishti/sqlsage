"""Test doubles shared across test modules."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from sqlsage.core.interfaces import LLMClient
from sqlsage.core.types import ChatMessage, LLMResponse


class FakeLLM(LLMClient):
    """Scripted LLM: replies come from a list, or from a function of the messages."""

    def __init__(
        self,
        replies: Sequence[str] | Callable[[Sequence[ChatMessage]], str] = (),
        *,
        model: str = "fake-llm",
    ) -> None:
        self._replies = replies if callable(replies) else list(replies)
        self._model = model
        self.calls: list[list[ChatMessage]] = []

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
        self.calls.append(list(messages))
        if callable(self._replies):
            text = self._replies(messages)
        else:
            if not self._replies:
                raise AssertionError("FakeLLM ran out of scripted replies")
            text = self._replies.pop(0)
        return LLMResponse(text=text, model=self._model)
