"""The default :class:`SQLGenerator`: prompt an LLM, extract the SQL from its reply."""

from __future__ import annotations

from typing import Any

from sqlsage.core.config import SQLSageConfig
from sqlsage.core.interfaces import LLMClient, SQLGenerator
from sqlsage.core.logging import get_logger
from sqlsage.core.types import GeneratedSQL, GenerationRequest
from sqlsage.generation.prompts import generation_messages
from sqlsage.generation.sql_extract import extract_sql

log = get_logger(__name__)


def resolve_llm(config: SQLSageConfig, deps: dict[str, Any]) -> LLMClient:
    """The injected ``llm`` dependency, or one built from ``llm.provider``."""
    llm = deps.get("llm")
    if llm is None:
        from sqlsage.core.registry import default_registry

        llm = default_registry().create("llm", config.llm.provider, config)
    return llm  # type: ignore[no-any-return]


class LLMGenerator(SQLGenerator):
    def __init__(
        self,
        llm: LLMClient,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> None:
        self.llm = llm
        self.temperature = temperature
        self.max_tokens = max_tokens

    @classmethod
    def from_config(cls, config: SQLSageConfig, **deps: Any) -> LLMGenerator:
        return cls(
            resolve_llm(config, deps),
            temperature=config.llm.temperature,
            max_tokens=config.llm.max_tokens,
        )

    def generate(self, request: GenerationRequest) -> GeneratedSQL:
        """Raises :class:`~sqlsage.core.errors.SQLExtractionError` if the reply has no SQL
        and :class:`~sqlsage.core.errors.LLMError` if the model could not be called."""
        response = self.llm.complete(
            generation_messages(request),
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        sql = extract_sql(response.text)
        log.debug(
            "generation.done",
            model=response.model,
            latency_ms=round(response.latency_ms, 1),
            retry=len(request.feedback),
        )
        return GeneratedSQL(sql=sql, raw_response=response.text, llm=response)
