"""Optional LLM-written descriptions of tables and columns, cached on disk.

Cryptic schemas (``cust_flg``, ``T_ORD_HDR``) retrieve poorly because neither
embeddings nor BM25 can connect them to the user's words. A one-line
description per table and a short phrase per column bridges that gap.

* One LLM call per table, asking for strict JSON.
* Results are cached in ``descriptions.json`` keyed by ``model + table structure
  hash``, so re-indexing an unchanged table costs nothing, and changing a table
  (or the model) invalidates only that entry.
* Existing descriptions (e.g. Postgres ``COMMENT ON``) are never overwritten.
* A bad or unparseable response is logged and skipped: descriptions are an
  enhancement, never a reason for indexing to fail.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from sqlsage.core.errors import LLMError
from sqlsage.core.interfaces import LLMClient
from sqlsage.core.logging import get_logger
from sqlsage.core.types import ChatMessage, SchemaInfo, TableInfo

log = get_logger(__name__)

SYSTEM_PROMPT = (
    "You document database schemas. Given one table, reply with ONLY a JSON object of the "
    'form {"table": "<one sentence>", "columns": {"<column>": "<short phrase>", ...}}. '
    "Describe what the data means in business terms, not the SQL type. Be concise."
)


def _table_prompt(table: TableInfo) -> str:
    lines = [f"Table: {table.name}"]
    for col in table.columns:
        extra = []
        if col.primary_key:
            extra.append("primary key")
        if col.sample_values:
            extra.append("e.g. " + ", ".join(col.sample_values[:3]))
        suffix = f" ({'; '.join(extra)})" if extra else ""
        lines.append(f"- {col.name} {col.type}{suffix}")
    for fk in table.foreign_keys:
        lines.append(
            f"Foreign key: ({', '.join(fk.columns)}) -> {fk.ref_table}({', '.join(fk.ref_columns)})"
        )
    return "\n".join(lines)


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Pull the first JSON object out of an LLM reply (tolerates fences and prose)."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidates = [fenced.group(1)] if fenced else []
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


class SchemaDescriber:
    def __init__(self, llm: LLMClient, cache_path: Path) -> None:
        self.llm = llm
        self.cache_path = cache_path
        self._cache: dict[str, dict[str, Any]] = self._load_cache()

    def describe(self, schema: SchemaInfo) -> SchemaInfo:
        """Return a copy of ``schema`` with missing descriptions filled in."""
        out = schema.model_copy(deep=True)
        calls = hits = 0
        for table in out.tables:
            key = self._key(schema.dialect, table)
            entry = self._cache.get(key)
            if entry is None:
                entry = self._ask(table)
                calls += 1
                if entry is not None:
                    self._cache[key] = entry
            else:
                hits += 1
            if entry is not None:
                self._apply(table, entry)
        self._save_cache()
        log.info("describe.done", llm_calls=calls, cache_hits=hits)
        return out

    # -- internals --------------------------------------------------------

    def _key(self, dialect: str, table: TableInfo) -> str:
        bare = table.model_copy(deep=True)
        bare.description = None
        structure = SchemaInfo(dialect=dialect, tables=[bare]).structure_hash()
        return f"{self.llm.model_name}:{structure[:16]}"

    def _ask(self, table: TableInfo) -> dict[str, Any] | None:
        messages = [
            ChatMessage(role="system", content=SYSTEM_PROMPT),
            ChatMessage(role="user", content=_table_prompt(table)),
        ]
        try:
            response = self.llm.complete(messages, temperature=0.0, max_tokens=600)
        except LLMError as exc:
            log.warning("describe.llm_failed", table=table.name, error=str(exc))
            return None
        parsed = extract_json_object(response.text)
        if parsed is None:
            log.warning("describe.unparseable", table=table.name, reply=response.text[:120])
            return None
        columns = parsed.get("columns")
        return {
            "table": str(parsed.get("table") or "").strip() or None,
            "columns": {
                str(k): str(v).strip()
                for k, v in (columns.items() if isinstance(columns, dict) else [])
                if str(v).strip()
            },
        }

    @staticmethod
    def _apply(table: TableInfo, entry: dict[str, Any]) -> None:
        if not table.description and entry.get("table"):
            table.description = entry["table"]
        by_lower = {k.lower(): v for k, v in entry.get("columns", {}).items()}
        for col in table.columns:
            if not col.description and col.name.lower() in by_lower:
                col.description = by_lower[col.name.lower()]

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        if not self.cache_path.is_file():
            return {}
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("describe.cache_unreadable", path=str(self.cache_path), error=str(exc))
            return {}
        return data if isinstance(data, dict) else {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._cache, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.cache_path)
