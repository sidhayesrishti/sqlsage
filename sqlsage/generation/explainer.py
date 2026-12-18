"""Short natural-language explanations of query results.

Two rules keep the explanation honest:

* **Empty results are never sent to the LLM.** The answer is a fixed
  statement that the query returned no rows, because a model asked to
  "explain" an empty table tends to invent an answer.
* **The LLM only sees the rows** (at most ``max_rows``) and is told to use
  nothing else. If the call fails, a deterministic summary is returned, so a
  slow or broken explanation never fails a query whose SQL worked.
"""

from __future__ import annotations

import re

from sqlsage.core.errors import LLMError
from sqlsage.core.interfaces import LLMClient
from sqlsage.core.logging import get_logger
from sqlsage.core.types import ExecutionResult
from sqlsage.generation.prompts import explanation_messages

log = get_logger(__name__)

EMPTY_RESULT_EXPLANATION = (
    "The query ran successfully but returned no rows, so the database has no data matching "
    "this question."
)
_THINK = re.compile(r"<think>.*?(</think>|$)", re.DOTALL | re.IGNORECASE)


def template_explanation(result: ExecutionResult) -> str:
    if result.row_count == 0:
        return EMPTY_RESULT_EXPLANATION
    if result.row_count == 1 and len(result.columns) == 1:
        return f"The result is {result.columns[0]} = {result.rows[0][0]}."
    noun = "row" if result.row_count == 1 else "rows"
    text = f"The query returned {result.row_count} {noun} ({', '.join(result.columns)})."
    if result.truncated:
        text += " The result was truncated at the row limit."
    return text


class ResultExplainer:
    def __init__(self, llm: LLMClient | None = None, *, max_rows: int = 20, max_tokens: int = 200):
        self.llm = llm
        self.max_rows = max_rows
        self.max_tokens = max_tokens

    def explain(self, question: str, sql: str, result: ExecutionResult) -> str:
        if result.row_count == 0 or self.llm is None:
            return template_explanation(result)
        try:
            response = self.llm.complete(
                explanation_messages(question, sql, result, max_rows=self.max_rows),
                temperature=0.0,
                max_tokens=self.max_tokens,
            )
        except LLMError as exc:
            log.warning("explain.failed", error=str(exc))
            return template_explanation(result)
        text = _THINK.sub("", response.text).strip().strip("`").strip()
        return text or template_explanation(result)
