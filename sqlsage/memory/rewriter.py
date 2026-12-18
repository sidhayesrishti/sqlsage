"""Rewrite follow-up questions into standalone questions.

"And in 2010?" or "Which of those are from Germany?" can't be linked to a
schema or turned into SQL by themselves. Before linking, the latest question
is rewritten with the conversation so far ("How many invoices were issued in
2010?"). Everything downstream (retrieval, few-shot selection, generation,
evaluation) then works on a self-contained question.

* The first question of a conversation is never rewritten (no LLM call).
* The prompt includes earlier questions *and their SQL*. The SQL often says
  more precisely what "those" refers to.
* The reply is sanity-checked: empty output, a SQL query instead of a
  question, or something many times longer than the input falls back to the
  original question, as does any :class:`LLMError`. A failed rewrite must
  never make things worse than not rewriting.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from sqlsage.core.errors import LLMError
from sqlsage.core.interfaces import LLMClient
from sqlsage.core.logging import get_logger
from sqlsage.core.types import ChatMessage, ConversationTurn

log = get_logger(__name__)

REWRITE_SYSTEM = (
    "You rewrite the user's latest question in a conversation about a database into a "
    "standalone question that can be understood without the conversation. Resolve references "
    "such as 'those', 'it', 'them', 'the same', 'what about ...' and implied filters using the "
    "earlier questions and their SQL. Keep the user's intent and wording otherwise; do not "
    "answer the question and do not write SQL. If the question is already standalone, return "
    "it unchanged. Reply with the rewritten question only, on one line."
)

_THINK = re.compile(r"<think>.*?(</think>|$)", re.DOTALL | re.IGNORECASE)
_PREFIX = re.compile(r"^\s*(standalone|rewritten)?\s*question\s*:\s*", re.IGNORECASE)
_SQL_START = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)
#: A rewrite longer than this many times the original (plus slack) is rejected.
_MAX_GROWTH = 4


def rewrite_messages(question: str, history: Sequence[ConversationTurn]) -> list[ChatMessage]:
    lines = ["Conversation so far:"]
    for i, turn in enumerate(history, 1):
        lines.append(f"Q{i}: {turn.standalone_question}")
        if turn.sql:
            lines.append(f"SQL{i}: {' '.join(turn.sql.split())}")
    lines += ["", f"Latest question: {question}", "Standalone question:"]
    return [
        ChatMessage(role="system", content=REWRITE_SYSTEM),
        ChatMessage(role="user", content="\n".join(lines)),
    ]


def clean_rewrite(text: str) -> str:
    text = _THINK.sub("", text).strip().strip("`").strip()
    line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    line = _PREFIX.sub("", line).strip()
    if len(line) >= 2 and line[0] == line[-1] and line[0] in "\"'":
        line = line[1:-1].strip()
    return line


class QuestionRewriter:
    def __init__(self, llm: LLMClient | None, *, max_tokens: int = 128) -> None:
        self.llm = llm
        self.max_tokens = max_tokens

    def rewrite(self, question: str, history: Sequence[ConversationTurn]) -> str:
        question = question.strip()
        if not history or self.llm is None:
            return question
        try:
            response = self.llm.complete(
                rewrite_messages(question, history), temperature=0.0, max_tokens=self.max_tokens
            )
        except LLMError as exc:
            log.warning("memory.rewrite_failed", error=str(exc))
            return question
        rewritten = clean_rewrite(response.text)
        if (
            not rewritten
            or _SQL_START.match(rewritten)
            or len(rewritten) > _MAX_GROWTH * len(question) + 200
        ):
            log.info("memory.rewrite_rejected", reply=response.text[:120])
            return question
        if rewritten != question:
            log.info("memory.rewritten", original=question, standalone=rewritten)
        return rewritten
