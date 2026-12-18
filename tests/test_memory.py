"""Phase 5: follow-up rewriting and session memory."""

from __future__ import annotations

import threading

import pytest

from sqlsage.core.errors import LLMError
from sqlsage.core.types import ChatMessage, ConversationTurn
from sqlsage.memory import ConversationMemory, QuestionRewriter, SessionStore
from sqlsage.memory.rewriter import REWRITE_SYSTEM, clean_rewrite, rewrite_messages
from tests.fakes import FakeLLM

HISTORY = [
    ConversationTurn(
        question="How many invoices were issued in 2009?",
        standalone_question="How many invoices were issued in 2009?",
        sql="SELECT COUNT(*)\nFROM Invoice WHERE strftime('%Y', InvoiceDate) = '2009'",
    )
]


def test_no_history_means_no_llm_call() -> None:
    llm = FakeLLM([])
    assert QuestionRewriter(llm).rewrite("  How many tracks?  ", []) == "How many tracks?"
    assert llm.calls == []
    assert QuestionRewriter(None).rewrite("and 2010?", HISTORY) == "and 2010?"


def test_rewrite_uses_history_and_sql() -> None:
    llm = FakeLLM(["How many invoices were issued in 2010?"])
    out = QuestionRewriter(llm).rewrite("and in 2010?", HISTORY)
    assert out == "How many invoices were issued in 2010?"
    system, user = llm.calls[0]
    assert system.content == REWRITE_SYSTEM
    assert "Q1: How many invoices were issued in 2009?" in user.content
    # SQL is flattened onto one line
    assert "SQL1: SELECT COUNT(*) FROM Invoice WHERE" in user.content
    assert user.content.endswith("Latest question: and in 2010?\nStandalone question:")


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("Standalone question: How many in 2010?", "How many in 2010?"),
        ('"How many in 2010?"', "How many in 2010?"),
        (
            "<think>they mean invoices</think>\nHow many invoices in 2010?",
            "How many invoices in 2010?",
        ),
        ("\n\nHow many in 2010?\nExplanation: I resolved the year.", "How many in 2010?"),
        ("`How many in 2010?`", "How many in 2010?"),
    ],
)
def test_clean_rewrite(reply: str, expected: str) -> None:
    assert clean_rewrite(reply) == expected


@pytest.mark.parametrize(
    "reply",
    ["", "   ", "SELECT COUNT(*) FROM Invoice", "x" * 1000],
)
def test_bad_rewrites_fall_back_to_original(reply: str) -> None:
    assert QuestionRewriter(FakeLLM([reply])).rewrite("and in 2010?", HISTORY) == "and in 2010?"


def test_llm_error_falls_back_to_original() -> None:
    class Down(FakeLLM):
        def complete(self, messages: list[ChatMessage], **kw: object):  # type: ignore[override]
            raise LLMError("unreachable")

    assert QuestionRewriter(Down()).rewrite("and in 2010?", HISTORY) == "and in 2010?"


def test_rewrite_messages_without_sql() -> None:
    turn = ConversationTurn(question="q", standalone_question="Earlier?", sql=None)
    user = rewrite_messages("now?", [turn])[1].content
    assert "Q1: Earlier?" in user
    assert "SQL1" not in user


# ---------------------------------------------------------------------------
# memory / sessions
# ---------------------------------------------------------------------------


def turn(i: int) -> ConversationTurn:
    return ConversationTurn(question=f"q{i}", standalone_question=f"q{i}")


def test_memory_keeps_last_turns() -> None:
    memory = ConversationMemory(max_turns=3)
    for i in range(5):
        memory.add(turn(i))
    assert [t.question for t in memory.turns] == ["q2", "q3", "q4"]
    assert len(memory) == 3
    snapshot = memory.turns
    snapshot.clear()  # callers get a copy
    assert len(memory) == 3
    memory.clear()
    assert memory.turns == []
    with pytest.raises(ValueError, match="at least 1"):
        ConversationMemory(0)


def test_session_store_create_get_delete() -> None:
    ids = iter(["a", "b"])
    store = SessionStore(max_sessions=10, max_turns=2, id_factory=lambda: next(ids))
    sid, memory = store.get()
    assert sid == "a"
    assert memory.max_turns == 2
    memory.add(turn(1))
    same_id, same = store.get("a")
    assert same is memory
    assert same_id == "a"
    assert "a" in store
    assert store.delete("a")
    assert not store.delete("a")
    assert len(store.get("a")[1]) == 0  # recreated empty


def test_session_store_evicts_least_recently_used() -> None:
    store = SessionStore(max_sessions=2)
    store.get("old")
    store.get("mid")
    store.get("old")  # touch: "mid" is now least recently used
    store.get("new")
    assert "old" in store
    assert "new" in store
    assert "mid" not in store
    assert len(store) == 2


def test_memory_is_thread_safe() -> None:
    memory = ConversationMemory(max_turns=50)
    threads = [
        threading.Thread(target=lambda: [memory.add(turn(i)) for i in range(200)]) for _ in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(memory) == 50
