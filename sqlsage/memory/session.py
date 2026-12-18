"""Conversation memory: per-session turn history and a bounded session store."""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable

from sqlsage.core.types import ConversationTurn


class ConversationMemory:
    """The last ``max_turns`` turns of one conversation (thread-safe)."""

    def __init__(self, max_turns: int = 5) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1")
        self.max_turns = max_turns
        self._turns: list[ConversationTurn] = []
        self._lock = threading.Lock()

    @property
    def turns(self) -> list[ConversationTurn]:
        with self._lock:
            return list(self._turns)

    def add(self, turn: ConversationTurn) -> None:
        with self._lock:
            self._turns.append(turn)
            del self._turns[: -self.max_turns]

    def clear(self) -> None:
        with self._lock:
            self._turns.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._turns)


class SessionStore:
    """Least-recently-used map of session id -> :class:`ConversationMemory`.

    Bounded by ``max_sessions`` so a long-running API server cannot grow
    without limit; the least recently used session is evicted first.
    """

    def __init__(
        self,
        *,
        max_sessions: int = 1000,
        max_turns: int = 5,
        id_factory: Callable[[], str] = lambda: uuid.uuid4().hex,
    ) -> None:
        self.max_sessions = max_sessions
        self.max_turns = max_turns
        self._id_factory = id_factory
        self._sessions: OrderedDict[str, ConversationMemory] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, session_id: str | None = None) -> tuple[str, ConversationMemory]:
        """Return ``(session_id, memory)``, creating a session if needed."""
        with self._lock:
            if session_id is None:
                session_id = self._id_factory()
            memory = self._sessions.get(session_id)
            if memory is None:
                memory = ConversationMemory(self.max_turns)
                self._sessions[session_id] = memory
                while len(self._sessions) > self.max_sessions:
                    self._sessions.popitem(last=False)
            else:
                self._sessions.move_to_end(session_id)
            return session_id, memory

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def __contains__(self, session_id: object) -> bool:
        with self._lock:
            return session_id in self._sessions

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)
