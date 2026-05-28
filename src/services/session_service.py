from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from threading import Lock
from uuid import uuid4

from src.config.settings import get_settings


@dataclass
class ChatMessage:
    role: str
    content: str


@dataclass
class SessionState:
    session_id: str
    messages: list[ChatMessage] = field(default_factory=list)
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class SessionService:
    """In-memory conversation store with TTL-based cleanup."""

    def __init__(self):
        self._sessions: dict[str, SessionState] = {}
        self._lock = Lock()
        self._ttl = timedelta(minutes=get_settings().session_ttl_minutes)

    def create_session(self) -> str:
        session_id = str(uuid4())
        with self._lock:
            self._sessions[session_id] = SessionState(session_id=session_id)
        return session_id

    def get_history(self, session_id: str) -> list[ChatMessage]:
        self._cleanup()
        session = self._sessions.get(session_id)
        if not session:
            return []
        return list(session.messages)

    def append(self, session_id: str, role: str, content: str) -> None:
        with self._lock:
            session = self._sessions.setdefault(
                session_id,
                SessionState(session_id=session_id),
            )
            session.messages.append(ChatMessage(role=role, content=content))
            session.updated_at = datetime.now(timezone.utc)

    def _cleanup(self) -> None:
        cutoff = datetime.now(timezone.utc) - self._ttl
        with self._lock:
            expired = [
                session_id
                for session_id, session in self._sessions.items()
                if session.updated_at < cutoff
            ]
            for session_id in expired:
                del self._sessions[session_id]
