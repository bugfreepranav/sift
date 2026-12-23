"""Long-term user preference memory (PostgreSQL) and session memory (Redis)."""

import json
import os
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Protocol

import psycopg
import redis
from pydantic import BaseModel, ConfigDict, Field

from app.config import Settings
from app.locks import atomic_replace, get_path_lock
from app.models import CompanyType, utc_now


class SessionOwnershipError(PermissionError):
    """Raised when a user accesses or writes to a session owned by another user."""

POSTGRES_PREFERENCES_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS user_preferences (
    user_id TEXT PRIMARY KEY,
    preferred_roles TEXT[] NOT NULL DEFAULT '{}',
    preferred_locations TEXT[] NOT NULL DEFAULT '{}',
    remote_only BOOLEAN NULL,
    company_type TEXT NULL CHECK (company_type IN ('startup', 'large')),
    excluded_companies TEXT[] NOT NULL DEFAULT '{}',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""


class UserPreferences(BaseModel):
    """Persistent user job search preferences stored in PostgreSQL."""

    model_config = ConfigDict(extra="forbid")

    user_id: str
    preferred_roles: list[str] = Field(default_factory=list)
    preferred_locations: list[str] = Field(default_factory=list)
    remote_only: bool | None = None
    company_type: CompanyType | None = None
    excluded_companies: list[str] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=utc_now)


class ChatMessage(BaseModel):
    """Single message stored in short-term session memory."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str
    timestamp: datetime = Field(default_factory=utc_now)


class PreferenceStore(Protocol):
    """Interface for lasting user preference persistence."""

    backend_name: str

    def ensure_schema(self) -> None:
        """Initialize backing storage if absent."""

    def get_preferences(self, user_id: str) -> UserPreferences:
        """Fetch stored preferences for user_id, returning defaults if absent."""

    def save_preferences(self, prefs: UserPreferences) -> UserPreferences:
        """Persist user preferences atomically."""


class SessionStore(Protocol):
    """Interface for short-term conversational session memory."""

    backend_name: str

    def get_owner(self, session_id: str) -> str | None:
        """Return owning user_id for session_id, if claimed."""

    def get_history(self, session_id: str, user_id: str | None = None) -> list[ChatMessage]:
        """Return ordered conversation messages for session_id."""

    def append_messages(
        self,
        session_id: str,
        messages: list[ChatMessage],
        user_id: str | None = None,
    ) -> None:
        """Append messages to session history with bounded retention."""

    def clear_session(self, session_id: str, user_id: str | None = None) -> None:
        """Delete session history."""


class PostgresPreferenceStore:
    """PostgreSQL implementation of lasting user preference memory."""

    backend_name = "postgres"

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url

    def _connect(self) -> psycopg.Connection[Any]:
        return psycopg.connect(self.database_url, connect_timeout=3)

    def ensure_schema(self) -> None:
        """Create user_preferences table if absent."""
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(POSTGRES_PREFERENCES_SCHEMA_SQL)
            conn.commit()

    def get_preferences(self, user_id: str) -> UserPreferences:
        """Fetch user preferences from PostgreSQL."""
        query = (
            "SELECT user_id, preferred_roles, preferred_locations, remote_only, "
            "company_type, excluded_companies, updated_at "
            "FROM user_preferences WHERE user_id = %s;"
        )
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(query, (user_id,))
                row = cur.fetchone()
        if not row:
            return UserPreferences(user_id=user_id)
        return UserPreferences(
            user_id=row[0],
            preferred_roles=list(row[1] or []),
            preferred_locations=list(row[2] or []),
            remote_only=row[3],
            company_type=row[4],
            excluded_companies=list(row[5] or []),
            updated_at=row[6],
        )

    def save_preferences(self, prefs: UserPreferences) -> UserPreferences:
        """Upsert user preferences into PostgreSQL."""
        now = utc_now()
        sql = """
        INSERT INTO user_preferences (
            user_id, preferred_roles, preferred_locations,
            remote_only, company_type, excluded_companies, updated_at
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (user_id) DO UPDATE SET
            preferred_roles = EXCLUDED.preferred_roles,
            preferred_locations = EXCLUDED.preferred_locations,
            remote_only = EXCLUDED.remote_only,
            company_type = EXCLUDED.company_type,
            excluded_companies = EXCLUDED.excluded_companies,
            updated_at = EXCLUDED.updated_at;
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        prefs.user_id,
                        prefs.preferred_roles,
                        prefs.preferred_locations,
                        prefs.remote_only,
                        prefs.company_type,
                        prefs.excluded_companies,
                        now,
                    ),
                )
            conn.commit()
        return prefs.model_copy(update={"updated_at": now})


class JsonPreferenceStore:
    """Atomic JSON fallback store for user preferences."""

    backend_name = "json"

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def ensure_schema(self) -> None:
        """Ensure parent directory and JSON map file exist."""
        with get_path_lock(self.path):
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if not self.path.exists():
                self._write_all({})

    def _read_all(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        text = self.path.read_text(encoding="utf-8").strip()
        if not text:
            return {}
        data = json.loads(text)
        return data if isinstance(data, dict) else {}

    def _write_all(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle, indent=2, default=str)
            atomic_replace(tmp_name, self.path)
        except Exception:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
            raise

    def get_preferences(self, user_id: str) -> UserPreferences:
        """Fetch preferences from local JSON file."""
        with get_path_lock(self.path):
            all_prefs = self._read_all()
        raw = all_prefs.get(user_id)
        if not raw:
            return UserPreferences(user_id=user_id)
        return UserPreferences.model_validate(raw)

    def save_preferences(self, prefs: UserPreferences) -> UserPreferences:
        """Upsert preferences into local JSON file safely under path lock."""
        now = utc_now()
        updated = prefs.model_copy(update={"updated_at": now})
        with get_path_lock(self.path):
            all_prefs = self._read_all()
            all_prefs[prefs.user_id] = updated.model_dump(mode="json")
            self._write_all(all_prefs)
        return updated


class RedisSessionStore:
    """Redis-backed short-term session memory store with atomic list updates."""

    backend_name = "redis"

    def __init__(
        self,
        redis_url: str,
        ttl_seconds: int = 86400,
        max_messages: int = 20,
        client: Any | None = None,
    ) -> None:
        self.client = client or redis.from_url(
            redis_url,
            decode_responses=True,
            socket_connect_timeout=2,
        )
        self.ttl_seconds = ttl_seconds
        self.max_messages = max_messages

    def ping(self) -> bool:
        """Verify live Redis connectivity."""
        return bool(self.client.ping())

    def _legacy_key(self, session_id: str) -> str:
        return f"sift:session:{session_id}"

    def _messages_key(self, session_id: str) -> str:
        return f"sift:session:{session_id}:messages"

    def _owner_key(self, session_id: str) -> str:
        return f"sift:session:{session_id}:owner"

    def get_owner(self, session_id: str) -> str | None:
        """Return owning user_id recorded for session_id."""
        owner = self.client.get(self._owner_key(session_id))
        return str(owner) if owner else None

    def _verify_or_claim_owner(self, session_id: str, user_id: str | None, *, claim: bool) -> None:
        if user_id is None:
            return
        owner_key = self._owner_key(session_id)
        if claim:
            claimed = self.client.set(owner_key, user_id, ex=self.ttl_seconds, nx=True)
            if claimed:
                return
        existing = self.client.get(owner_key)
        if existing is not None and str(existing) != user_id:
            raise SessionOwnershipError(f"Session '{session_id}' belongs to a different user")
        if existing is not None and claim:
            self.client.expire(owner_key, self.ttl_seconds)

    def get_history(self, session_id: str, user_id: str | None = None) -> list[ChatMessage]:
        """Load ordered session messages from Redis."""
        self._verify_or_claim_owner(session_id, user_id, claim=False)
        items = self.client.lrange(self._messages_key(session_id), 0, -1)
        if items:
            return [ChatMessage.model_validate_json(item) for item in items]
        raw = self.client.get(self._legacy_key(session_id))
        if not raw:
            return []
        legacy_items = json.loads(raw)
        return [ChatMessage.model_validate(item) for item in legacy_items]

    def append_messages(
        self,
        session_id: str,
        messages: list[ChatMessage],
        user_id: str | None = None,
    ) -> None:
        """Atomically append messages to Redis session list and refresh TTL."""
        self._verify_or_claim_owner(session_id, user_id, claim=True)
        if not messages:
            return
        msg_key = self._messages_key(session_id)
        serialized = [msg.model_dump_json() for msg in messages]
        pipe = self.client.pipeline(transaction=True)
        pipe.rpush(msg_key, *serialized)
        pipe.ltrim(msg_key, -self.max_messages, -1)
        pipe.expire(msg_key, self.ttl_seconds)
        pipe.execute()

    def clear_session(self, session_id: str, user_id: str | None = None) -> None:
        """Remove session keys from Redis after ownership check."""
        self._verify_or_claim_owner(session_id, user_id, claim=False)
        self.client.delete(
            self._messages_key(session_id),
            self._owner_key(session_id),
            self._legacy_key(session_id),
        )


class InMemorySessionStore:
    """Thread-safe, TTL-bounded in-memory fallback session store."""

    backend_name = "memory"

    def __init__(
        self,
        max_messages: int = 20,
        ttl_seconds: int = 86400,
        max_sessions: int = 1000,
    ) -> None:
        self.max_messages = max_messages
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max_sessions
        self._lock = threading.Lock()
        self._sessions: dict[str, list[ChatMessage]] = {}
        self._owners: dict[str, str] = {}
        self._expires_at: dict[str, float] = {}

    def _prune_locked(self, now: float) -> None:
        expired = [sid for sid, exp in self._expires_at.items() if exp <= now]
        for sid in expired:
            self._sessions.pop(sid, None)
            self._owners.pop(sid, None)
            self._expires_at.pop(sid, None)
        while len(self._sessions) > self.max_sessions and self._expires_at:
            oldest_sid = min(self._expires_at, key=lambda sid: self._expires_at[sid])
            self._sessions.pop(oldest_sid, None)
            self._owners.pop(oldest_sid, None)
            self._expires_at.pop(oldest_sid, None)

    def get_owner(self, session_id: str) -> str | None:
        """Return owning user_id for an active non-expired session."""
        with self._lock:
            self._prune_locked(time.monotonic())
            return self._owners.get(session_id)

    def get_history(self, session_id: str, user_id: str | None = None) -> list[ChatMessage]:
        """Return messages stored in memory for session_id."""
        with self._lock:
            self._prune_locked(time.monotonic())
            owner = self._owners.get(session_id)
            if user_id is not None and owner is not None and owner != user_id:
                raise SessionOwnershipError(f"Session '{session_id}' belongs to a different user")
            return list(self._sessions.get(session_id, []))

    def append_messages(
        self,
        session_id: str,
        messages: list[ChatMessage],
        user_id: str | None = None,
    ) -> None:
        """Append messages under lock, bind session owner, and enforce TTL/bounds."""
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            owner = self._owners.get(session_id)
            if user_id is not None:
                if owner is not None and owner != user_id:
                    raise SessionOwnershipError(
                        f"Session '{session_id}' belongs to a different user"
                    )
                self._owners[session_id] = user_id
            history = self._sessions.setdefault(session_id, [])
            history.extend(messages)
            self._sessions[session_id] = history[-self.max_messages :]
            self._expires_at[session_id] = now + max(1, self.ttl_seconds)
            self._prune_locked(now)

    def clear_session(self, session_id: str, user_id: str | None = None) -> None:
        """Clear in-memory session history."""
        with self._lock:
            owner = self._owners.get(session_id)
            if user_id is not None and owner is not None and owner != user_id:
                raise SessionOwnershipError(f"Session '{session_id}' belongs to a different user")
            self._sessions.pop(session_id, None)
            self._owners.pop(session_id, None)
            self._expires_at.pop(session_id, None)


_IN_MEMORY_SESSIONS = InMemorySessionStore()


def get_preference_store(settings: Settings) -> PreferenceStore:
    """Return PostgreSQL preference store when reachable, else JSON fallback."""
    pg_store = PostgresPreferenceStore(settings.database_url)
    try:
        pg_store.ensure_schema()
        return pg_store
    except Exception:
        if not settings.use_json_fallback:
            raise
        json_store = JsonPreferenceStore(settings.preferences_json_path)
        json_store.ensure_schema()
        return json_store


def get_session_store(settings: Settings) -> SessionStore:
    """Return Redis session store when reachable, else in-memory fallback."""
    redis_store = RedisSessionStore(
        settings.redis_url,
        ttl_seconds=settings.session_ttl_seconds,
    )
    try:
        if redis_store.ping():
            return redis_store
    except Exception:
        if not settings.use_json_fallback:
            raise
    return _IN_MEMORY_SESSIONS
