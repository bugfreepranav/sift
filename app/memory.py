"""Long-term user preference memory (PostgreSQL) and session memory (Redis)."""

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Protocol

import psycopg
import redis
from pydantic import BaseModel, ConfigDict, Field

from app.config import Settings
from app.models import CompanyType, utc_now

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

    def get_history(self, session_id: str) -> list[ChatMessage]:
        """Return ordered conversation messages for session_id."""

    def append_messages(self, session_id: str, messages: list[ChatMessage]) -> None:
        """Append messages to session history with bounded retention."""

    def clear_session(self, session_id: str) -> None:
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
            os.replace(tmp_name, self.path)
        except Exception:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
            raise

    def get_preferences(self, user_id: str) -> UserPreferences:
        """Fetch preferences from local JSON file."""
        all_prefs = self._read_all()
        raw = all_prefs.get(user_id)
        if not raw:
            return UserPreferences(user_id=user_id)
        return UserPreferences.model_validate(raw)

    def save_preferences(self, prefs: UserPreferences) -> UserPreferences:
        """Upsert preferences into local JSON file."""
        now = utc_now()
        updated = prefs.model_copy(update={"updated_at": now})
        all_prefs = self._read_all()
        all_prefs[prefs.user_id] = updated.model_dump(mode="json")
        self._write_all(all_prefs)
        return updated


class RedisSessionStore:
    """Redis-backed short-term session memory store."""

    backend_name = "redis"

    def __init__(self, redis_url: str, ttl_seconds: int = 86400, max_messages: int = 20) -> None:
        self.client = redis.from_url(redis_url, decode_responses=True, socket_connect_timeout=2)
        self.ttl_seconds = ttl_seconds
        self.max_messages = max_messages

    def ping(self) -> bool:
        """Verify live Redis connectivity."""
        return bool(self.client.ping())

    def _key(self, session_id: str) -> str:
        return f"sift:session:{session_id}"

    def get_history(self, session_id: str) -> list[ChatMessage]:
        """Load ordered session messages from Redis."""
        raw = self.client.get(self._key(session_id))
        if not raw:
            return []
        items = json.loads(raw)
        return [ChatMessage.model_validate(item) for item in items]

    def append_messages(self, session_id: str, messages: list[ChatMessage]) -> None:
        """Append messages to Redis session list and refresh TTL."""
        history = self.get_history(session_id)
        history.extend(messages)
        trimmed = history[-self.max_messages :]
        payload = json.dumps([msg.model_dump(mode="json") for msg in trimmed])
        self.client.set(self._key(session_id), payload, ex=self.ttl_seconds)

    def clear_session(self, session_id: str) -> None:
        """Remove session key from Redis."""
        self.client.delete(self._key(session_id))


class InMemorySessionStore:
    """In-memory fallback session store when Redis is unavailable."""

    backend_name = "memory"

    def __init__(self, max_messages: int = 20) -> None:
        self.max_messages = max_messages
        self._sessions: dict[str, list[ChatMessage]] = {}

    def get_history(self, session_id: str) -> list[ChatMessage]:
        """Return messages stored in memory for session_id."""
        return list(self._sessions.get(session_id, []))

    def append_messages(self, session_id: str, messages: list[ChatMessage]) -> None:
        """Append messages and keep recent window in memory."""
        history = self._sessions.setdefault(session_id, [])
        history.extend(messages)
        self._sessions[session_id] = history[-self.max_messages :]

    def clear_session(self, session_id: str) -> None:
        """Clear in-memory session history."""
        self._sessions.pop(session_id, None)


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
