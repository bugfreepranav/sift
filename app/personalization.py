"""Rocchio relevance feedback personalization from job clicks and dwell time."""

import json
import math
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import psycopg
from pydantic import BaseModel, ConfigDict, Field

from app.config import Settings
from app.db import JobStore, PostgresJobStore
from app.embeddings import Embedder, build_job_embedding_text, load_embedding_cache
from app.locks import atomic_replace, get_path_lock
from app.models import utc_now

EventType = Literal["click", "dwell", "save", "dismiss"]

POSTGRES_FEEDBACK_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS user_feedback (
    id SERIAL PRIMARY KEY,
    user_id TEXT NOT NULL,
    job_id INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    event_type TEXT NOT NULL CHECK (event_type IN ('click', 'dwell', 'save', 'dismiss')),
    dwell_seconds DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_user_feedback_user_created
    ON user_feedback (user_id, created_at DESC);
"""


class FeedbackEvent(BaseModel):
    """Single user click, dwell, save, or dismiss signal."""

    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(min_length=1, max_length=100)
    job_id: int = Field(ge=1)
    event_type: EventType
    dwell_seconds: float = Field(default=0.0, ge=0.0, le=3600.0)
    created_at: datetime = Field(default_factory=utc_now)


class FeedbackStats(BaseModel):
    """Summary of recorded personalization feedback for a user."""

    user_id: str
    total_events: int
    positive_events: int
    negative_events: int
    profile_ready: bool
    backend: str


class FeedbackStore(Protocol):
    """Interface for storing click and dwell-time feedback events."""

    backend_name: str

    def ensure_schema(self) -> None:
        """Create feedback table or file if absent."""

    def record_event(self, event: FeedbackEvent) -> FeedbackEvent:
        """Persist a single feedback event."""

    def list_events(self, user_id: str, limit: int = 50) -> list[FeedbackEvent]:
        """Return most recent feedback events for user_id."""


class PostgresFeedbackStore:
    """PostgreSQL implementation of FeedbackStore."""

    backend_name = "postgres"

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url

    def _connect(self) -> psycopg.Connection[Any]:
        return psycopg.connect(self.database_url, connect_timeout=3)

    def ensure_schema(self) -> None:
        """Create user_feedback table and index if absent."""
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(POSTGRES_FEEDBACK_SCHEMA_SQL)
            conn.commit()

    def record_event(self, event: FeedbackEvent) -> FeedbackEvent:
        """Insert a click or dwell-time event into PostgreSQL."""
        sql = """
        INSERT INTO user_feedback (user_id, job_id, event_type, dwell_seconds, created_at)
        VALUES (%s, %s, %s, %s, %s);
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        event.user_id,
                        event.job_id,
                        event.event_type,
                        event.dwell_seconds,
                        event.created_at,
                    ),
                )
            conn.commit()
        return event

    def list_events(self, user_id: str, limit: int = 50) -> list[FeedbackEvent]:
        """Fetch recent feedback events for user_id from PostgreSQL."""
        sql = """
        SELECT user_id, job_id, event_type, dwell_seconds, created_at
        FROM user_feedback
        WHERE user_id = %s
        ORDER BY created_at DESC, id DESC
        LIMIT %s;
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (user_id, limit))
                rows = cur.fetchall()
        return [
            FeedbackEvent(
                user_id=row[0],
                job_id=int(row[1]),
                event_type=row[2],
                dwell_seconds=float(row[3]),
                created_at=row[4],
            )
            for row in rows
        ]


class JsonFeedbackStore:
    """Atomic JSON fallback store for user click and dwell events."""

    backend_name = "json"

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def ensure_schema(self) -> None:
        """Create parent directory and empty feedback list if missing."""
        with get_path_lock(self.path):
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if not self.path.exists():
                self._write_all([])

    def _read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        text = self.path.read_text(encoding="utf-8").strip()
        if not text:
            return []
        data = json.loads(text)
        return data if isinstance(data, list) else []

    def _write_all(self, rows: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(rows, handle, indent=2, default=str)
            atomic_replace(tmp_name, self.path)
        except Exception:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
            raise

    def record_event(self, event: FeedbackEvent) -> FeedbackEvent:
        """Append feedback event to JSON file safely under path lock."""
        with get_path_lock(self.path):
            rows = self._read_all()
            rows.append(event.model_dump(mode="json"))
            self._write_all(rows)
            return event

    def list_events(self, user_id: str, limit: int = 50) -> list[FeedbackEvent]:
        """Return newest feedback events for user_id."""
        with get_path_lock(self.path):
            rows = self._read_all()
        matched = [
            FeedbackEvent.model_validate(item)
            for item in reversed(rows)
            if item.get("user_id") == user_id
        ]
        return matched[:limit]


def get_feedback_store(settings: Settings) -> FeedbackStore:
    """Return PostgreSQL feedback store when reachable, else JSON fallback."""
    pg_store = PostgresFeedbackStore(settings.database_url)
    try:
        pg_store.ensure_schema()
        return pg_store
    except Exception:
        if not settings.use_json_fallback:
            raise
        json_store = JsonFeedbackStore(settings.feedback_json_path)
        json_store.ensure_schema()
        return json_store


def event_weight(event: FeedbackEvent) -> tuple[float, bool]:
    """Map click/dwell/save/dismiss into (weight, is_positive) for Rocchio."""
    if event.event_type == "dismiss":
        return 1.0, False
    if event.event_type == "save":
        return 2.0, True
    if event.event_type == "click":
        dwell_bonus = min(2.0, math.log1p(event.dwell_seconds / 15.0))
        return 1.0 + dwell_bonus, True
    # Pure dwell event: short bounce (< 5s) acts as weak negative signal.
    if event.dwell_seconds < 5.0:
        return 0.5, False
    if event.dwell_seconds < 15.0:
        return 0.4, True
    return min(3.0, 0.75 + math.log1p(event.dwell_seconds / 15.0)), True


def _weighted_centroid(items: list[tuple[np.ndarray, float]]) -> np.ndarray | None:
    if not items:
        return None
    total_weight = sum(weight for _, weight in items)
    if total_weight <= 0.0:
        return None
    accum = np.zeros_like(items[0][0], dtype=np.float32)
    for vec, weight in items:
        accum += vec.astype(np.float32) * float(weight)
    return accum / float(total_weight)


def rocchio_query_vector(
    base_query_vector: list[float] | None,
    positive_vectors: list[tuple[np.ndarray, float]],
    negative_vectors: list[tuple[np.ndarray, float]],
    alpha: float = 1.0,
    beta: float = 0.65,
    gamma: float = 0.25,
) -> list[float] | None:
    """Compute normalized Rocchio updated query vector q' = alpha*q + beta*D+ - gamma*D-."""
    pos_centroid = _weighted_centroid(positive_vectors)
    neg_centroid = _weighted_centroid(negative_vectors)
    if pos_centroid is None and neg_centroid is None:
        return base_query_vector

    if base_query_vector is not None:
        result = np.asarray(base_query_vector, dtype=np.float32) * float(alpha)
    else:
        ref = pos_centroid if pos_centroid is not None else neg_centroid
        assert ref is not None
        result = np.zeros_like(ref, dtype=np.float32)

    if pos_centroid is not None:
        result = result + pos_centroid * float(beta)
    if neg_centroid is not None:
        result = result - neg_centroid * float(gamma)

    norm = float(np.linalg.norm(result))
    if norm <= 1e-8:
        return base_query_vector
    return (result / norm).astype(np.float32).tolist()


def _resolve_job_vectors(
    job_ids: list[int],
    job_store: JobStore,
    embedder: Embedder,
    settings: Settings,
) -> dict[int, np.ndarray]:
    unique_ids = list(dict.fromkeys(job_ids))
    resolved: dict[int, np.ndarray] = {}
    if isinstance(job_store, PostgresJobStore):
        pg_vecs = job_store.get_embeddings_by_ids(unique_ids)
        for jid, vec in pg_vecs.items():
            resolved[jid] = np.asarray(vec, dtype=np.float32)

    remaining_ids = [jid for jid in unique_ids if jid not in resolved]
    if not remaining_ids:
        return resolved

    with get_path_lock(Path(settings.embeddings_npz_path)):
        cached, cached_dim = load_embedding_cache(Path(settings.embeddings_npz_path))
    if cached_dim and cached_dim != embedder.dim:
        cached = {}

    missing_jobs = []
    for jid in remaining_ids:
        job = job_store.get_job(jid)
        if job is None:
            continue
        entry = cached.get(job.url)
        if entry is not None:
            resolved[jid] = entry[1]
        else:
            missing_jobs.append(job)

    if missing_jobs:
        texts = [build_job_embedding_text(job) for job in missing_jobs]
        vecs = embedder.embed_documents(texts)
        for job, vec in zip(missing_jobs, vecs, strict=True):
            if job.id is not None:
                resolved[job.id] = np.asarray(vec, dtype=np.float32)
    return resolved


def summarize_feedback(
    user_id: str,
    feedback_store: FeedbackStore,
) -> FeedbackStats:
    """Compute positive/negative event counts for user_id."""
    events = feedback_store.list_events(user_id, limit=200)
    pos = sum(1 for ev in events if event_weight(ev)[1])
    neg = len(events) - pos
    return FeedbackStats(
        user_id=user_id,
        total_events=len(events),
        positive_events=pos,
        negative_events=neg,
        profile_ready=pos > 0,
        backend=feedback_store.backend_name,
    )


def personalize_query_vector(
    user_id: str | None,
    base_query_vector: list[float] | None,
    job_store: JobStore,
    feedback_store: FeedbackStore,
    embedder: Embedder,
    settings: Settings,
) -> tuple[list[float] | None, bool]:
    """Adjust base query vector with Rocchio relevance feedback if user has events."""
    if not user_id:
        return base_query_vector, False
    events = feedback_store.list_events(user_id, limit=50)
    if not events:
        return base_query_vector, False

    vectors_by_id = _resolve_job_vectors(
        [ev.job_id for ev in events],
        job_store=job_store,
        embedder=embedder,
        settings=settings,
    )
    # Keep newest polarity per job_id and cap repeated click weight so one job cannot dominate.
    max_weight_per_job = 3.0
    per_job: dict[int, tuple[np.ndarray, float, bool]] = {}
    for ev in events:
        vec = vectors_by_id.get(ev.job_id)
        if vec is None:
            continue
        weight, is_pos = event_weight(ev)
        existing = per_job.get(ev.job_id)
        if existing is None:
            per_job[ev.job_id] = (vec, min(weight, max_weight_per_job), is_pos)
        elif existing[2] == is_pos:
            per_job[ev.job_id] = (
                existing[0],
                min(existing[1] + weight, max_weight_per_job),
                is_pos,
            )

    pos_items: list[tuple[np.ndarray, float]] = [
        (vec, weight) for vec, weight, is_pos in per_job.values() if is_pos
    ]
    neg_items: list[tuple[np.ndarray, float]] = [
        (vec, weight) for vec, weight, is_pos in per_job.values() if not is_pos
    ]

    if not pos_items and not neg_items:
        return base_query_vector, False

    updated = rocchio_query_vector(
        base_query_vector=base_query_vector,
        positive_vectors=pos_items,
        negative_vectors=neg_items,
    )
    return updated, updated is not None
