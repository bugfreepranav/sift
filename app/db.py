"""Storage layer for PostgreSQL (pgvector) and local JSON fallback."""

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

import psycopg
from pgvector.psycopg import register_vector

from app.config import Settings
from app.models import JobRecord, SearchFilters, SearchResult, utc_now

POSTGRES_SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS jobs (
    id SERIAL PRIMARY KEY,
    title TEXT NOT NULL,
    company TEXT NOT NULL,
    company_type TEXT NOT NULL CHECK (company_type IN ('startup', 'large')),
    location TEXT NOT NULL,
    remote BOOLEAN NOT NULL DEFAULT FALSE,
    description TEXT NOT NULL DEFAULT '',
    url TEXT NOT NULL UNIQUE,
    source TEXT NOT NULL CHECK (source IN ('greenhouse', 'lever', 'ashby')),
    posted_at TIMESTAMPTZ NULL,
    first_seen_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_seen_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    embedding vector({embedding_dim}) NULL,
    search_tsv tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
        setweight(to_tsvector('english', coalesce(company, '')), 'B') ||
        setweight(to_tsvector('english', coalesce(location, '')), 'B') ||
        setweight(to_tsvector('english', coalesce(description, '')), 'C')
    ) STORED
);

ALTER TABLE jobs
    ADD COLUMN IF NOT EXISTS embedding vector({embedding_dim}) NULL;

ALTER TABLE jobs
    ADD COLUMN IF NOT EXISTS search_tsv tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
        setweight(to_tsvector('english', coalesce(company, '')), 'B') ||
        setweight(to_tsvector('english', coalesce(location, '')), 'B') ||
        setweight(to_tsvector('english', coalesce(description, '')), 'C')
    ) STORED;

CREATE INDEX IF NOT EXISTS idx_jobs_company_source_active
    ON jobs (company, source, is_active);

CREATE INDEX IF NOT EXISTS idx_jobs_search_tsv
    ON jobs USING GIN (search_tsv);

CREATE INDEX IF NOT EXISTS idx_jobs_embedding_hnsw
    ON jobs USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
"""

_UPSERT_SQL = """
INSERT INTO jobs (
    title, company, company_type, location, remote,
    description, url, source, posted_at,
    first_seen_at, last_seen_at, is_active
)
VALUES (
    %(title)s, %(company)s, %(company_type)s, %(location)s, %(remote)s,
    %(description)s, %(url)s, %(source)s, %(posted_at)s,
    %(now)s, %(now)s, TRUE
)
ON CONFLICT (url) DO UPDATE SET
    title = EXCLUDED.title,
    company = EXCLUDED.company,
    company_type = EXCLUDED.company_type,
    location = EXCLUDED.location,
    remote = EXCLUDED.remote,
    description = EXCLUDED.description,
    source = EXCLUDED.source,
    posted_at = COALESCE(EXCLUDED.posted_at, jobs.posted_at),
    last_seen_at = EXCLUDED.last_seen_at,
    is_active = TRUE
RETURNING (xmax = 0) AS inserted;
"""

_DEACTIVATE_MISSING_SQL = """
UPDATE jobs
SET is_active = FALSE
WHERE company = %(company)s
  AND source = %(source)s
  AND is_active = TRUE
  AND NOT (url = ANY(%(active_urls)s));
"""

_DEACTIVATE_ALL_FOR_COMPANY_SQL = """
UPDATE jobs
SET is_active = FALSE
WHERE company = %(company)s
  AND source = %(source)s
  AND is_active = TRUE;
"""


class JobStore(Protocol):
    """Interface shared by PostgreSQL and local JSON job stores."""

    backend_name: str

    def ensure_schema(self) -> None:
        """Create tables or backing storage if absent."""

    def upsert_jobs(self, jobs: list[JobRecord], now: datetime | None = None) -> tuple[int, int]:
        """Insert or update jobs by URL, returning (inserted, updated)."""

    def mark_missing_inactive(
        self,
        company: str,
        source: str,
        active_urls: set[str],
        now: datetime | None = None,
    ) -> int:
        """Mark active jobs for (company, source) absent from active_urls inactive."""

    def list_jobs(self, active_only: bool = True, limit: int | None = None) -> list[JobRecord]:
        """Return stored jobs ordered by recency/id."""

    def get_job(self, job_id: int) -> JobRecord | None:
        """Return a single job by integer ID."""

    def count_active_jobs(self) -> int:
        """Return count of active jobs in store."""


def _deduplicate_by_url(jobs: list[JobRecord]) -> list[JobRecord]:
    """Deduplicate jobs by canonical URL, external ID, and normalized key."""
    from app.dedupe import deduplicate_jobs

    return deduplicate_jobs(jobs)


def build_postgres_filter_clauses(filters: SearchFilters | None) -> tuple[list[str], dict[str, Any]]:
    """Build parameterized SQL WHERE clauses and bindings for SearchFilters."""
    from app.search import build_postgres_location_regex

    clauses = ["is_active = TRUE"]
    params: dict[str, Any] = {}
    if not filters:
        return clauses, params

    if filters.remote is not None:
        clauses.append("remote = %(remote)s")
        params["remote"] = filters.remote
    if filters.company_type is not None:
        clauses.append("company_type = %(company_type)s")
        params["company_type"] = filters.company_type
    if filters.source is not None:
        clauses.append("source = %(source)s")
        params["source"] = filters.source
    if filters.location:
        loc_regex = build_postgres_location_regex(filters.location)
        if loc_regex:
            clauses.append("location ~* %(location_regex)s")
            params["location_regex"] = loc_regex
    if filters.company:
        clauses.append("company ILIKE %(company)s")
        params["company"] = f"%{filters.company.strip()}%"
    return clauses, params


class PostgresJobStore:
    """PostgreSQL + pgvector implementation of JobStore."""

    backend_name = "postgres"

    def __init__(self, database_url: str, embedding_dim: int = 384) -> None:
        self.database_url = database_url
        self.embedding_dim = embedding_dim

    def _connect(self, register_pgvector: bool = True) -> psycopg.Connection[Any]:
        conn = psycopg.connect(self.database_url, connect_timeout=3)
        if register_pgvector:
            register_vector(conn)
        return conn

    def ensure_schema(self) -> None:
        """Create pgvector extension, jobs table, tsvector GIN, and HNSW indexes."""
        ddl = POSTGRES_SCHEMA_SQL.format(embedding_dim=int(self.embedding_dim))
        with self._connect(register_pgvector=False) as conn:
            with conn.cursor() as cur:
                cur.execute(ddl)
            conn.commit()

    def upsert_jobs(self, jobs: list[JobRecord], now: datetime | None = None) -> tuple[int, int]:
        """Upsert jobs by URL while preserving first_seen_at."""
        deduped = _deduplicate_by_url(jobs)
        if not deduped:
            return 0, 0
        ts = now or utc_now()
        inserted = 0
        updated = 0
        with self._connect() as conn:
            with conn.cursor() as cur:
                for job in deduped:
                    cur.execute(
                        _UPSERT_SQL,
                        {
                            "title": job.title,
                            "company": job.company,
                            "company_type": job.company_type,
                            "location": job.location,
                            "remote": job.remote,
                            "description": job.description,
                            "url": job.url,
                            "source": job.source,
                            "posted_at": job.posted_at,
                            "now": ts,
                        },
                    )
                    row = cur.fetchone()
                    if row and row[0]:
                        inserted += 1
                    else:
                        updated += 1
            conn.commit()
        return inserted, updated

    def mark_missing_inactive(
        self,
        company: str,
        source: str,
        active_urls: set[str],
        now: datetime | None = None,
    ) -> int:
        """Mark previously active jobs absent from a successful fetch inactive."""
        _ = now
        with self._connect() as conn:
            with conn.cursor() as cur:
                if active_urls:
                    cur.execute(
                        _DEACTIVATE_MISSING_SQL,
                        {
                            "company": company,
                            "source": source,
                            "active_urls": list(active_urls),
                        },
                    )
                else:
                    cur.execute(
                        _DEACTIVATE_ALL_FOR_COMPANY_SQL,
                        {"company": company, "source": source},
                    )
                count = cur.rowcount or 0
            conn.commit()
        return count

    def list_jobs(self, active_only: bool = True, limit: int | None = None) -> list[JobRecord]:
        """Return stored jobs from PostgreSQL."""
        clauses = ["WHERE is_active = TRUE"] if active_only else []
        limit_sql = f"LIMIT {int(limit)}" if limit is not None else ""
        query = (
            "SELECT id, title, company, company_type, location, remote, "
            "description, url, source, posted_at, first_seen_at, last_seen_at, is_active "
            f"FROM jobs {' '.join(clauses)} ORDER BY id DESC {limit_sql};"
        )
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(query)
                rows = cur.fetchall()
        return [
            JobRecord(
                id=row[0],
                title=row[1],
                company=row[2],
                company_type=row[3],
                location=row[4],
                remote=row[5],
                description=row[6],
                url=row[7],
                source=row[8],
                posted_at=row[9],
                first_seen_at=row[10],
                last_seen_at=row[11],
                is_active=row[12],
            )
            for row in rows
        ]

    def get_job(self, job_id: int) -> JobRecord | None:
        """Fetch one job by ID from PostgreSQL."""
        query = (
            "SELECT id, title, company, company_type, location, remote, "
            "description, url, source, posted_at, first_seen_at, last_seen_at, is_active "
            "FROM jobs WHERE id = %s;"
        )
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(query, (job_id,))
                row = cur.fetchone()
        if not row:
            return None
        return JobRecord(
            id=row[0],
            title=row[1],
            company=row[2],
            company_type=row[3],
            location=row[4],
            remote=row[5],
            description=row[6],
            url=row[7],
            source=row[8],
            posted_at=row[9],
            first_seen_at=row[10],
            last_seen_at=row[11],
            is_active=row[12],
        )

    def count_active_jobs(self) -> int:
        """Return count of active jobs in PostgreSQL."""
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM jobs WHERE is_active = TRUE;")
                row = cur.fetchone()
        return int(row[0]) if row else 0

    def list_missing_embeddings(self) -> list[JobRecord]:
        """Return active jobs whose embedding column is NULL."""
        query = (
            "SELECT id, title, company, company_type, location, remote, "
            "description, url, source, posted_at, first_seen_at, last_seen_at, is_active "
            "FROM jobs WHERE is_active = TRUE AND embedding IS NULL ORDER BY id DESC;"
        )
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(query)
                rows = cur.fetchall()
        return [
            JobRecord(
                id=row[0],
                title=row[1],
                company=row[2],
                company_type=row[3],
                location=row[4],
                remote=row[5],
                description=row[6],
                url=row[7],
                source=row[8],
                posted_at=row[9],
                first_seen_at=row[10],
                last_seen_at=row[11],
                is_active=row[12],
            )
            for row in rows
        ]

    def save_embeddings(self, embeddings_by_url: dict[str, list[float]]) -> int:
        """Store pgvector embeddings keyed by unique job URL."""
        if not embeddings_by_url:
            return 0
        updated = 0
        with self._connect() as conn:
            with conn.cursor() as cur:
                for url, vector in embeddings_by_url.items():
                    cur.execute(
                        "UPDATE jobs SET embedding = %s::vector WHERE url = %s;",
                        (vector, url),
                    )
                    updated += cur.rowcount or 0
            conn.commit()
        return updated

    @staticmethod
    def _vector_to_list(value: Any) -> list[float]:
        """Convert a pgvector Vector object or sequence into plain floats."""
        if hasattr(value, "to_list"):
            return [float(x) for x in value.to_list()]
        return [float(x) for x in value]

    def get_embeddings_by_ids(self, job_ids: list[int]) -> dict[int, list[float]]:
        """Fetch stored pgvector embeddings for given job IDs."""
        if not job_ids:
            return {}
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, embedding FROM jobs WHERE id = ANY(%s) AND embedding IS NOT NULL;",
                    (job_ids,),
                )
                rows = cur.fetchall()
        return {int(row[0]): self._vector_to_list(row[1]) for row in rows}

    def hybrid_search(
        self,
        query: str,
        query_vector: list[float] | None,
        filters: SearchFilters | None = None,
        limit: int = 20,
        rrf_k: int = 20,
        lexical_weight: float = 1.3,
    ) -> list[SearchResult]:
        """Run tsvector + pgvector HNSW hybrid search merged with RRF."""
        clauses, filter_params = build_postgres_filter_clauses(filters)
        params: dict[str, Any] = {
            **filter_params,
            "query": query.strip(),
            "query_vec": query_vector,
            "limit": limit,
            "candidate_limit": max(limit * 5, 100),
            "rrf_k": rrf_k,
            "lexical_weight": lexical_weight,
        }

        where_sql = " AND ".join(clauses)
        has_text = bool(params["query"])
        has_vec = query_vector is not None

        if has_text and has_vec:
            sql = f"""
            WITH filtered AS (
                SELECT id, search_tsv, embedding
                FROM jobs
                WHERE {where_sql}
            ),
            fts AS (
                SELECT id,
                       ROW_NUMBER() OVER (
                           ORDER BY ts_rank_cd(search_tsv, websearch_to_tsquery('english', %(query)s)) DESC, id DESC
                       ) AS fts_rank
                FROM filtered
                WHERE search_tsv @@ websearch_to_tsquery('english', %(query)s)
                LIMIT %(candidate_limit)s
            ),
            vec AS (
                SELECT id,
                       ROW_NUMBER() OVER (
                           ORDER BY embedding <=> %(query_vec)s::vector ASC, id DESC
                       ) AS vec_rank
                FROM filtered
                WHERE embedding IS NOT NULL
                ORDER BY embedding <=> %(query_vec)s::vector ASC
                LIMIT %(candidate_limit)s
            ),
            fused AS (
                SELECT COALESCE(fts.id, vec.id) AS id,
                       COALESCE(%(lexical_weight)s / (%(rrf_k)s + fts.fts_rank), 0.0)
                       + COALESCE(1.0 / (%(rrf_k)s + vec.vec_rank), 0.0) AS rrf_score,
                       fts.fts_rank,
                       vec.vec_rank
                FROM fts
                FULL OUTER JOIN vec ON fts.id = vec.id
            )
            SELECT j.id, j.title, j.company, j.company_type, j.location, j.remote,
                   j.description, j.url, j.source, j.posted_at, j.first_seen_at,
                   j.last_seen_at, j.is_active, fused.rrf_score, fused.fts_rank, fused.vec_rank
            FROM fused
            JOIN jobs j ON j.id = fused.id
            ORDER BY fused.rrf_score DESC, j.id DESC
            LIMIT %(limit)s;
            """
        elif has_vec:
            sql = f"""
            SELECT id, title, company, company_type, location, remote,
                   description, url, source, posted_at, first_seen_at,
                   last_seen_at, is_active,
                   1.0 - (embedding <=> %(query_vec)s::vector) AS score,
                   NULL::bigint AS fts_rank,
                   ROW_NUMBER() OVER (ORDER BY embedding <=> %(query_vec)s::vector ASC, id DESC) AS vec_rank
            FROM jobs
            WHERE {where_sql} AND embedding IS NOT NULL
            ORDER BY embedding <=> %(query_vec)s::vector ASC, id DESC
            LIMIT %(limit)s;
            """
        elif has_text:
            sql = f"""
            SELECT id, title, company, company_type, location, remote,
                   description, url, source, posted_at, first_seen_at,
                   last_seen_at, is_active,
                   ts_rank_cd(search_tsv, websearch_to_tsquery('english', %(query)s)) AS score,
                   ROW_NUMBER() OVER (
                       ORDER BY ts_rank_cd(search_tsv, websearch_to_tsquery('english', %(query)s)) DESC, id DESC
                   ) AS fts_rank,
                   NULL::bigint AS vec_rank
            FROM jobs
            WHERE {where_sql} AND search_tsv @@ websearch_to_tsquery('english', %(query)s)
            ORDER BY score DESC, id DESC
            LIMIT %(limit)s;
            """
        else:
            sql = f"""
            SELECT id, title, company, company_type, location, remote,
                   description, url, source, posted_at, first_seen_at,
                   last_seen_at, is_active,
                   1.0 AS score, NULL::bigint AS fts_rank, NULL::bigint AS vec_rank
            FROM jobs
            WHERE {where_sql}
            ORDER BY posted_at DESC NULLS LAST, id DESC
            LIMIT %(limit)s;
            """

        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()

        return [
            SearchResult(
                job=JobRecord(
                    id=row[0],
                    title=row[1],
                    company=row[2],
                    company_type=row[3],
                    location=row[4],
                    remote=row[5],
                    description=row[6],
                    url=row[7],
                    source=row[8],
                    posted_at=row[9],
                    first_seen_at=row[10],
                    last_seen_at=row[11],
                    is_active=row[12],
                ),
                score=float(row[13]),
                fts_rank=int(row[14]) if row[14] is not None else None,
                vec_rank=int(row[15]) if row[15] is not None else None,
            )
            for row in rows
        ]


class JsonJobStore:
    """Atomic local JSON fallback store mirroring the PostgreSQL schema."""

    backend_name = "json"

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def ensure_schema(self) -> None:
        """Ensure parent directory and JSON file exist."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self._write_raw([])

    def _read_raw(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        text = self.path.read_text(encoding="utf-8").strip()
        if not text:
            return []
        data = json.loads(text)
        return data if isinstance(data, list) else []

    def _write_raw(self, records: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(records, handle, indent=2, default=str)
            os.replace(tmp_name, self.path)
        except Exception:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
            raise

    def upsert_jobs(self, jobs: list[JobRecord], now: datetime | None = None) -> tuple[int, int]:
        """Upsert deduplicated jobs into local JSON file."""
        from app.dedupe import canonical_job_key, canonicalize_url, normalize_location_key

        deduped = _deduplicate_by_url(jobs)
        if not deduped:
            return 0, 0
        ts = now or utc_now()
        raw_records = self._read_raw()
        by_url: dict[str, int] = {}
        by_canonical: dict[tuple[str, ...], int] = {}
        for idx, item in enumerate(raw_records):
            raw_url = str(item.get("url") or "")
            canon_url = canonicalize_url(raw_url) or raw_url
            if canon_url:
                by_url[canon_url] = idx
            item_key = canonical_job_key(JobRecord.model_validate(item))
            if item_key[0] == "ctl":
                by_canonical[item_key] = idx

        next_id = max((int(item.get("id") or 0) for item in raw_records), default=0) + 1

        inserted = 0
        updated = 0
        for job in deduped:
            canon_url = canonicalize_url(job.url) or job.url
            c_key = canonical_job_key(job)
            match_idx = by_url.get(canon_url)
            if match_idx is None and c_key[0] == "ctl":
                match_idx = by_canonical.get(c_key)

            if match_idx is not None:
                existing = raw_records[match_idx]
                first_seen = existing.get("first_seen_at") or ts.isoformat()
                posted = job.posted_at.isoformat() if job.posted_at else existing.get("posted_at")
                description = (
                    job.description
                    if job.description.strip()
                    else str(existing.get("description") or "")
                )
                location = (
                    job.location
                    if normalize_location_key(job.location)
                    else str(existing.get("location") or "Unspecified")
                )
                existing.update(
                    {
                        "title": job.title,
                        "company": job.company,
                        "company_type": job.company_type,
                        "location": location,
                        "remote": job.remote,
                        "description": description,
                        "url": canon_url or job.url,
                        "source": job.source,
                        "posted_at": posted,
                        "first_seen_at": first_seen,
                        "last_seen_at": ts.isoformat(),
                        "is_active": True,
                    }
                )
                if canon_url:
                    by_url[canon_url] = match_idx
                if c_key[0] == "ctl":
                    by_canonical[c_key] = match_idx
                updated += 1
            else:
                payload = job.model_dump(mode="json")
                payload["id"] = next_id
                if canon_url:
                    payload["url"] = canon_url
                payload["first_seen_at"] = ts.isoformat()
                payload["last_seen_at"] = ts.isoformat()
                payload["is_active"] = True
                next_id += 1
                raw_records.append(payload)
                new_idx = len(raw_records) - 1
                if canon_url:
                    by_url[canon_url] = new_idx
                if c_key[0] == "ctl":
                    by_canonical[c_key] = new_idx
                inserted += 1

        self._write_raw(raw_records)
        return inserted, updated

    def mark_missing_inactive(
        self,
        company: str,
        source: str,
        active_urls: set[str],
        now: datetime | None = None,
    ) -> int:
        """Mark active jobs for (company, source) absent from active_urls inactive."""
        _ = now
        raw_records = self._read_raw()
        deactivated = 0
        for item in raw_records:
            if (
                item.get("company") == company
                and item.get("source") == source
                and item.get("is_active") is True
                and item.get("url") not in active_urls
            ):
                item["is_active"] = False
                deactivated += 1
        if deactivated > 0:
            self._write_raw(raw_records)
        return deactivated

    def list_jobs(self, active_only: bool = True, limit: int | None = None) -> list[JobRecord]:
        """Return stored jobs from JSON file."""
        records = [JobRecord.model_validate(item) for item in self._read_raw()]
        if active_only:
            records = [job for job in records if job.is_active]
        records.sort(key=lambda job: job.id or 0, reverse=True)
        return records[:limit] if limit is not None else records

    def get_job(self, job_id: int) -> JobRecord | None:
        """Return a single job by ID from JSON file."""
        for item in self._read_raw():
            if item.get("id") == job_id:
                return JobRecord.model_validate(item)
        return None

    def count_active_jobs(self) -> int:
        """Return count of active jobs in JSON store."""
        return sum(1 for item in self._read_raw() if item.get("is_active") is True)


def get_job_store(settings: Settings) -> JobStore:
    """Return PostgreSQL store when reachable, otherwise JSON fallback if enabled."""
    pg_store = PostgresJobStore(
        settings.database_url,
        embedding_dim=settings.embedding_dim,
    )
    try:
        pg_store.ensure_schema()
        return pg_store
    except Exception:
        if not settings.use_json_fallback:
            raise
        json_store = JsonJobStore(settings.jobs_json_path)
        json_store.ensure_schema()
        return json_store
