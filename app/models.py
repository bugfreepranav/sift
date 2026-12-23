"""Pydantic v2 domain models for Sift job collection and storage."""

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

SourceName = Literal["greenhouse", "lever", "ashby"]
CompanyType = Literal["startup", "large"]


def utc_now() -> datetime:
    """Return current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


class CompanyConfig(BaseModel):
    """Configuration entry for a single company job board."""

    slug: str
    name: str
    source: SourceName
    company_type: CompanyType


class JobRecord(BaseModel):
    """Normalized job posting stored in PostgreSQL or JSON fallback."""

    id: int | None = None
    title: str
    company: str
    company_type: CompanyType
    location: str = "Unspecified"
    remote: bool = False
    description: str = ""
    url: str
    source: SourceName
    department: str | None = Field(default=None, exclude=True)
    external_id: str | None = Field(default=None, exclude=True)
    posted_at: datetime | None = None
    first_seen_at: datetime = Field(default_factory=utc_now)
    last_seen_at: datetime = Field(default_factory=utc_now)
    is_active: bool = True


class FetchResult(BaseModel):
    """Outcome of fetching and parsing one company job board."""

    company: CompanyConfig
    jobs: list[JobRecord] = Field(default_factory=list)
    succeeded: bool
    error: str | None = None


class IngestSummary(BaseModel):
    """Aggregate statistics from an ingestion run."""

    companies_attempted: int = 0
    companies_succeeded: int = 0
    companies_failed: int = 0
    raw_fetched: int = 0
    tech_kept: int = 0
    filtered_out: int = 0
    inserted: int = 0
    updated: int = 0
    deactivated: int = 0
    active_total: int = 0
    storage_backend: str = "json"
    errors: list[str] = Field(default_factory=list)


class SearchFilters(BaseModel):
    """Structured filters applied alongside hybrid search."""

    remote: bool | None = None
    company_type: CompanyType | None = None
    source: SourceName | None = None
    location: str | None = None
    company: str | None = None


class SearchResult(BaseModel):
    """Ranked search match with RRF fusion metadata."""

    job: JobRecord
    score: float
    fts_rank: int | None = None
    vec_rank: int | None = None
    personalized_score: float | None = None

