"""Greenhouse public job board fetcher and parser."""

from typing import Any

import httpx

from app.dedupe import canonicalize_url
from app.fetchers.base import (
    clean_html,
    detect_remote,
    fetch_json_with_retry,
    normalize_whitespace,
    parse_datetime,
)
from app.models import CompanyConfig, FetchResult, JobRecord

GREENHOUSE_URL_TEMPLATE = "https://boards-api.greenhouse.io/v1/boards/{company}/jobs?content=true"


def _extract_location(raw: dict[str, Any]) -> str:
    """Extract location string from Greenhouse job payload."""
    loc = raw.get("location")
    if isinstance(loc, dict):
        name = normalize_whitespace(loc.get("name"))
        if name:
            return name
    elif isinstance(loc, str) and loc.strip():
        return normalize_whitespace(loc)

    offices = raw.get("offices") or []
    office_names = [
        normalize_whitespace(o.get("name"))
        for o in offices
        if isinstance(o, dict) and o.get("name")
    ]
    return ", ".join(office_names) if office_names else "Unspecified"


def _extract_department(raw: dict[str, Any]) -> str | None:
    """Extract comma-separated department names from Greenhouse payload."""
    departments = raw.get("departments") or []
    names = [
        normalize_whitespace(d.get("name"))
        for d in departments
        if isinstance(d, dict) and d.get("name")
    ]
    return ", ".join(names) if names else None


def parse_greenhouse_jobs(payload: dict[str, Any], company: CompanyConfig) -> list[JobRecord]:
    """Normalize a Greenhouse board API response into JobRecord objects."""
    raw_jobs = payload.get("jobs") or []
    records: list[JobRecord] = []

    for raw in raw_jobs:
        if not isinstance(raw, dict):
            continue
        title = normalize_whitespace(raw.get("title"))
        raw_url = normalize_whitespace(raw.get("absolute_url"))
        if not title or not raw_url:
            continue

        url = canonicalize_url(raw_url) or raw_url
        raw_id = raw.get("id")
        external_id = normalize_whitespace(str(raw_id)) or None if raw_id is not None else None
        location = _extract_location(raw)
        description = clean_html(raw.get("content"))
        posted_at = parse_datetime(raw.get("first_published") or raw.get("updated_at"))
        remote = detect_remote(location, title)

        records.append(
            JobRecord(
                title=title,
                company=company.name,
                company_type=company.company_type,
                location=location,
                remote=remote,
                description=description,
                url=url,
                source="greenhouse",
                department=_extract_department(raw),
                external_id=external_id,
                posted_at=posted_at,
            )
        )
    return records


def fetch_greenhouse_jobs(
    client: httpx.Client,
    company: CompanyConfig,
    max_retries: int = 3,
    delay_seconds: float = 0.5,
) -> FetchResult:
    """Fetch and normalize all jobs for a Greenhouse company board."""
    url = GREENHOUSE_URL_TEMPLATE.format(company=company.slug)
    try:
        payload = fetch_json_with_retry(
            client,
            url,
            max_retries=max_retries,
            delay_seconds=delay_seconds,
        )
        if not isinstance(payload, dict):
            return FetchResult(
                company=company,
                succeeded=False,
                error="Unexpected Greenhouse response shape",
            )
        return FetchResult(
            company=company,
            jobs=parse_greenhouse_jobs(payload, company),
            succeeded=True,
        )
    except Exception as exc:
        return FetchResult(company=company, succeeded=False, error=str(exc))
