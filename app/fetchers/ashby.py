"""Ashby public job board fetcher and parser."""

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

ASHBY_URL_TEMPLATE = "https://api.ashbyhq.com/posting-api/job-board/{company}"


def _extract_location(raw: dict[str, Any]) -> str:
    """Extract primary and secondary locations from Ashby job payload."""
    locations: list[str] = []
    primary = normalize_whitespace(raw.get("location"))
    if primary:
        locations.append(primary)

    for secondary in raw.get("secondaryLocations") or []:
        if isinstance(secondary, str):
            text = normalize_whitespace(secondary)
        elif isinstance(secondary, dict):
            text = normalize_whitespace(secondary.get("location"))
        else:
            text = ""
        if text and text not in locations:
            locations.append(text)

    return ", ".join(locations) if locations else "Unspecified"


def _extract_department(raw: dict[str, Any]) -> str | None:
    """Extract department and team metadata from Ashby payload."""
    parts = [
        normalize_whitespace(raw.get(key))
        for key in ("department", "team")
        if isinstance(raw.get(key), str) and raw.get(key).strip()
    ]
    return ", ".join(dict.fromkeys(parts)) if parts else None


def parse_ashby_jobs(payload: dict[str, Any], company: CompanyConfig) -> list[JobRecord]:
    """Normalize an Ashby job-board API response into JobRecord objects."""
    raw_jobs = payload.get("jobs") or []
    records: list[JobRecord] = []

    for raw in raw_jobs:
        if not isinstance(raw, dict):
            continue
        if raw.get("isListed") is False:
            continue

        title = normalize_whitespace(raw.get("title"))
        raw_url = normalize_whitespace(raw.get("jobUrl") or raw.get("applyUrl"))
        if not title or not raw_url:
            continue

        url = canonicalize_url(raw_url) or raw_url
        raw_id = raw.get("id")
        external_id = normalize_whitespace(str(raw_id)) or None if raw_id is not None else None
        location = _extract_location(raw)
        plain = normalize_whitespace(raw.get("descriptionPlain"))
        description = plain if plain else clean_html(raw.get("descriptionHtml"))
        remote = detect_remote(
            location,
            title,
            explicit_flag=raw.get("isRemote"),
            workplace_type=raw.get("workplaceType"),
        )

        records.append(
            JobRecord(
                title=title,
                company=company.name,
                company_type=company.company_type,
                location=location,
                remote=remote,
                description=description,
                url=url,
                source="ashby",
                department=_extract_department(raw),
                external_id=external_id,
                posted_at=parse_datetime(raw.get("publishedAt")),
            )
        )
    return records


def fetch_ashby_jobs(
    client: httpx.Client,
    company: CompanyConfig,
    max_retries: int = 3,
    delay_seconds: float = 0.5,
) -> FetchResult:
    """Fetch and normalize all jobs for an Ashby company board."""
    url = ASHBY_URL_TEMPLATE.format(company=company.slug)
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
                error="Unexpected Ashby response shape",
            )
        return FetchResult(
            company=company,
            jobs=parse_ashby_jobs(payload, company),
            succeeded=True,
        )
    except Exception as exc:
        return FetchResult(company=company, succeeded=False, error=str(exc))
