"""Lever public job board fetcher and parser."""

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

LEVER_URL_TEMPLATE = "https://api.lever.co/v0/postings/{company}?mode=json"


def _extract_location(raw: dict[str, Any]) -> str:
    """Extract location string from Lever categories or country fields."""
    categories = raw.get("categories") or {}
    if isinstance(categories, dict):
        loc = normalize_whitespace(categories.get("location"))
        if loc:
            return loc
        all_locs = [
            normalize_whitespace(item)
            for item in (categories.get("allLocations") or [])
            if isinstance(item, str) and item.strip()
        ]
        if all_locs:
            return ", ".join(all_locs)

    country = normalize_whitespace(raw.get("country"))
    return country if country else "Unspecified"


def _extract_description(raw: dict[str, Any]) -> str:
    """Combine Lever description, requirement lists, and additional notes."""
    parts: list[str] = []
    main_text = clean_html(
        raw.get("description") or raw.get("descriptionBody") or raw.get("opening")
    )
    if main_text:
        parts.append(main_text)

    for section in raw.get("lists") or []:
        if not isinstance(section, dict):
            continue
        heading = normalize_whitespace(section.get("text"))
        body = clean_html(section.get("content"))
        if heading and body:
            parts.append(f"{heading} {body}")
        elif body:
            parts.append(body)

    additional = clean_html(raw.get("additional"))
    if additional:
        parts.append(additional)
    return " ".join(parts).strip()


def _extract_department(raw: dict[str, Any]) -> str | None:
    """Extract department or team string from Lever categories."""
    categories = raw.get("categories") or {}
    if not isinstance(categories, dict):
        return None
    parts = [
        normalize_whitespace(categories.get(key))
        for key in ("department", "team")
        if categories.get(key)
    ]
    return ", ".join(dict.fromkeys(parts)) if parts else None


def parse_lever_jobs(payload: list[dict[str, Any]], company: CompanyConfig) -> list[JobRecord]:
    """Normalize a Lever postings API response into JobRecord objects."""
    records: list[JobRecord] = []
    for raw in payload:
        if not isinstance(raw, dict):
            continue
        title = normalize_whitespace(raw.get("text"))
        raw_url = normalize_whitespace(raw.get("hostedUrl") or raw.get("applyUrl"))
        if not title or not raw_url:
            continue

        url = canonicalize_url(raw_url) or raw_url
        raw_id = raw.get("id")
        external_id = normalize_whitespace(str(raw_id)) or None if raw_id is not None else None
        location = _extract_location(raw)
        remote = detect_remote(
            location,
            title,
            workplace_type=raw.get("workplaceType"),
        )
        records.append(
            JobRecord(
                title=title,
                company=company.name,
                company_type=company.company_type,
                location=location,
                remote=remote,
                description=_extract_description(raw),
                url=url,
                source="lever",
                department=_extract_department(raw),
                external_id=external_id,
                posted_at=parse_datetime(raw.get("createdAt")),
            )
        )
    return records


def fetch_lever_jobs(
    client: httpx.Client,
    company: CompanyConfig,
    max_retries: int = 3,
    delay_seconds: float = 0.5,
) -> FetchResult:
    """Fetch and normalize all postings for a Lever company board."""
    url = LEVER_URL_TEMPLATE.format(company=company.slug)
    try:
        payload = fetch_json_with_retry(
            client,
            url,
            max_retries=max_retries,
            delay_seconds=delay_seconds,
        )
        if not isinstance(payload, list):
            return FetchResult(
                company=company,
                succeeded=False,
                error="Unexpected Lever response shape",
            )
        return FetchResult(
            company=company,
            jobs=parse_lever_jobs(payload, company),
            succeeded=True,
        )
    except Exception as exc:
        return FetchResult(company=company, succeeded=False, error=str(exc))
