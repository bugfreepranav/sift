"""Tests for ATS board parsers, HTML cleaning, retries, and remote detection."""

import json
from pathlib import Path

import httpx
import pytest

from app.fetchers import (
    fetch_greenhouse_jobs,
    parse_ashby_jobs,
    parse_greenhouse_jobs,
    parse_lever_jobs,
)
from app.fetchers.base import clean_html, detect_remote, parse_datetime
from app.models import CompanyConfig

FIXTURES = Path(__file__).parent / "fixtures"


def test_clean_html_unescapes_and_strips_tags() -> None:
    raw = "&lt;div&gt;&lt;p&gt;Hello&amp;nbsp;&lt;strong&gt;World&lt;/strong&gt;&lt;/p&gt;&lt;/div&gt;"
    assert clean_html(raw) == "Hello World"
    assert clean_html(None) == ""


def test_parse_datetime_handles_iso_and_epoch_ms() -> None:
    iso = parse_datetime("2026-11-10T16:33:17.148Z")
    assert iso is not None
    assert iso.year == 2026 and iso.tzinfo is not None

    ms = parse_datetime(1793964871006)
    assert ms is not None
    assert ms.tzinfo is not None


def test_detect_remote_avoids_negative_false_positive() -> None:
    assert detect_remote("Remote - India") is True
    assert detect_remote("Bengaluru", workplace_type="remote") is True
    assert detect_remote("San Francisco", explicit_flag=True) is True
    assert detect_remote("Not remote, onsite only") is False


def test_parse_greenhouse_sample() -> None:
    payload = json.loads((FIXTURES / "greenhouse_sample.json").read_text(encoding="utf-8"))
    company = CompanyConfig(
        slug="druva",
        name="Druva",
        source="greenhouse",
        company_type="startup",
    )
    jobs = parse_greenhouse_jobs(payload, company)
    assert len(jobs) == 8
    assert all(job.source == "greenhouse" for job in jobs)
    assert all(job.company == "Druva" for job in jobs)
    assert any(job.remote for job in jobs)
    assert all("<p>" not in job.description and "&lt;" not in job.description for job in jobs)


def test_parse_lever_sample() -> None:
    payload = json.loads((FIXTURES / "lever_sample.json").read_text(encoding="utf-8"))
    company = CompanyConfig(
        slug="fampay",
        name="FamPay",
        source="lever",
        company_type="startup",
    )
    jobs = parse_lever_jobs(payload, company)
    assert len(jobs) == 8
    assert all(job.source == "lever" for job in jobs)
    assert all(job.location == "Bengaluru" for job in jobs)
    assert all(job.posted_at is not None for job in jobs)


def test_parse_ashby_sample_and_skips_unlisted() -> None:
    payload = json.loads((FIXTURES / "ashby_sample.json").read_text(encoding="utf-8"))
    payload["jobs"][0]["isListed"] = False
    company = CompanyConfig(
        slug="sarvam",
        name="Sarvam AI",
        source="ashby",
        company_type="startup",
    )
    jobs = parse_ashby_jobs(payload, company)
    assert len(jobs) == 7
    assert all(job.source == "ashby" for job in jobs)
    assert any("Bengaluru" in job.location for job in jobs)


def test_fetch_retries_on_transient_500_then_succeeds() -> None:
    calls = 0
    sample = json.loads((FIXTURES / "greenhouse_sample.json").read_text(encoding="utf-8"))

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls < 2:
            return httpx.Response(500, json={"error": "temporary"})
        return httpx.Response(200, json=sample)

    company = CompanyConfig(slug="druva", name="Druva", source="greenhouse", company_type="startup")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = fetch_greenhouse_jobs(client, company, max_retries=3, delay_seconds=0.0)

    assert result.succeeded is True
    assert calls == 2
    assert len(result.jobs) == 8


def test_fetch_does_not_retry_404() -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(404, json={"error": "not found"})

    company = CompanyConfig(slug="missing", name="Missing", source="greenhouse", company_type="startup")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = fetch_greenhouse_jobs(client, company, max_retries=3, delay_seconds=0.0)

    assert result.succeeded is False
    assert calls == 1
    assert result.error is not None
