"""Unit and integration tests for ATS job deduplication."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

from app.config import Settings
from app.db import JsonJobStore
from app.dedupe import (
    canonical_job_key,
    canonicalize_url,
    deduplicate_jobs,
    normalize_key_text,
    normalize_location_key,
)
from app.fetchers import parse_ashby_jobs, parse_greenhouse_jobs, parse_lever_jobs
from app.ingest import run_ingest
from app.models import CompanyConfig, JobRecord


def _make_job(
    *,
    title: str = "Backend Engineer",
    company: str = "Sarvam AI",
    company_type: str = "startup",
    location: str = "Bengaluru",
    remote: bool = False,
    description: str = "Build Python microservices and PostgreSQL pipelines.",
    url: str = "https://jobs.ashbyhq.com/sarvam/job-1",
    source: str = "ashby",
    department: str | None = None,
    external_id: str | None = None,
    posted_at: datetime | None = None,
    last_seen_at: datetime | None = None,
    is_active: bool = True,
) -> JobRecord:
    kwargs: dict[str, object] = {
        "title": title,
        "company": company,
        "company_type": company_type,
        "location": location,
        "remote": remote,
        "description": description,
        "url": url,
        "source": source,
        "department": department,
        "external_id": external_id,
        "posted_at": posted_at,
        "is_active": is_active,
    }
    if last_seen_at is not None:
        kwargs["last_seen_at"] = last_seen_at
    return JobRecord(**kwargs)  # type: ignore[arg-type]


def test_deduplicate_exact_duplicates() -> None:
    job1 = _make_job(posted_at=datetime(2026, 12, 1, tzinfo=timezone.utc))
    job2 = _make_job(posted_at=datetime(2026, 12, 1, tzinfo=timezone.utc))

    result = deduplicate_jobs([job1, job2])
    assert len(result) == 1
    assert result[0].title == "Backend Engineer"
    assert result[0].url == "https://jobs.ashbyhq.com/sarvam/job-1"


def test_deduplicate_near_duplicates_whitespace_case_and_punctuation() -> None:
    t1 = datetime(2026, 12, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 12, 5, tzinfo=timezone.utc)

    noisy_older = _make_job(
        company="  sarvam   ai ",
        title="senior  backend engineer: python / fastapi!",
        location="Bengaluru / Karnataka, India",
        description="",
        url="https://jobs.ashbyhq.com/sarvam/old-id",
        external_id="old-id",
        posted_at=t1,
    )
    clean_newer = _make_job(
        company="Sarvam AI",
        title="Senior Backend Engineer — Python (FastAPI)",
        location="bengaluru, karnataka india",
        description="Own distributed inference APIs in Python and FastAPI.",
        url="https://jobs.ashbyhq.com/sarvam/new-id",
        external_id="new-id",
        posted_at=t2,
    )

    result = deduplicate_jobs([noisy_older, clean_newer])
    assert len(result) == 1
    assert result[0].company == "Sarvam AI"
    assert result[0].description == "Own distributed inference APIs in Python and FastAPI."
    assert result[0].posted_at == t2
    assert canonical_job_key(noisy_older) == canonical_job_key(clean_newer)


def test_deduplicate_keeps_most_complete_and_newest_regardless_of_order() -> None:
    t1 = datetime(2026, 12, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 12, 10, tzinfo=timezone.utc)

    complete_newer = _make_job(
        description="Full backend Python role description with Kubernetes and Postgres.",
        location="Bengaluru",
        url="https://jobs.lever.co/fampay/abc-1",
        source="lever",
        posted_at=t2,
    )
    incomplete_stub = _make_job(
        description="",
        location="Unspecified",
        url="https://jobs.lever.co/fampay/abc-1?utm_source=linkedin",
        source="lever",
        posted_at=None,
    )

    # Complete/newest must win even when appearing BEFORE the incomplete stub.
    first_result = deduplicate_jobs([complete_newer, incomplete_stub])
    second_result = deduplicate_jobs([incomplete_stub, complete_newer])
    assert len(first_result) == 1
    assert len(second_result) == 1
    assert first_result[0].description == complete_newer.description
    assert first_result[0].location == "Bengaluru"
    assert first_result[0].posted_at == t2
    assert second_result[0].description == complete_newer.description

    # Equal completeness: newer posted_at beats older posted_at even if older appears second.
    older_rich = _make_job(
        description="Older posting with slightly more verbose marketing text here.",
        posted_at=t1,
        url="https://example.com/1?utm_source=a",
    )
    newer_concise = _make_job(
        description="Updated concise posting.",
        posted_at=t2,
        url="https://example.com/1?utm_source=b",
    )
    by_recency = deduplicate_jobs([newer_concise, older_rich])
    assert len(by_recency) == 1
    assert by_recency[0].posted_at == t2
    assert by_recency[0].description == "Updated concise posting."

    # Partial records sharing canonical key merge missing fields cleanly.
    only_location = _make_job(
        description="",
        location="Bengaluru",
        posted_at=t2,
        url="https://example.com/2",
    )
    only_description = _make_job(
        description="Detailed architecture and ownership expectations.",
        location="Unspecified",
        posted_at=None,
        url="https://example.com/2?ref=board",
    )
    merged = deduplicate_jobs([only_description, only_location])
    assert len(merged) == 1
    assert merged[0].location == "Bengaluru"
    assert merged[0].posted_at == t2
    assert merged[0].description == "Detailed architecture and ownership expectations."


def test_same_title_different_company_or_location_kept_separate() -> None:
    acme_blr = _make_job(
        company="Acme AI",
        title="Senior Software Engineer",
        location="Bengaluru",
        url="https://boards.greenhouse.io/acme/jobs/101",
        source="greenhouse",
        external_id="101",
    )
    beta_blr = _make_job(
        company="Beta Cloud",
        title="Senior Software Engineer",
        location="Bengaluru",
        url="https://boards.greenhouse.io/beta/jobs/101",
        source="greenhouse",
        external_id="101",
    )
    acme_hyd = _make_job(
        company="Acme AI",
        title="Senior Software Engineer",
        location="Hyderabad",
        url="https://boards.greenhouse.io/acme/jobs/102",
        source="greenhouse",
        external_id="102",
    )

    result = deduplicate_jobs([acme_blr, beta_blr, acme_hyd])
    assert len(result) == 3
    assert {(j.company, j.location) for j in result} == {
        ("Acme AI", "Bengaluru"),
        ("Beta Cloud", "Bengaluru"),
        ("Acme AI", "Hyderabad"),
    }


def test_canonicalize_url_strips_tracking_params_and_preserves_identity_params() -> None:
    gh_a = "HTTPS://www.Druva.com:443/careers/jobs/7727374002/?utm_source=linkedin&gh_jid=7727374002&gh_src=abc#apply"
    gh_b = "https://www.druva.com/careers/jobs/7727374002?gh_jid=7727374002&fbclid=xyz123&ref=careers"
    assert canonicalize_url(gh_a) == "https://www.druva.com/careers/jobs/7727374002?gh_jid=7727374002"
    assert canonicalize_url(gh_a) == canonicalize_url(gh_b)

    lever_a = "https://jobs.lever.co/fampay/811d4537/?lever-source=web&lever-origin=applied&utm_campaign=hiring"
    lever_b = "https://jobs.lever.co/fampay/811d4537"
    assert canonicalize_url(lever_a) == lever_b
    assert canonicalize_url("  ") == ""
    assert canonicalize_url(None) == ""

    # Meaningful non-tracking query parameters are kept and order-normalized.
    embed_1 = "https://boards.greenhouse.io/embed/job_app?token=999&for=druva&utm_medium=social"
    embed_2 = "https://boards.greenhouse.io/embed/job_app?for=druva&token=999"
    assert canonicalize_url(embed_1) == canonicalize_url(embed_2)
    assert "token=999" in canonicalize_url(embed_1)
    assert canonicalize_url(embed_1) != canonicalize_url(
        "https://boards.greenhouse.io/embed/job_app?for=druva&token=888"
    )


def test_deduplicate_url_tracking_variants_and_external_id_match() -> None:
    # Different titles/locations still collapse if canonical URL differs only by tracking params.
    tracking_1 = _make_job(
        title="Backend Platform Engineer",
        location="Bengaluru",
        description="",
        url="https://jobs.lever.co/fampay/abc-1/?lever-source=linkedin&utm_source=feed",
        source="lever",
    )
    tracking_2 = _make_job(
        title="Backend Platform Engineer (Core)",
        location="Bengaluru, IN",
        description="Build payment rails and distributed services.",
        url="https://jobs.lever.co/fampay/abc-1?ref=jobs#top",
        source="lever",
    )
    deduped = deduplicate_jobs([tracking_1, tracking_2])
    assert len(deduped) == 1
    assert deduped[0].url == "https://jobs.lever.co/fampay/abc-1"
    assert deduped[0].description == "Build payment rails and distributed services."

    # Same external_id from same company+source merges custom embed URL with direct board URL.
    board_stub = _make_job(
        company="Druva",
        title="Staff Software Engineer",
        location="Unspecified",
        description="",
        url="https://boards.greenhouse.io/druva/jobs/7727374002",
        source="greenhouse",
        external_id="7727374002",
    )
    custom_embed = _make_job(
        company="Druva",
        title="Staff Software Engineer",
        location="Pune, India",
        description="Distributed storage architecture.",
        url="https://www.druva.com/careers/jobs/7727374002?gh_jid=7727374002&utm_source=x",
        source="greenhouse",
        external_id="7727374002",
    )
    ext_merged = deduplicate_jobs([board_stub, custom_embed])
    assert len(ext_merged) == 1
    assert ext_merged[0].location == "Pune, India"
    assert ext_merged[0].url == "https://www.druva.com/careers/jobs/7727374002?gh_jid=7727374002"


def test_deduplicate_empty_and_missing_fields() -> None:
    assert deduplicate_jobs([]) == []
    assert normalize_key_text(None) == ""
    assert normalize_key_text("   ---   ") == ""
    assert normalize_location_key("Unspecified") == ""
    assert normalize_location_key("   ") == ""

    # Distinct postings missing title must NOT collapse based on empty title + company + location.
    empty_title_1 = _make_job(title="", company="Acme", location="Bengaluru", url="https://a.com/1")
    empty_title_2 = _make_job(title="  ", company="Acme", location="Bengaluru", url="https://a.com/2")
    assert len(deduplicate_jobs([empty_title_1, empty_title_2])) == 2

    # Distinct postings missing company must NOT collapse based on empty company + title.
    empty_co_1 = _make_job(title="SWE", company="", location="Remote", url="https://a.com/1")
    empty_co_2 = _make_job(title="SWE", company="", location="Remote", url="https://b.com/2")
    assert len(deduplicate_jobs([empty_co_1, empty_co_2])) == 2

    # Totally empty records with no URL/external_id/company/title stay separate cleanly without error.
    blank_1 = _make_job(title="", company="", location="", description="", url="", external_id=None)
    blank_2 = _make_job(title="", company="", location="", description="", url="", external_id=None)
    assert len(deduplicate_jobs([blank_1, blank_2])) == 2

    # Valid company+title with both missing/'Unspecified' location collapse together cleanly.
    no_loc_1 = _make_job(
        company="Acme",
        title="Data Engineer",
        location="",
        description="",
        url="https://acme.com/jobs/1",
    )
    no_loc_2 = _make_job(
        company="Acme",
        title="Data Engineer",
        location="Unspecified",
        description="Build ETL pipelines in Python and Spark.",
        url="https://acme.com/jobs/2",
    )
    collapsed = deduplicate_jobs([no_loc_1, no_loc_2])
    assert len(collapsed) == 1
    assert collapsed[0].description == "Build ETL pipelines in Python and Spark."


def test_fetchers_extract_external_id_and_canonicalize_urls() -> None:
    gh = parse_greenhouse_jobs(
        {
            "jobs": [
                {
                    "id": 12345,
                    "title": "Backend Engineer",
                    "absolute_url": "https://boards.greenhouse.io/acme/jobs/12345/?utm_source=gh&gh_src=xyz",
                    "location": {"name": "Bengaluru"},
                    "content": "<p>Python</p>",
                }
            ]
        },
        CompanyConfig(slug="acme", name="Acme", source="greenhouse", company_type="startup"),
    )
    assert len(gh) == 1
    assert gh[0].external_id == "12345"
    assert gh[0].url == "https://boards.greenhouse.io/acme/jobs/12345"

    lv = parse_lever_jobs(
        [
            {
                "id": "uuid-1",
                "text": "ML Engineer",
                "hostedUrl": "https://jobs.lever.co/acme/uuid-1/?lever-source=web",
                "categories": {"location": "Remote"},
                "description": "<p>PyTorch</p>",
                "createdAt": 1793964871006,
            }
        ],
        CompanyConfig(slug="acme", name="Acme", source="lever", company_type="startup"),
    )
    assert len(lv) == 1
    assert lv[0].external_id == "uuid-1"
    assert lv[0].url == "https://jobs.lever.co/acme/uuid-1"

    ab = parse_ashby_jobs(
        {
            "jobs": [
                {
                    "id": "ash-1",
                    "title": "Security Engineer",
                    "jobUrl": "https://jobs.ashbyhq.com/acme/ash-1/?utm_campaign=fall#role",
                    "location": "Bengaluru",
                    "descriptionPlain": "AppSec",
                    "isListed": True,
                }
            ]
        },
        CompanyConfig(slug="acme", name="Acme", source="ashby", company_type="startup"),
    )
    assert len(ab) == 1
    assert ab[0].external_id == "ash-1"
    assert ab[0].url == "https://jobs.ashbyhq.com/acme/ash-1"


def test_ingest_and_json_store_deduplicate_across_runs_with_tracking_variants(tmp_path: Path) -> None:
    payload_run1 = [
        {
            "id": "job-1",
            "text": "Backend Engineer - Python",
            "hostedUrl": "https://jobs.lever.co/acme/job-1?utm_source=linkedin",
            "categories": {"location": "Bengaluru"},
            "description": "",
            "createdAt": "2026-12-01T10:00:00Z",
        },
        {
            "id": "job-1-dup",
            "text": "backend engineer: python!",
            "hostedUrl": "https://jobs.lever.co/acme/job-1-repost?ref=careers",
            "categories": {"location": "Bengaluru"},
            "description": "<p>FastAPI and Postgres systems.</p>",
            "createdAt": "2026-12-03T10:00:00Z",
        },
    ]
    payload_run2 = [
        {
            "id": "job-1-dup",
            "text": "Backend Engineer - Python",
            "hostedUrl": "https://jobs.lever.co/acme/job-1-repost?utm_source=newsletter",
            "categories": {"location": "Bengaluru"},
            "description": "<p>FastAPI and Postgres systems.</p>",
            "createdAt": "2026-12-03T10:00:00Z",
        }
    ]
    current_payload = payload_run1

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=current_payload)

    store = JsonJobStore(tmp_path / "jobs.json")
    cfg = Settings(
        use_json_fallback=True,
        jobs_json_path=tmp_path / "jobs.json",
        fetch_delay_seconds=0.0,
        fetch_max_retries=1,
    )
    companies = [CompanyConfig(slug="acme", name="Acme", source="lever", company_type="startup")]

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        run1 = run_ingest(companies=companies, store=store, settings=cfg, client=client)
        assert run1.inserted == 1
        assert run1.active_total == 1

        stored1 = store.list_jobs(active_only=True)
        assert len(stored1) == 1
        assert stored1[0].url == "https://jobs.lever.co/acme/job-1-repost"
        assert "FastAPI" in stored1[0].description

        current_payload = payload_run2
        run2 = run_ingest(companies=companies, store=store, settings=cfg, client=client)
        assert run2.inserted == 0
        assert run2.updated == 1
        assert run2.deactivated == 0
        assert run2.active_total == 1

    # Explicit recency tie-breaker via last_seen_at when posted_at and description match.
    t_old = datetime(2026, 12, 1, tzinfo=timezone.utc)
    t_new = t_old + timedelta(days=2)
    old_seen = _make_job(url="https://ex.com/a", last_seen_at=t_old, external_id="same")
    new_seen = _make_job(url="https://ex.com/b", last_seen_at=t_new, external_id="same")
    winner = deduplicate_jobs([new_seen, old_seen])
    assert len(winner) == 1
    assert winner[0].last_seen_at == t_new
