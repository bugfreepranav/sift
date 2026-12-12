"""Tests for end-to-end ingestion, deduplication, failure isolation, and inactive marking."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

from app.config import Settings
from app.db import JsonJobStore
from app.ingest import run_ingest
from app.models import CompanyConfig, JobRecord

FIXTURES = Path(__file__).parent / "fixtures"


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        use_json_fallback=True,
        jobs_json_path=tmp_path / "jobs.json",
        fetch_delay_seconds=0.0,
        fetch_max_retries=2,
        fetch_timeout_seconds=5.0,
    )


def test_ingest_normalizes_deduplicates_and_upserts(tmp_path: Path) -> None:
    gh_data = json.loads((FIXTURES / "greenhouse_sample.json").read_text(encoding="utf-8"))
    # Duplicate one tech job URL inside the same Greenhouse payload.
    gh_data["jobs"].append(dict(gh_data["jobs"][-1]))
    lv_data = json.loads((FIXTURES / "lever_sample.json").read_text(encoding="utf-8"))
    ab_data = json.loads((FIXTURES / "ashby_sample.json").read_text(encoding="utf-8"))

    companies = [
        CompanyConfig(slug="druva", name="Druva", source="greenhouse", company_type="startup"),
        CompanyConfig(slug="fampay", name="FamPay", source="lever", company_type="startup"),
        CompanyConfig(slug="sarvam", name="Sarvam AI", source="ashby", company_type="startup"),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if "greenhouse" in host:
            return httpx.Response(200, json=gh_data)
        if "lever" in host:
            return httpx.Response(200, json=lv_data)
        return httpx.Response(200, json=ab_data)

    store = JsonJobStore(tmp_path / "jobs.json")
    cfg = _make_settings(tmp_path)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first_run = run_ingest(companies=companies, store=store, settings=cfg, client=client)
        second_run = run_ingest(companies=companies, store=store, settings=cfg, client=client)

    assert first_run.companies_succeeded == 3
    assert first_run.companies_failed == 0
    assert first_run.inserted == first_run.active_total
    assert second_run.inserted == 0
    assert second_run.updated == first_run.active_total
    assert second_run.active_total == first_run.active_total

    jobs = store.list_jobs(active_only=True)
    assert len({job.url for job in jobs}) == len(jobs)


def test_marks_missing_inactive_only_when_company_fetch_succeeds(tmp_path: Path) -> None:
    lv_data = json.loads((FIXTURES / "lever_sample.json").read_text(encoding="utf-8"))
    ab_data = json.loads((FIXTURES / "ashby_sample.json").read_text(encoding="utf-8"))

    companies = [
        CompanyConfig(slug="fampay", name="FamPay", source="lever", company_type="startup"),
        CompanyConfig(slug="sarvam", name="Sarvam AI", source="ashby", company_type="startup"),
    ]

    fail_lever = False

    def handler(request: httpx.Request) -> httpx.Response:
        if "lever" in request.url.host:
            if fail_lever:
                return httpx.Response(500, json={"error": "board down"})
            return httpx.Response(200, json=lv_data)
        return httpx.Response(200, json=ab_data)

    store = JsonJobStore(tmp_path / "jobs.json")
    cfg = _make_settings(tmp_path)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        run1 = run_ingest(companies=companies, store=store, settings=cfg, client=client)
        assert run1.companies_succeeded == 2
        fampay_initial = [j for j in store.list_jobs() if j.company == "FamPay"]
        sarvam_initial = [j for j in store.list_jobs() if j.company == "Sarvam AI"]

        # Turn 2: Lever fails (500), Ashby succeeds with 1 tech job removed.
        fail_lever = True
        ab_data["jobs"] = [
            job for job in ab_data["jobs"] if "Software Development Engineer 2, API" not in job["title"]
        ]
        run2 = run_ingest(companies=companies, store=store, settings=cfg, client=client)

    assert run2.companies_failed == 1
    assert run2.companies_succeeded == 1
    assert run2.deactivated == 1

    # Failing company jobs must remain active.
    fampay_after = [j for j in store.list_jobs(active_only=True) if j.company == "FamPay"]
    assert len(fampay_after) == len(fampay_initial)

    # Succeeded company missing job must become inactive.
    sarvam_active = [j for j in store.list_jobs(active_only=True) if j.company == "Sarvam AI"]
    sarvam_all = [j for j in store.list_jobs(active_only=False) if j.company == "Sarvam AI"]
    assert len(sarvam_active) == len(sarvam_initial) - 1
    assert any(not j.is_active and "API" in j.title for j in sarvam_all)


def test_upsert_preserves_first_seen_and_reactivates(tmp_path: Path) -> None:
    store = JsonJobStore(tmp_path / "jobs.json")
    store.ensure_schema()

    t1 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    t2 = t1 + timedelta(days=1)
    job = JobRecord(
        title="Backend Engineer",
        company="TestCo",
        company_type="startup",
        location="Bengaluru",
        remote=False,
        description="Build APIs",
        url="https://example.com/jobs/1",
        source="greenhouse",
    )

    ins, upd = store.upsert_jobs([job], now=t1)
    assert (ins, upd) == (1, 0)
    assert store.mark_missing_inactive("TestCo", "greenhouse", set(), now=t1) == 1
    assert store.count_active_jobs() == 0

    ins2, upd2 = store.upsert_jobs([job], now=t2)
    assert (ins2, upd2) == (0, 1)
    stored = store.get_job(1)
    assert stored is not None
    assert stored.is_active is True
    assert stored.first_seen_at == t1
    assert stored.last_seen_at == t2
