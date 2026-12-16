"""Tests for Stage 3 FastAPI search and job details endpoints."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.api import (
    create_app,
    get_embedder_dep,
    get_feedback_store_dep,
    get_settings_dep,
    get_store_dep,
)
from app.config import Settings
from app.db import JsonJobStore
from app.models import JobRecord
from app.personalization import JsonFeedbackStore
from tests.test_search import StubEmbedder


def _build_test_client(tmp_path: Path) -> TestClient:
    store = JsonJobStore(tmp_path / "jobs.json")
    store.ensure_schema()
    store.upsert_jobs(
        [
            JobRecord(
                title="Senior Python Backend Engineer",
                company="Sarvam AI",
                company_type="startup",
                location="Bengaluru, India",
                remote=False,
                description="FastAPI microservices and Postgres distributed systems.",
                url="https://example.com/1",
                source="ashby",
            ),
            JobRecord(
                title="ML Systems Engineer",
                company="Modal",
                company_type="startup",
                location="Remote",
                remote=True,
                description="PyTorch GPU inference runtime and Kubernetes.",
                url="https://example.com/2",
                source="ashby",
            ),
            JobRecord(
                title="Staff Security Engineer",
                company="GitLab",
                company_type="large",
                location="Remote - India",
                remote=True,
                description="Application security and cloud infrastructure.",
                url="https://example.com/3",
                source="greenhouse",
            ),
        ]
    )

    fb_store = JsonFeedbackStore(tmp_path / "feedback.json")
    fb_store.ensure_schema()

    cfg = Settings(
        use_json_fallback=True,
        jobs_json_path=tmp_path / "jobs.json",
        feedback_json_path=tmp_path / "feedback.json",
        embeddings_npz_path=tmp_path / "embeddings.npz",
    )
    app = create_app()
    app.dependency_overrides[get_store_dep] = lambda: store
    app.dependency_overrides[get_embedder_dep] = lambda: StubEmbedder()
    app.dependency_overrides[get_feedback_store_dep] = lambda: fb_store
    app.dependency_overrides[get_settings_dep] = lambda: cfg
    return TestClient(app)


def test_health_and_job_list(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["active_jobs"] == 3

    listing = client.get("/jobs", params={"remote": "true"})
    assert listing.status_code == 200
    assert listing.json()["total"] == 2
    assert all(item["remote"] is True for item in listing.json()["items"])


def test_search_get_and_post_endpoints(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)

    resp_get = client.get(
        "/jobs/search",
        params={"q": "python backend", "location": "India", "limit": 5},
    )
    assert resp_get.status_code == 200
    data_get = resp_get.json()
    assert data_get["total"] >= 1
    assert data_get["results"][0]["job"]["company"] == "Sarvam AI"

    resp_post = client.post(
        "/jobs/search",
        json={"q": "pytorch inference", "remote": True, "company_type": "startup", "limit": 5},
    )
    assert resp_post.status_code == 200
    data_post = resp_post.json()
    assert data_post["total"] == 1
    assert data_post["results"][0]["job"]["company"] == "Modal"


def test_job_detail_and_not_found(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)

    detail = client.get("/jobs/1")
    assert detail.status_code == 200
    assert detail.json()["id"] == 1
    assert detail.json()["title"] == "Senior Python Backend Engineer"

    missing = client.get("/jobs/999999")
    assert missing.status_code == 404
    assert "not found" in missing.json()["detail"].lower()


def test_search_limit_validation(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    resp = client.get("/jobs/search", params={"q": "python", "limit": 500})
    assert resp.status_code == 422


def test_search_location_india_excludes_indiana_and_us_cities_via_http(tmp_path: Path) -> None:
    store = JsonJobStore(tmp_path / "jobs.json")
    store.ensure_schema()
    store.upsert_jobs(
        [
            JobRecord(
                title="Senior Forward Deployed Engineer (Retail)",
                company="Databricks",
                company_type="large",
                location="Atlanta, Georgia; Indiana; New York City, New York; San Francisco, California",
                remote=False,
                description="Python backend systems.",
                url="https://example.com/indiana",
                source="greenhouse",
            ),
            JobRecord(
                title="Controls Specialist, Security GRC",
                company="Anthropic",
                company_type="startup",
                location="San Francisco, CA | New York City, NY | Seattle, WA",
                remote=False,
                description="Controls assurance in India or US.",
                url="https://job-boards.greenhouse.io/anthropic/jobs/5436826008",
                source="greenhouse",
            ),
            JobRecord(
                title="Senior Python Backend Engineer",
                company="Sarvam AI",
                company_type="startup",
                location="Bengaluru, India",
                remote=False,
                description="Python backend APIs.",
                url="https://example.com/in-1",
                source="ashby",
            ),
        ]
    )
    fb_store = JsonFeedbackStore(tmp_path / "feedback.json")
    fb_store.ensure_schema()
    cfg = Settings(
        use_json_fallback=True,
        jobs_json_path=tmp_path / "jobs.json",
        feedback_json_path=tmp_path / "feedback.json",
        embeddings_npz_path=tmp_path / "embeddings.npz",
    )
    app = create_app()
    app.dependency_overrides[get_store_dep] = lambda: store
    app.dependency_overrides[get_embedder_dep] = lambda: StubEmbedder()
    app.dependency_overrides[get_feedback_store_dep] = lambda: fb_store
    app.dependency_overrides[get_settings_dep] = lambda: cfg

    client = TestClient(app)
    resp = client.get(
        "/jobs/search",
        params={"q": "python backend", "location": "india", "user_id": "web-user", "limit": 25},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 1
    assert body["results"][0]["job"]["company"] == "Sarvam AI"
