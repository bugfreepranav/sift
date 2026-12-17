"""Tests for Stage 6 Rocchio relevance feedback from clicks and dwell time."""

from pathlib import Path

import numpy as np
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
from app.personalization import (
    FeedbackEvent,
    JsonFeedbackStore,
    POSTGRES_FEEDBACK_SCHEMA_SQL,
    event_weight,
    rocchio_query_vector,
)
from tests.test_search import StubEmbedder


def test_event_weight_scales_with_dwell_and_penalizes_bounces() -> None:
    quick_click = FeedbackEvent(user_id="u1", job_id=1, event_type="click", dwell_seconds=0.0)
    deep_click = FeedbackEvent(user_id="u1", job_id=1, event_type="click", dwell_seconds=60.0)
    bounce = FeedbackEvent(user_id="u1", job_id=2, event_type="dwell", dwell_seconds=2.0)
    dismiss = FeedbackEvent(user_id="u1", job_id=3, event_type="dismiss")

    w_quick, pos_quick = event_weight(quick_click)
    w_deep, pos_deep = event_weight(deep_click)
    w_bounce, pos_bounce = event_weight(bounce)
    w_dismiss, pos_dismiss = event_weight(dismiss)

    assert pos_quick is True and pos_deep is True
    assert w_deep > w_quick
    assert pos_bounce is False and w_bounce > 0
    assert pos_dismiss is False and w_dismiss == 1.0


def test_rocchio_vector_moves_toward_positive_and_away_from_negative() -> None:
    base = [1.0, 0.0, 0.0, 0.0]
    ml_vec = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    fe_vec = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    updated = rocchio_query_vector(
        base_query_vector=base,
        positive_vectors=[(ml_vec, 2.0)],
        negative_vectors=[(fe_vec, 1.0)],
        alpha=1.0,
        beta=0.65,
        gamma=0.25,
    )
    assert updated is not None
    assert updated[1] > 0.3
    assert updated[3] < 0.0
    assert abs(float(np.linalg.norm(updated)) - 1.0) < 1e-5


def test_feedback_api_personalizes_subsequent_search(tmp_path: Path) -> None:
    job_store = JsonJobStore(tmp_path / "jobs.json")
    job_store.ensure_schema()
    job_store.upsert_jobs(
        [
            JobRecord(
                title="Frontend React Engineer",
                company="Vercel",
                company_type="startup",
                location="Remote",
                remote=True,
                description="TypeScript and Next.js frontend UI.",
                url="https://example.com/1",
                source="greenhouse",
            ),
            JobRecord(
                title="ML Inference Engineer",
                company="Modal",
                company_type="startup",
                location="Remote",
                remote=True,
                description="PyTorch LLM serving and GPU scheduling.",
                url="https://example.com/2",
                source="ashby",
            ),
            JobRecord(
                title="Kubernetes SRE",
                company="Grafana Labs",
                company_type="startup",
                location="Remote",
                remote=True,
                description="Kubernetes clusters and Terraform automation.",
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
    app.dependency_overrides[get_store_dep] = lambda: job_store
    app.dependency_overrides[get_embedder_dep] = lambda: StubEmbedder()
    app.dependency_overrides[get_feedback_store_dep] = lambda: fb_store
    app.dependency_overrides[get_settings_dep] = lambda: cfg
    client = TestClient(app)

    # Record strong positive click + dwell on ML job (#2), dismiss Frontend (#1).
    res1 = client.post(
        "/feedback",
        json={"user_id": "pranav", "job_id": 2, "event_type": "click", "dwell_seconds": 75.0},
    )
    assert res1.status_code == 200
    assert res1.json()["profile_ready"] is True

    res2 = client.post(
        "/feedback",
        json={"user_id": "pranav", "job_id": 1, "event_type": "dismiss", "dwell_seconds": 1.0},
    )
    assert res2.status_code == 200
    assert res2.json()["negative_events"] == 1

    # Personalized browse search (empty query + user_id) ranks ML job #2 first.
    search_res = client.get("/jobs/search", params={"q": "", "user_id": "pranav", "limit": 3})
    assert search_res.status_code == 200
    body = search_res.json()
    assert body["personalized"] is True
    assert body["results"][0]["job"]["id"] == 2

    # Missing job ID returns 404.
    bad_fb = client.post(
        "/feedback",
        json={"user_id": "pranav", "job_id": 9999, "event_type": "click", "dwell_seconds": 5.0},
    )
    assert bad_fb.status_code == 404


def test_postgres_feedback_ddl_present() -> None:
    ddl = POSTGRES_FEEDBACK_SCHEMA_SQL.lower()
    assert "create table if not exists user_feedback" in ddl
    assert "dwell_seconds" in ddl


def test_postgres_vector_to_list_handles_pgvector_object() -> None:
    from pgvector import Vector

    from app.db import PostgresJobStore

    vec = Vector([0.25, 0.5, 0.75])
    decoded = PostgresJobStore._vector_to_list(vec)
    assert len(decoded) == 3
    assert abs(decoded[0] - 0.25) < 1e-6
    assert abs(decoded[2] - 0.75) < 1e-6
