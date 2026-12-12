"""Tests for Stage 4 Pydantic v2 strict tools, Postgres/Redis memory, and mock agent."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.agent import (
    ChatRequest,
    SearchJobsToolInput,
    SiftToolExecutor,
    TOOL_DEFINITIONS,
    run_chat_turn,
)
from app.api import (
    create_app,
    get_embedder_dep,
    get_pref_store_dep,
    get_session_store_dep,
    get_settings_dep,
    get_store_dep,
)
from app.config import Settings
from app.db import JsonJobStore
from app.memory import (
    InMemorySessionStore,
    JsonPreferenceStore,
    POSTGRES_PREFERENCES_SCHEMA_SQL,
)
from app.models import JobRecord
from tests.test_search import StubEmbedder


def _setup_stores(tmp_path: Path) -> tuple[JsonJobStore, JsonPreferenceStore, InMemorySessionStore, Settings]:
    job_store = JsonJobStore(tmp_path / "jobs.json")
    job_store.ensure_schema()
    job_store.upsert_jobs(
        [
            JobRecord(
                title="Senior Backend Python Engineer",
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
                description="PyTorch GPU inference and Kubernetes.",
                url="https://example.com/2",
                source="ashby",
            ),
            JobRecord(
                title="Backend Engineer",
                company="Palantir",
                company_type="large",
                location="Remote",
                remote=True,
                description="Java and Python distributed backend services.",
                url="https://example.com/3",
                source="lever",
            ),
        ]
    )
    pref_store = JsonPreferenceStore(tmp_path / "prefs.json")
    pref_store.ensure_schema()
    session_store = InMemorySessionStore()
    cfg = Settings(
        use_json_fallback=True,
        jobs_json_path=tmp_path / "jobs.json",
        preferences_json_path=tmp_path / "prefs.json",
        embeddings_npz_path=tmp_path / "embeddings.npz",
        llm_provider="mock",
        openai_api_key="",
    )
    return job_store, pref_store, session_store, cfg


def test_strict_pydantic_v2_tool_validation() -> None:
    # Strict mode rejects coerced strings and unknown extra fields.
    with pytest.raises(ValidationError):
        SearchJobsToolInput.model_validate({"query": "python", "limit": "5"}, strict=True)
    with pytest.raises(ValidationError):
        SearchJobsToolInput.model_validate({"query": "python", "remote": "true"}, strict=True)
    with pytest.raises(ValidationError):
        SearchJobsToolInput.model_validate({"query": "python", "extra_field": 1}, strict=True)

    valid = SearchJobsToolInput.model_validate({"query": "python", "limit": 5}, strict=True)
    assert valid.limit == 5
    assert all(tool["function"]["strict"] is True for tool in TOOL_DEFINITIONS)
    assert all(tool["function"]["parameters"]["additionalProperties"] is False for tool in TOOL_DEFINITIONS)


def test_agent_remembers_lasting_preferences_and_session_context(tmp_path: Path) -> None:
    job_store, pref_store, session_store, cfg = _setup_stores(tmp_path)
    embedder = StubEmbedder()

    # Turn 1: user sets lasting preference (startup + remote) and searches ML.
    resp1 = run_chat_turn(
        ChatRequest(
            user_id="pranav",
            session_id="sess-1",
            message="Remember I only want remote startup roles for ML",
        ),
        job_store=job_store,
        embedder=embedder,
        pref_store=pref_store,
        session_store=session_store,
        settings=cfg,
    )
    assert resp1.is_mock is True
    assert resp1.preferences.remote_only is True
    assert resp1.preferences.company_type == "startup"
    assert [j.company for j in resp1.jobs] == ["Modal"]

    # Turn 2 in a brand-new session still honors saved lasting preferences from pref_store!
    resp2 = run_chat_turn(
        ChatRequest(
            user_id="pranav",
            session_id="sess-2",
            message="Find python backend jobs",
        ),
        job_store=job_store,
        embedder=embedder,
        pref_store=pref_store,
        session_store=session_store,
        settings=cfg,
    )
    # Palantir is excluded because company_type='startup' preference persisted; Modal matches remote+startup.
    assert all(j.company_type == "startup" and j.remote is True for j in resp2.jobs)

    # Turn 3 in sess-1 uses session history when user says follow-up constraint only.
    resp3 = run_chat_turn(
        ChatRequest(
            user_id="pranav",
            session_id="sess-1",
            message="What about onsite in India?",
        ),
        job_store=job_store,
        embedder=embedder,
        pref_store=pref_store,
        session_store=session_store,
        settings=cfg,
    )
    assert len(session_store.get_history("sess-1")) == 4
    assert any(j.company == "Sarvam AI" for j in resp3.jobs)


def test_agent_get_job_details_and_company_exclusion(tmp_path: Path) -> None:
    job_store, pref_store, session_store, cfg = _setup_stores(tmp_path)
    embedder = StubEmbedder()

    executor = SiftToolExecutor(
        user_id="u1",
        job_store=job_store,
        embedder=embedder,
        pref_store=pref_store,
        settings=cfg,
    )
    executor.execute("save_preferences", {"excluded_companies": ["Palantir"]})
    res = executor.execute("search_jobs", {"query": "backend python", "limit": 5})
    assert all(item["company"] != "Palantir" for item in res["jobs"])

    detail_resp = run_chat_turn(
        ChatRequest(user_id="u1", session_id="s1", message="Tell me more about job #1"),
        job_store=job_store,
        embedder=embedder,
        pref_store=pref_store,
        session_store=session_store,
        settings=cfg,
    )
    assert detail_resp.jobs and detail_resp.jobs[0].id == 1
    assert "Sarvam AI" in detail_resp.reply


def test_chat_and_memory_fastapi_endpoints(tmp_path: Path) -> None:
    job_store, pref_store, session_store, cfg = _setup_stores(tmp_path)
    app = create_app()
    app.dependency_overrides[get_store_dep] = lambda: job_store
    app.dependency_overrides[get_embedder_dep] = lambda: StubEmbedder()
    app.dependency_overrides[get_pref_store_dep] = lambda: pref_store
    app.dependency_overrides[get_session_store_dep] = lambda: session_store
    app.dependency_overrides[get_settings_dep] = lambda: cfg

    client = TestClient(app)
    chat_res = client.post(
        "/chat",
        json={
            "user_id": "alice",
            "session_id": "s-alice",
            "message": "Remember I prefer remote startup roles",
        },
    )
    assert chat_res.status_code == 200
    body = chat_res.json()
    assert body["is_mock"] is True
    assert body["preferences"]["remote_only"] is True

    pref_res = client.get("/preferences/alice")
    assert pref_res.status_code == 200
    assert pref_res.json()["company_type"] == "startup"

    sess_res = client.get("/sessions/s-alice")
    assert sess_res.status_code == 200
    assert len(sess_res.json()) == 2


def test_postgres_preferences_ddl_present() -> None:
    ddl = POSTGRES_PREFERENCES_SCHEMA_SQL.lower()
    assert "create table if not exists user_preferences" in ddl
    assert "excluded_companies" in ddl
