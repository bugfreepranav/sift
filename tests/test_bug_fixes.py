"""Regression tests for bugfix pass (safe fixes, concurrency, auth/session, legacy rows)."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.agent import TOOL_DEFINITIONS
from app.api import (
    create_app,
    get_embedder_dep,
    get_feedback_store_dep,
    get_pref_store_dep,
    get_session_store_dep,
    get_settings_dep,
    get_store_dep,
)
from app.config import Settings
from app.db import JsonJobStore, PostgresJobStore
from app.embeddings import (
    index_json_embeddings,
    load_embedding_cache,
    save_embedding_cache,
)
from app.fetchers.base import parse_datetime
from app.memory import (
    ChatMessage,
    InMemorySessionStore,
    JsonPreferenceStore,
    RedisSessionStore,
    SessionOwnershipError,
    UserPreferences,
)
from app.models import JobRecord, SearchFilters
from app.personalization import FeedbackEvent, JsonFeedbackStore, _resolve_job_vectors
from app.search import lexical_search_jobs, matches_filters, tokenize
from tests.test_search import StubEmbedder


def test_parse_datetime_rejects_booleans() -> None:
    assert parse_datetime(True) is None
    assert parse_datetime(False) is None


def test_strict_tool_definitions_require_all_properties() -> None:
    for tool in TOOL_DEFINITIONS:
        params = tool["function"]["parameters"]
        props = set(params.get("properties", {}).keys())
        required = set(params.get("required", []))
        assert required == props, f"{tool['function']['name']} mismatch: {props ^ required}"


def test_load_embedding_cache_closes_file_before_overwrite(tmp_path: Path) -> None:
    cache_path = tmp_path / "embeddings.npz"
    save_embedding_cache(
        cache_path,
        {"https://example.com/1": ("hash1", np.array([1.0, 0.0], dtype=np.float32))},
        dim=2,
    )
    loaded, dim = load_embedding_cache(cache_path)
    assert dim == 2
    assert "https://example.com/1" in loaded

    # Immediate replacement must succeed without an open file lock on Windows.
    save_embedding_cache(
        cache_path,
        {
            "https://example.com/1": ("hash1", np.array([1.0, 0.0], dtype=np.float32)),
            "https://example.com/2": ("hash2", np.array([0.0, 1.0], dtype=np.float32)),
        },
        dim=2,
    )
    reloaded, _ = load_embedding_cache(cache_path)
    assert set(reloaded) == {"https://example.com/1", "https://example.com/2"}


def test_tokenize_strips_trailing_punctuation_but_keeps_tech_tokens() -> None:
    tokens = tokenize("Experience with Python, Next.js, C++, C#, and Postgres.")
    assert "python" in tokens
    assert "postgres" in tokens
    assert "postgres." not in tokens
    assert "next.js" in tokens
    assert "c++" in tokens
    assert "c#" in tokens

    job = JobRecord(
        id=1,
        title="Backend Engineer",
        company="TestCo",
        company_type="startup",
        location="San Francisco, CA",
        remote=False,
        description="Experience with Postgres.",
        url="https://example.com/1",
        source="greenhouse",
    )
    ranks = lexical_search_jobs([job], "postgres", limit=5)
    assert ranks == {1: 1}


def test_location_aliases_support_usa_and_united_states() -> None:
    sf_job = JobRecord(
        title="Backend Engineer",
        company="TestCo",
        company_type="startup",
        location="San Francisco, CA",
        remote=False,
        description="Python services.",
        url="https://example.com/sf",
        source="greenhouse",
    )
    india_job = JobRecord(
        title="Backend Engineer",
        company="TestCo",
        company_type="startup",
        location="Bengaluru, India",
        remote=False,
        description="Python services.",
        url="https://example.com/in",
        source="greenhouse",
    )
    for loc in ("us", "usa", "united states"):
        assert matches_filters(sf_job, SearchFilters(location=loc)) is True
        assert matches_filters(india_job, SearchFilters(location=loc)) is False


def test_concurrent_json_stores_and_npz_cache_do_not_lose_updates(tmp_path: Path) -> None:
    fb_store = JsonFeedbackStore(tmp_path / "feedback.json")
    fb_store.ensure_schema()

    def write_fb(i: int) -> None:
        fb_store.record_event(
            FeedbackEvent(
                user_id="concurrent-user",
                job_id=i + 1,
                event_type="click",
                dwell_seconds=10.0,
            )
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write_fb, range(20)))
    assert len(fb_store.list_events("concurrent-user", limit=100)) == 20

    pref_store = JsonPreferenceStore(tmp_path / "prefs.json")
    pref_store.ensure_schema()

    def write_pref(i: int) -> None:
        pref_store.save_preferences(UserPreferences(user_id=f"u-{i}", remote_only=True))

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write_pref, range(16)))
    assert all(pref_store.get_preferences(f"u-{i}").remote_only is True for i in range(16))

    job_store = JsonJobStore(tmp_path / "jobs.json")
    job_store.ensure_schema()

    def write_job(i: int) -> None:
        job_store.upsert_jobs(
            [
                JobRecord(
                    title=f"Backend Engineer {i}",
                    company="Acme",
                    company_type="startup",
                    location="Bengaluru",
                    remote=False,
                    description="Python APIs",
                    url=f"https://example.com/jobs/{i}",
                    source="greenhouse",
                )
            ]
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write_job, range(16)))
    jobs = job_store.list_jobs(active_only=True)
    assert len(jobs) == 16

    cache_path = tmp_path / "embeddings.npz"
    embedder = StubEmbedder()
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda _: index_json_embeddings(jobs, embedder, cache_path), range(6)))
    cached, dim = load_embedding_cache(cache_path)
    assert dim == embedder.dim
    assert len(cached) == 16


class _FakeRedisPipeline:
    def __init__(self, client: "_FakeRedis") -> None:
        self._client = client
        self._ops: list[tuple[str, tuple[Any, ...]]] = []

    def rpush(self, key: str, *values: str) -> "_FakeRedisPipeline":
        self._ops.append(("rpush", (key, values)))
        return self

    def ltrim(self, key: str, start: int, stop: int) -> "_FakeRedisPipeline":
        self._ops.append(("ltrim", (key, start, stop)))
        return self

    def expire(self, key: str, seconds: int) -> "_FakeRedisPipeline":
        self._ops.append(("expire", (key, seconds)))
        return self

    def execute(self) -> list[Any]:
        results: list[Any] = []
        for op, args in self._ops:
            if op == "rpush":
                key, values = args
                lst = self._client.lists.setdefault(key, [])
                lst.extend(values)
                results.append(len(lst))
            elif op == "ltrim":
                key, start, stop = args
                lst = self._client.lists.get(key, [])
                end = None if stop == -1 else stop + 1
                self._client.lists[key] = lst[start:end]
                results.append(True)
            elif op == "expire":
                key, seconds = args
                self._client.ttls[key] = seconds
                results.append(True)
        self._client.pipelines_executed += 1
        return results


class _FakeRedis:
    def __init__(self) -> None:
        self.strings: dict[str, str] = {}
        self.lists: dict[str, list[str]] = {}
        self.ttls: dict[str, int] = {}
        self.pipelines_executed = 0

    def ping(self) -> bool:
        return True

    def get(self, key: str) -> str | None:
        return self.strings.get(key)

    def set(self, key: str, value: str, ex: int | None = None, nx: bool = False) -> bool:
        if nx and key in self.strings:
            return False
        self.strings[key] = value
        if ex is not None:
            self.ttls[key] = ex
        return True

    def expire(self, key: str, seconds: int) -> bool:
        self.ttls[key] = seconds
        return True

    def lrange(self, key: str, start: int, stop: int) -> list[str]:
        lst = self.lists.get(key, [])
        end = None if stop == -1 else stop + 1
        return lst[start:end]

    def delete(self, *keys: str) -> int:
        removed = 0
        for key in keys:
            if key in self.strings:
                del self.strings[key]
                removed += 1
            if key in self.lists:
                del self.lists[key]
                removed += 1
        return removed

    def pipeline(self, transaction: bool = True) -> _FakeRedisPipeline:
        _ = transaction
        return _FakeRedisPipeline(self)


def test_redis_session_store_atomic_pipeline_and_ownership() -> None:
    fake = _FakeRedis()
    store = RedisSessionStore("redis://unused:6379/0", ttl_seconds=60, max_messages=3, client=fake)

    msgs = [
        ChatMessage(role="user", content="m1"),
        ChatMessage(role="assistant", content="m2"),
        ChatMessage(role="user", content="m3"),
        ChatMessage(role="assistant", content="m4"),
    ]
    store.append_messages("sess-1", msgs, user_id="alice")
    assert fake.pipelines_executed == 1
    assert store.get_owner("sess-1") == "alice"
    assert [m.content for m in store.get_history("sess-1", user_id="alice")] == ["m2", "m3", "m4"]

    with pytest.raises(SessionOwnershipError):
        store.get_history("sess-1", user_id="bob")
    with pytest.raises(SessionOwnershipError):
        store.append_messages("sess-1", [ChatMessage(role="user", content="hijack")], user_id="bob")
    with pytest.raises(SessionOwnershipError):
        store.clear_session("sess-1", user_id="bob")

    # Legacy JSON string key remains readable when list key is absent.
    fake.strings["sift:session:legacy"] = (
        f'[{ChatMessage(role="user", content="old-msg").model_dump_json()}]'
    )
    assert [m.content for m in store.get_history("legacy")] == ["old-msg"]


def test_in_memory_session_store_thread_safety_ttl_bounds_and_ownership() -> None:
    store = InMemorySessionStore(max_messages=40, ttl_seconds=1, max_sessions=2)

    def append_one(i: int) -> None:
        store.append_messages("s1", [ChatMessage(role="user", content=f"msg-{i}")], user_id="alice")

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(append_one, range(16)))
    assert len(store.get_history("s1", user_id="alice")) == 16

    with pytest.raises(SessionOwnershipError):
        store.get_history("s1", user_id="bob")

    # max_sessions evicts oldest entry.
    store.append_messages("s2", [ChatMessage(role="user", content="a")], user_id="u2")
    store.append_messages("s3", [ChatMessage(role="user", content="b")], user_id="u3")
    assert len(store._sessions) <= 2

    # Simulated expiry drops session and releases ownership.
    store._expires_at["s3"] = 0.0
    assert store.get_history("s3", user_id="bob") == []
    assert store.get_owner("s3") is None


def test_api_auth_cors_user_scope_and_session_isolation(tmp_path: Path) -> None:
    job_store = JsonJobStore(tmp_path / "jobs.json")
    job_store.ensure_schema()
    job_store.upsert_jobs(
        [
            JobRecord(
                title="Python Backend Engineer",
                company="Sarvam AI",
                company_type="startup",
                location="Bengaluru, India",
                remote=False,
                description="FastAPI and Postgres.",
                url="https://example.com/1",
                source="ashby",
            )
        ]
    )
    pref_store = JsonPreferenceStore(tmp_path / "prefs.json")
    pref_store.ensure_schema()
    fb_store = JsonFeedbackStore(tmp_path / "feedback.json")
    fb_store.ensure_schema()
    session_store = InMemorySessionStore()

    cfg = Settings(
        use_json_fallback=True,
        jobs_json_path=tmp_path / "jobs.json",
        preferences_json_path=tmp_path / "prefs.json",
        feedback_json_path=tmp_path / "feedback.json",
        embeddings_npz_path=tmp_path / "embeddings.npz",
        api_auth_token="sift-test-token",
        llm_provider="mock",
        openai_api_key="",
        _env_file=None,  # type: ignore[call-arg]
    )
    app = create_app()
    app.dependency_overrides[get_store_dep] = lambda: job_store
    app.dependency_overrides[get_embedder_dep] = lambda: StubEmbedder()
    app.dependency_overrides[get_pref_store_dep] = lambda: pref_store
    app.dependency_overrides[get_session_store_dep] = lambda: session_store
    app.dependency_overrides[get_feedback_store_dep] = lambda: fb_store
    app.dependency_overrides[get_settings_dep] = lambda: cfg

    client = TestClient(app)

    # /health stays open for probes.
    assert client.get("/health").status_code == 200

    # Protected routes reject missing/wrong credentials.
    assert client.get("/jobs").status_code == 401
    assert client.get("/jobs/search", params={"q": "python"}).status_code == 401
    assert (
        client.get("/jobs", headers={"Authorization": "Bearer wrong-token"}).status_code == 401
    )

    auth_headers = {"Authorization": "Bearer sift-test-token"}
    assert client.get("/jobs", headers=auth_headers).status_code == 200
    assert client.get("/jobs", headers={"X-API-Key": "sift-test-token"}).status_code == 200

    # CORS does not advertise credentials when allow_credentials=False.
    preflight = client.options(
        "/jobs",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert preflight.headers.get("access-control-allow-credentials") is None

    # Alice creates session s-alice.
    chat_alice = client.post(
        "/chat",
        headers={**auth_headers, "X-Sift-User-Id": "alice"},
        json={"user_id": "alice", "session_id": "s-alice", "message": "Find python jobs"},
    )
    assert chat_alice.status_code == 200

    # Mismatched X-Sift-User-Id header blocked with 403.
    assert (
        client.get(
            "/preferences/alice",
            headers={**auth_headers, "X-Sift-User-Id": "bob"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/feedback",
            headers={**auth_headers, "X-Sift-User-Id": "bob"},
            json={"user_id": "alice", "job_id": 1, "event_type": "click", "dwell_seconds": 5.0},
        ).status_code
        == 403
    )

    # Bob cannot hijack Alice's session via /chat or /sessions/{id}.
    hijack_chat = client.post(
        "/chat",
        headers={**auth_headers, "X-Sift-User-Id": "bob"},
        json={"user_id": "bob", "session_id": "s-alice", "message": "Hello"},
    )
    assert hijack_chat.status_code == 403
    assert (
        client.get("/sessions/s-alice", params={"user_id": "bob"}, headers=auth_headers).status_code
        == 403
    )
    assert (
        client.get("/sessions/s-alice", params={"user_id": "alice"}, headers=auth_headers).status_code
        == 200
    )


def test_api_caches_store_dependencies_per_app(tmp_path: Path) -> None:
    cfg = Settings(
        use_json_fallback=True,
        jobs_json_path=tmp_path / "jobs.json",
        preferences_json_path=tmp_path / "prefs.json",
        feedback_json_path=tmp_path / "feedback.json",
        embeddings_npz_path=tmp_path / "embeddings.npz",
        api_auth_token="",
        _env_file=None,  # type: ignore[call-arg]
    )
    app = create_app()
    app.dependency_overrides[get_settings_dep] = lambda: cfg

    calls = 0

    def fake_get_job_store(settings: Settings) -> JsonJobStore:
        nonlocal calls
        calls += 1
        store = JsonJobStore(settings.jobs_json_path)
        store.ensure_schema()
        return store

    with patch("app.api.get_job_store", side_effect=fake_get_job_store):
        client = TestClient(app)
        assert client.get("/health").status_code == 200
        assert client.get("/health").status_code == 200
        assert client.get("/jobs").status_code == 200
    assert calls == 1


def test_legacy_row_dedupe_in_postgres_mock_json_and_npz_cache(tmp_path: Path) -> None:
    # 1) JsonJobStore.mark_missing_inactive matches canonicalized legacy URLs.
    json_store = JsonJobStore(tmp_path / "jobs.json")
    json_store.ensure_schema()
    json_store._write_raw(
        [
            {
                "id": 1,
                "title": "Backend Engineer",
                "company": "Acme",
                "company_type": "startup",
                "location": "Bengaluru",
                "remote": False,
                "description": "Python APIs",
                "url": "https://jobs.lever.co/acme/1?utm_source=legacy",
                "source": "lever",
                "posted_at": None,
                "first_seen_at": "2026-01-01T00:00:00+00:00",
                "last_seen_at": "2026-01-01T00:00:00+00:00",
                "is_active": True,
            }
        ]
    )
    deactivated = json_store.mark_missing_inactive(
        "Acme",
        "lever",
        active_urls={"https://jobs.lever.co/acme/1"},
    )
    assert deactivated == 0

    # 2) index_json_embeddings migrates legacy uncanonicalized key without re-embedding.
    job_legacy = JobRecord(
        id=1,
        title="Backend Engineer",
        company="Acme",
        company_type="startup",
        location="Bengaluru",
        remote=False,
        description="Python APIs",
        url="https://jobs.lever.co/acme/1?utm_source=legacy",
        source="lever",
    )
    job_canon = job_legacy.model_copy(update={"url": "https://jobs.lever.co/acme/1"})
    cache_path = tmp_path / "embeddings.npz"
    embedder = StubEmbedder()
    _, first_new = index_json_embeddings([job_legacy], embedder, cache_path)
    assert first_new == 1
    vecs, second_new = index_json_embeddings([job_canon], embedder, cache_path)
    assert second_new == 0
    assert "https://jobs.lever.co/acme/1" in vecs

    # 3) PostgresJobStore.upsert_jobs updates legacy row in place by id instead of inserting dupes.
    executed: list[tuple[str, Any]] = []

    class _FakeCursor:
        def __enter__(self) -> "_FakeCursor":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def execute(self, sql: str, params: Any = None) -> None:
            executed.append((sql, params))

        def fetchall(self) -> list[tuple[Any, ...]]:
            return [
                (
                    7,
                    "https://jobs.lever.co/acme/1?utm_source=legacy",
                    "Backend Engineer",
                    "Acme",
                    "Bengaluru",
                    "lever",
                )
            ]

        def fetchone(self) -> tuple[bool]:
            return (True,)

    class _FakeConn:
        def __enter__(self) -> "_FakeConn":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def cursor(self) -> _FakeCursor:
            return _FakeCursor()

        def commit(self) -> None:
            return None

    pg = PostgresJobStore("postgresql://unused/db")
    with patch.object(pg, "_connect", return_value=_FakeConn()):
        inserted, updated = pg.upsert_jobs([job_canon])
    assert (inserted, updated) == (0, 1)
    assert any("UPDATE jobs SET" in sql and params.get("id") == 7 for sql, params in executed)


def test_rocchio_resolve_job_vectors_falls_back_for_missing_pg_ids(tmp_path: Path) -> None:
    pg = PostgresJobStore("postgresql://unused/db")
    job1 = JobRecord(
        id=1,
        title="Backend Python",
        company="Acme",
        company_type="startup",
        location="Bengaluru",
        remote=False,
        description="FastAPI",
        url="https://example.com/1",
        source="ashby",
    )
    job2 = job1.model_copy(update={"id": 2, "title": "ML Engineer", "url": "https://example.com/2"})
    cfg = Settings(
        use_json_fallback=True,
        embeddings_npz_path=tmp_path / "missing.npz",
        _env_file=None,  # type: ignore[call-arg]
    )
    embedder = StubEmbedder()
    with (
        patch.object(pg, "get_embeddings_by_ids", return_value={1: [1.0, 0.0, 0.0, 0.0]}),
        patch.object(pg, "get_job", side_effect=lambda jid: job2 if jid == 2 else job1),
    ):
        resolved = _resolve_job_vectors([1, 2], pg, embedder, cfg)
    assert set(resolved) == {1, 2}


def test_filters_exclude_grc_compliance_but_keep_security_engineering() -> None:
    from app.filters import is_tech_role

    assert is_tech_role("Controls Specialist, Security GRC", "Security") is False
    assert is_tech_role("Security Compliance Manager", "Security") is False
    assert is_tech_role("SOX IT Governance Analyst", "Security") is False
    assert is_tech_role("Security Engineer 2", "Engineering") is True
    assert is_tech_role("Staff AppSec Engineer", "Security") is True


def test_rocchio_caps_repeated_clicks_per_job_and_honors_newest_polarity(tmp_path: Path) -> None:
    from app.personalization import personalize_query_vector

    job_store = JsonJobStore(tmp_path / "jobs.json")
    job_store.ensure_schema()
    job_store.upsert_jobs(
        [
            JobRecord(
                title="Python Backend Engineer",
                company="A",
                company_type="startup",
                location="Bengaluru",
                remote=False,
                description="FastAPI Python backend",
                url="https://example.com/py",
                source="ashby",
            ),
            JobRecord(
                title="Frontend React Engineer",
                company="B",
                company_type="startup",
                location="Remote",
                remote=True,
                description="React TypeScript UI",
                url="https://example.com/fe",
                source="ashby",
            ),
        ]
    )
    fb_store = JsonFeedbackStore(tmp_path / "fb.json")
    fb_store.ensure_schema()
    # Spam 10 clicks on Frontend (#2) and 1 save on Python (#1).
    for _ in range(10):
        fb_store.record_event(
            FeedbackEvent(user_id="u", job_id=2, event_type="click", dwell_seconds=30.0)
        )
    fb_store.record_event(
        FeedbackEvent(user_id="u", job_id=1, event_type="save", dwell_seconds=0.0)
    )
    cfg = Settings(
        use_json_fallback=True,
        embeddings_npz_path=tmp_path / "emb.npz",
        _env_file=None,  # type: ignore[call-arg]
    )
    embedder = StubEmbedder()
    vec_spam, ok = personalize_query_vector(
        "u",
        [0.0, 0.0, 0.0, 0.0],
        job_store,
        fb_store,
        embedder,
        cfg,
    )
    assert ok is True
    assert vec_spam is not None
    # With capping (max 3.0 per job vs 2.0 save), Python component stays >= 0.45.
    assert vec_spam[0] >= 0.45

    # Newest event is dismiss on job #2 -> overrides earlier clicks to negative polarity.
    fb_store.record_event(
        FeedbackEvent(user_id="u", job_id=2, event_type="dismiss", dwell_seconds=0.0)
    )
    vec_dismissed, ok2 = personalize_query_vector(
        "u",
        [0.0, 0.0, 0.0, 0.0],
        job_store,
        fb_store,
        embedder,
        cfg,
    )
    assert ok2 is True
    assert vec_dismissed is not None
    assert vec_dismissed[3] < 0.0


def test_fetch_json_with_retry_honors_retry_after_header() -> None:
    import httpx

    from app.fetchers.base import fetch_json_with_retry

    calls = 0
    sleeps: list[float] = []

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "1.5"}, json={"err": "rate"})
        return httpx.Response(200, json={"ok": True})

    with (
        patch("app.fetchers.base.time.sleep", side_effect=lambda s: sleeps.append(s)),
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
    ):
        data = fetch_json_with_retry(client, "https://example.com/jobs", max_retries=2, delay_seconds=0.1)

    assert data == {"ok": True}
    assert sleeps == [1.5]


def test_run_ingest_groups_active_urls_for_same_company_and_source(tmp_path: Path) -> None:
    import httpx

    from app.ingest import run_ingest
    from app.models import CompanyConfig

    companies = [
        CompanyConfig(slug="acme-1", name="Acme", source="lever", company_type="startup"),
        CompanyConfig(slug="acme-2", name="Acme", source="lever", company_type="startup"),
    ]

    def handler(req: httpx.Request) -> httpx.Response:
        if "acme-1" in str(req.url):
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "j1",
                        "text": "Backend Engineer",
                        "hostedUrl": "https://jobs.lever.co/acme/j1",
                        "categories": {"location": "Bengaluru"},
                        "description": "<p>Python</p>",
                    }
                ],
            )
        return httpx.Response(
            200,
            json=[
                {
                    "id": "j2",
                    "text": "ML Engineer",
                    "hostedUrl": "https://jobs.lever.co/acme/j2",
                    "categories": {"location": "Remote"},
                    "description": "<p>PyTorch</p>",
                }
            ],
        )

    store = JsonJobStore(tmp_path / "jobs.json")
    cfg = Settings(
        use_json_fallback=True,
        jobs_json_path=tmp_path / "jobs.json",
        fetch_delay_seconds=0.0,
        fetch_max_retries=1,
        _env_file=None,  # type: ignore[call-arg]
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        summary = run_ingest(companies=companies, store=store, settings=cfg, client=client)

    assert summary.deactivated == 0
    assert summary.active_total == 2


def test_openai_agent_handles_tool_errors_and_finalizes_after_max_rounds(tmp_path: Path) -> None:
    import httpx

    from app.agent import SiftToolExecutor, _run_openai_agent

    job_store = JsonJobStore(tmp_path / "jobs.json")
    job_store.ensure_schema()
    pref_store = JsonPreferenceStore(tmp_path / "prefs.json")
    pref_store.ensure_schema()
    cfg = Settings(
        use_json_fallback=True,
        llm_provider="openai",
        openai_api_key="test-key-not-real",
        _env_file=None,  # type: ignore[call-arg]
    )
    executor = SiftToolExecutor("u", job_store, StubEmbedder(), pref_store, cfg)

    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls <= 4:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "id": f"tc-{calls}",
                                        "type": "function",
                                        "function": {
                                            "name": "search_jobs",
                                            "arguments": "{bad-json",
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "Final summary."}}]},
        )

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    with patch("app.agent.httpx.Client", return_value=mock_client):
        reply = _run_openai_agent("find python", [], UserPreferences(user_id="u"), executor, cfg)
    assert reply == "Final summary."
    assert calls == 5


def test_postgres_list_jobs_rejects_negative_limit() -> None:
    pg = PostgresJobStore("postgresql://unused/db")
    with pytest.raises(ValueError, match="non-negative"):
        pg.list_jobs(limit=-1)


def test_mock_planner_supports_avoid_skip_hide_exclusions(tmp_path: Path) -> None:
    from app.agent import ChatRequest, run_chat_turn

    job_store = JsonJobStore(tmp_path / "jobs.json")
    job_store.ensure_schema()
    pref_store = JsonPreferenceStore(tmp_path / "prefs.json")
    pref_store.ensure_schema()
    session_store = InMemorySessionStore()
    cfg = Settings(
        use_json_fallback=True,
        llm_provider="mock",
        openai_api_key="",
        _env_file=None,  # type: ignore[call-arg]
    )
    resp = run_chat_turn(
        ChatRequest(user_id="u", session_id="s", message="Avoid Palantir please"),
        job_store=job_store,
        embedder=StubEmbedder(),
        pref_store=pref_store,
        session_store=session_store,
        settings=cfg,
    )
    assert "Palantir" in resp.preferences.excluded_companies
