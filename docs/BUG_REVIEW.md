# Sift Codebase Bug & Risk Review

> Review scope: Static code inspection of `app/`, `evals/`, `frontend/`, `docker-compose.yml`, and `tests/` across branches `agent/sift-readme-review` and `agent/sift-bugfix`. Live PostgreSQL, Redis, Docker Compose, and live OpenAI API execution were **not** run in this environment; database/Redis/OpenAI findings are verified against source inspection and unit mocks where noted.

---

## 1. Fixed Bugs (Verified with Unit Tests)

### From `agent/sift-readme-review` (`fc22cd0`)
1. **Unclosed `np.load` file handle in `load_embedding_cache`** (`app/embeddings.py`) — Wrapped in `with np.load(...) as data:` to prevent descriptor leaks and Windows replacement locks.
2. **OpenAI `strict: true` tool schemas missing defaulted fields in `required`** (`app/agent.py`) — Set `schema["required"] = list(schema.get("properties", {}).keys())` in `_strict_tool_schema`.
3. **`parse_datetime` accepted booleans as epoch seconds** (`app/fetchers/base.py`) — Rejected `isinstance(value, bool)` cleanly.
4. **Lexical tokenizer trailing punctuation & asymmetric US location aliases** (`app/search.py`) — Updated `_TOKEN_RE` to strip trailing `.`/`-` while preserving `"next.js"`, `"c++"`, `"c#"`, `"full-stack"`, and added symmetric `"usa"` / `"united states"` aliases.

### From `agent/sift-bugfix` (current branch — no schema migrations required)
5. **H1 (Partial Fix — Legacy-row & completeness guards without DDL migration)** (`app/db.py`, `app/embeddings.py`)
   - `PostgresJobStore._UPSERT_SQL` and `_UPDATE_BY_ID_SQL` now guard non-empty `description` and non-`Unspecified` `location` instead of unconditionally overwriting with blanks.
   - `PostgresJobStore.upsert_jobs` loads existing company rows (`_load_company_lookup`) and updates matching legacy uncanonicalized URLs or canonical `(company, title, location)` rows in place by `id` (preserving `first_seen_at` and `user_feedback.job_id` foreign keys when the canonical URL is not already stored on another row).
   - `JsonJobStore.mark_missing_inactive` and `PostgresJobStore.mark_missing_inactive` compare against canonicalized active URLs.
   - `index_json_embeddings` migrates legacy uncanonicalized URL keys inside `.npz` caches without re-embedding unchanged text.
   - **Still deferred**: A PostgreSQL schema migration / backfill deduplicating historical rows and adding a database-level canonical uniqueness constraint.
6. **H2 (Fixed at App Dependency Layer)** (`app/api.py`)
   - `create_app()` now caches resolved stores (`job_store`, `pref_store`, `session_store`, `feedback_store`) on `application.state` under a lock keyed by active `Settings`, eliminating repeated per-request `ensure_schema()` DDL and unpooled Redis `PING` churn while keeping FastAPI `dependency_overrides` intact.
   - **Still deferred**: Shared connection pooling (`psycopg_pool`) and explicit `lifespan` schema startup ordering between `jobs` and `user_feedback` outside the API process.
7. **H3 (Fixed Safe Auth / CORS / Session Isolation)** (`app/config.py`, `.env.example`, `app/api.py`, `app/memory.py`, `app/agent.py`, `frontend/app/page.tsx`)
   - Added optional `API_AUTH_TOKEN` (`api_auth_token`) enforcing constant-time Bearer / `X-API-Key` checks on all non-`/health` endpoints when configured.
   - Tightened CORS to `allow_credentials=False` with explicit `GET, POST, PUT, OPTIONS` methods and `Authorization, Content-Type, X-API-Key, X-Sift-User-Id` headers.
   - Bound session ownership to `user_id` in `InMemorySessionStore`, `RedisSessionStore`, `run_chat_turn`, `/chat`, and `/sessions/{session_id}` (rejecting cross-user hijack with `403`).
   - Added `X-Sift-User-Id` caller mismatch rejection (`403`) on user-scoped endpoints.
   - Replaced shared hardcoded `"web-user"` / `"web-session-1"` in `frontend/app/page.tsx` with per-browser `localStorage` `user_id` and per-tab `sessionStorage` `session_id` plus a `"New chat"` session reset button.
   - **Still deferred**: Full user accounts / login tokens (no `users` table or OAuth/JWT provider).
8. **H4 (Fixed Concurrency Locks & Atomic Redis)** (`app/locks.py`, `app/db.py`, `app/memory.py`, `app/personalization.py`, `app/embeddings.py`)
   - Added reusable per-path `threading.RLock` (`app/locks.py`) protecting read-modify-write paths in `JsonJobStore`, `JsonPreferenceStore`, `JsonFeedbackStore`, and `index_json_embeddings`.
   - Replaced fixed `.tmp.npz` temp file in `save_embedding_cache` with unique `tempfile.mkstemp(..., suffix=".tmp.npz")`.
   - Replaced `RedisSessionStore.append_messages` non-atomic `GET -> SET` with an atomic `pipeline(transaction=True)` (`RPUSH` + `LTRIM` + `EXPIRE`) and `SET ... NX EX` owner key, while keeping legacy JSON string reads compatible.
   - Added `threading.Lock`, TTL expiration, and `max_sessions` eviction to `InMemorySessionStore`.
9. **M2 (Partial Fix — Rocchio PG subset fallback)** (`app/personalization.py`)
   - `_resolve_job_vectors` now falls back for any `job_id`s missing from PostgreSQL embeddings instead of returning early when only a subset is indexed.
10. **M4 (Partial Fix — Frontend chat/search state sync)** (`frontend/app/page.tsx`)
    - Resets `personalized` badge when chat updates displayed results and clears stale cards when `search_jobs` / `get_job_details` returns 0 jobs.
11. **M5 (Partial Fix — Eval `--live` latency harness)** (`evals/run_evals.py`, `evals/RESULTS.md`)
    - Added `--live`, `--live-embedder`, and `--write-results` with per-case `time.perf_counter()` timing (`mean` / `median` p50 / `p95` ms). Refuses to run `--live` without credentials and refuses to write `RESULTS.md` from mock runs.

---

## 2. Deferred Bugs & Risks (Ranked by Severity)

### High Severity
- **H1-deferred. PostgreSQL canonical unique constraint & historical backfill**: `POSTGRES_SCHEMA_SQL` (`app/db.py`) still enforces `UNIQUE` only on `url`. A one-time migration/backfill is needed to clean pre-existing duplicate rows and add a canonical key index if desired.
- **H2-deferred. Database connection pooling & DDL ordering**: `PostgresJobStore`/`PostgresPreferenceStore`/`PostgresFeedbackStore` still open short-lived connections per call instead of using `psycopg_pool`, and `POSTGRES_FEEDBACK_SCHEMA_SQL` (`REFERENCES jobs(id)`) must still run after `PostgresJobStore.ensure_schema()` on fresh databases.
- **H3-deferred. Full user authentication**: Without a `users` table/identity provider, `X-Sift-User-Id` protects against accidental/naive cross-user mismatches when supplied, not cryptographically authenticated multi-tenant accounts (use `API_AUTH_TOKEN` or a reverse proxy/auth gateway for shared deployments).
- **H5. PostgreSQL vs JSON hybrid search parity & scaling**: `PostgresJobStore.hybrid_search` uses `websearch_to_tsquery` (`AND` semantics) vs partial-match BM25 in `app/search.py`; pre-filtering CTEs can inhibit HNSW scans depending on selectivity; score scales differ across hybrid vs vector-only vs lexical-only branches; `JsonJobStore.list_jobs` re-reads the full JSON file on every search.

### Medium Severity
- **M1. Live OpenAI tool-calling edge cases & unused `ANTHROPIC_API_KEY`**: Numeric JSON Schema constraints (`minimum`/`maximum` on `limit`/`job_id`) should be verified against live OpenAI strict mode once a key is configured; `_run_openai_agent` exits after 4 tool rounds returning `"Completed tool execution."` and does not catch `ValidationError`/`httpx.HTTPError` cleanly; `ANTHROPIC_API_KEY` is declared in config but unused; `search_jobs` reads only `preferred_locations[0]`; mock planner ignores `"avoid"`/`"skip"`/`"hide"` unless `"exclude"` is present.
- **M2-deferred. Rocchio per-job click capping**: `personalize_query_vector` feeds up to 50 recent events into `_weighted_centroid` without deduplicating/capping repeated clicks on the same `job_id`.
- **M3. Multi-board `mark_missing_inactive` & HTTP 429 `Retry-After`**: Two `companies.yaml` entries sharing `(company.name, company.source)` would deactivate each other's jobs; `fetch_json_with_retry` ignores server `Retry-After` headers.
- **M4-deferred. Frontend modal accessibility & build-time API URL**: Job detail modal lacks `Escape` dismissal and `role="dialog"` / `aria-modal="true"`; `NEXT_PUBLIC_API_URL` is baked in at Docker build time (`frontend/Dockerfile`).
- **M5-deferred. Role filter GRC/compliance exclusions**: `app/filters.py` includes `\bsecurity\b` without excluding non-engineering GRC/compliance/SOX titles.

### Low Severity
- `PostgresJobStore.list_jobs(limit=-1)` passes negative integers directly to SQL `LIMIT` (`app/db.py`).
- Compound location strings like `"Bengaluru, India"` match literally rather than splitting aliases (`app/search.py`).
- React chat message list uses array index as `key` (`frontend/app/page.tsx`).
- `starlette.testclient` emits `StarletteDeprecationWarning` regarding `httpx`.
