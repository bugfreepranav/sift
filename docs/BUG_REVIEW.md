# Sift Codebase Bug & Risk Review

> Review scope: Static code inspection of `app/`, `evals/`, `frontend/`, `docker-compose.yml`, and `tests/` on branch `agent/sift-readme-review` (created from `1b5d89a`). Live PostgreSQL, Redis, Docker Compose, and live OpenAI API execution were **not** run in this environment; database/Redis/OpenAI findings are grounded in direct source inspection (`file:line`) and noted accordingly.

---

## 1. Small Safe Fixes Applied in This Branch

All four fixes below are localized, non-breaking, and verified with unit tests in [`tests/test_bug_fixes.py`](../tests/test_bug_fixes.py):

1. **Unclosed `np.load` file handle in `load_embedding_cache`** (`app/embeddings.py:100-113`)
   - **Issue**: `data = np.load(path, allow_pickle=False)` was never closed via a context manager, leaking file descriptors and risking Windows `PermissionError` during `os.replace(tmp_path, path)` in `save_embedding_cache` (`app/embeddings.py:131`).
   - **Fix**: Wrapped `np.load(...)` in a `with np.load(path, allow_pickle=False) as data:` block.
2. **OpenAI `strict: true` tool schemas missing defaulted fields in `required`** (`app/agent.py:98-111`)
   - **Issue**: Pydantic v2 `model_json_schema()` omits fields with default values from `"required"`. `TOOL_DEFINITIONS` sets `"strict": True`, which requires every key in `"properties"` (and `"required": []` for empty parameter objects like `GetPreferencesToolInput`) to be present in `"required"`.
   - **Fix**: Added `schema["required"] = list(schema.get("properties", {}).keys())` inside `_strict_tool_schema`.
3. **`parse_datetime` accepted booleans as epoch seconds** (`app/fetchers/base.py:34-40`)
   - **Issue**: Because `bool` subclasses `int` in Python, `parse_datetime(True)` matched `isinstance(value, (int, float))` and returned `1970-01-01T00:00:01Z` instead of `None`.
   - **Fix**: Guarded `isinstance(value, bool)` alongside empty/None inputs.
4. **Lexical tokenizer trailing punctuation & asymmetric US location aliases** (`app/search.py:15-31`)
   - **Issue**: `_TOKEN_RE` (`r"[a-z0-9][a-z0-9+#.-]*"`) captured trailing sentence periods and hyphens (`"Postgres."` -> `"postgres."`), causing exact BM25 token misses against `"postgres"`. Separately, `_LOCATION_ALIASES` mapped `"us"` to US cities/terms without mapping `"usa"` or `"united states"`.
   - **Fix**: Updated `_TOKEN_RE` to `r"[a-z0-9](?:[a-z0-9+#.-]*[a-z0-9+#])?"` (keeping `"next.js"`, `"c++"`, `"c#"`, `"full-stack"` while stripping trailing `.` and `-`) and added symmetric `"usa"` and `"united states"` entries in `_LOCATION_ALIASES`.

---

## 2. Deferred Bugs & Risks (Ranked by Severity)

### High Severity

#### H1. Deduplication legacy-row & cross-URL limitation in PostgreSQL (`PostgresJobStore`) and `.npz` cache
- **Locations**: `app/db.py:27`, `app/db.py:64-96`, `app/db.py:196-257`, `app/db.py:358-372`, `app/embeddings.py:134-168`, `app/personalization.py:26`.
- **Details**:
  - `POSTGRES_SCHEMA_SQL` (`app/db.py:27`) enforces uniqueness **only** on `url TEXT NOT NULL UNIQUE`, and `_UPSERT_SQL` (`app/db.py:64-87`) uses `ON CONFLICT (url) DO UPDATE`. While `app.dedupe.deduplicate_jobs` (`app/dedupe.py:242-297`, called from `_deduplicate_by_url` at `app/db.py:137-141` and `app/ingest.py:87`) deduplicates within each ingest batch and strips tracking parameters, **pre-existing legacy PostgreSQL rows** stored with tracking params (`?utm_source=...`, `?gh_src=...`), URL fragments, uppercase hosts, or trailing slashes will miss `ON CONFLICT (url)` on subsequent runs.
  - Consequence for legacy rows in PostgreSQL: the next ingest inserts a new `jobs` row (resetting `first_seen_at` and allocating a new `id`), while `mark_missing_inactive` (`app/db.py:89-96, 241-254`) deactivates the legacy row (`NOT (url = ANY(active_urls))`). Any `user_feedback.job_id` rows referencing the legacy `jobs.id` (`app/personalization.py:26`) remain attached to the deactivated row, and old uncanonicalized keys in `data/job_embeddings.npz` (`app/embeddings.py:151`) become orphaned cache misses triggering re-embedding.
  - Unlike `JsonJobStore.upsert_jobs` (`app/db.py:576-633`)—which indexes legacy rows by canonical URL and canonical `(company, title, location)` and guards against overwriting non-empty `description`/`location`—`_UPSERT_SQL` (`app/db.py:76-85`) cannot deduplicate across differing URLs and unconditionally overwrites `description` and `location` if a degraded scrape returns blanks.
- **Why deferred**: Fixing cleanly in PostgreSQL requires a schema migration / backfill script cleaning existing `jobs.url` values (and potentially a `canonical_key` index), outside safe non-DB changes.

#### H2. Per-request DDL (`ensure_schema`) and unpooled Redis `PING` on HTTP requests
- **Locations**: `app/api.py:90-112`, `app/db.py:697-711`, `app/memory.py:218-225, 278-304`, `app/personalization.py:86-91, 191-202`.
- **Details**:
  - `get_store_dep`, `get_pref_store_dep`, `get_session_store_dep`, and `get_feedback_store_dep` execute `get_job_store`, `get_preference_store`, `get_session_store`, and `get_feedback_store` **on every HTTP request**.
  - Under live Postgres/Redis, every `/jobs/search` or `/chat` request opens fresh connections and runs `CREATE EXTENSION IF NOT EXISTS vector` / `CREATE TABLE IF NOT EXISTS` / `CREATE INDEX IF NOT EXISTS` DDL or creates an unclosed `redis.from_url(...)` client and calls `PING` (`app/memory.py:219, 299`). When Postgres/Redis is unreachable or slow to reject TCP connections, every request blocks up to 2–3s per store before falling back.
  - Additionally, `POSTGRES_FEEDBACK_SCHEMA_SQL` (`app/personalization.py:26`) has `REFERENCES jobs(id) ON DELETE CASCADE`, so calling `PostgresFeedbackStore.ensure_schema()` before `PostgresJobStore.ensure_schema()` on an empty database fails.
- **Why deferred**: Needs FastAPI `lifespan` initialization and shared connection pool management across stores.

#### H3. Unauthenticated endpoints combined with shared hardcoded web `USER_ID` / `SESSION_ID`
- **Locations**: `app/api.py:161-167, 274-348`, `frontend/app/page.tsx:15-16`.
- **Details**:
  - `POST /chat`, `POST /feedback`, `GET/PUT /preferences/{user_id}`, and `GET /sessions/{session_id}` have no authentication or per-user authorization, while CORS configures `allow_credentials=True` alongside wildcard `allow_methods=["*"]` and `allow_headers=["*"]` (`app/api.py:161-167`).
  - `frontend/app/page.tsx:15-16` hardcodes `USER_ID = "web-user"` and `SESSION_ID = "web-session-1"`, so concurrent users in a shared deployment read/overwrite each other's saved preferences, Redis conversation history, and Rocchio personalization signals.
- **Why deferred**: Requires auth/session identity design across frontend and backend.

#### H4. Non-atomic read-modify-write races in `RedisSessionStore` and JSON/memory fallbacks
- **Locations**: `app/memory.py:238-245`, `app/memory.py:251-275`, `app/db.py:567-675`, `app/memory.py:195-210`, `app/personalization.py:174-188`.
- **Details**:
  - `RedisSessionStore.append_messages` (`app/memory.py:238-245`) performs a non-atomic `GET -> JSON append -> SET`, so concurrent `/chat` requests for the same `session_id` drop messages.
  - All endpoints in `app/api.py:169-348` are synchronous `def` handlers executing concurrently in AnyIO worker threads, but `JsonJobStore`, `JsonPreferenceStore`, `JsonFeedbackStore`, and the module-level `_IN_MEMORY_SESSIONS` singleton (`app/memory.py:275`) have no `threading.Lock` synchronization, and `_IN_MEMORY_SESSIONS` never expires old sessions.
- **Why deferred**: Requires Redis `RPUSH`/`LTRIM` migration + locking/TTL architecture across stores.

#### H5. PostgreSQL vs JSON hybrid search parity & scaling gaps
- **Locations**: `app/db.py:394-501`, `app/search.py:246-321`, `app/db.py:677-683`.
- **Details**:
  - `PostgresJobStore.hybrid_search` (`app/db.py:429-432, 481-486`) uses `websearch_to_tsquery('english', %(query)s)` (`AND` semantics across all query tokens), whereas `app/search.py:123-190` (`lexical_search_jobs`) scores partial term matches via BM25. A query such as `"python backend fastapi"` drops any job in PostgreSQL FTS that omits even one token.
  - Pre-filtering inside `WITH filtered AS (...)` (`app/db.py:421-444`) with `location ~*` regex / `ILIKE` can bypass or degrade `idx_jobs_embedding_hnsw` vector index scans *(untested against live Postgres)*.
  - Score scale differs across fallback branches (`app/search.py:289-321` and `app/db.py:446-489`): fused RRF scores (~`0.01–0.11`) vs raw cosine similarity (`0..1`) vs lexical-only weighted reciprocal rank (`lexical_weight / (rrf_k + rank)`).
  - In JSON fallback mode, `JsonJobStore.list_jobs` (`app/db.py:677-683`, called on every search/list/personalization request) re-reads and Pydantic-validates the entire `jobs.json` file from disk on every request.
- **Why deferred**: Requires SQL query redesign (`OR`/ranked tsquery + HNSW testing against live Postgres) and optional in-memory JSON read caching.

---

### Medium Severity

#### M1. Live OpenAI tool-calling edge cases, strict schema numeric bounds, and dead `ANTHROPIC_API_KEY` config
- **Locations**: `app/agent.py:32, 40, 170-175, 448-468, 517-569, 595`, `.env.example:25-28`, `app/config.py:31-34`.
- **Details**:
  - Even with `"required"` fixed in `_strict_tool_schema`, `SearchJobsToolInput.limit` (`ge=1, le=20` -> `minimum`/`maximum`) and `GetJobDetailsToolInput.job_id` (`ge=1` -> `minimum`) emit JSON Schema numeric constraints (`app/agent.py:32, 40`) that OpenAI's strict structured-output validator can reject on live calls *(untested without an API key)*.
  - `_run_openai_agent` (`app/agent.py:540-569`) returns literal `"Completed tool execution."` if all 4 iterations execute tool calls without a final text turn, and does not handle `ValidationError` or HTTP errors gracefully (propagating raw 500s on `/chat`).
  - `run_chat_turn` (`app/agent.py:595`) only checks `cfg.llm_provider.lower() == "openai"`; `ANTHROPIC_API_KEY` in `app/config.py:34` and `.env.example:28` is unused and silently runs `_run_mock_planner`.
  - `SiftToolExecutor.execute("search_jobs")` (`app/agent.py:172-173`) only reads `prefs.preferred_locations[0]`, silently ignoring any remaining saved preferred locations, and does not offer a way to relax saved `company_type` without resetting preferences.
  - `_run_mock_planner` (`app/agent.py:448-468`) checks `"exclude" in low` despite `_EXCLUDE_COMPANY_RE` matching `exclude|skip|hide|avoid`, and overwrites `preferred_roles` / `preferred_locations` instead of merging incrementally.

#### M2. Rocchio personalization per-job event amplification and partial Postgres fallback
- **Locations**: `app/personalization.py:266-300, 331-361`.
- **Details**:
  - `_resolve_job_vectors` (`app/personalization.py:272-275`) returns immediately whenever `PostgresJobStore.get_embeddings_by_ids` returns at least one vector, skipping runtime embedding fallback for other feedback `job_id`s whose `embedding` column is still `NULL`.
  - `personalize_query_vector` (`app/personalization.py:331-360`) feeds up to 50 raw events into `_weighted_centroid` without deduplicating or capping repeated clicks on the same `job_id`.

#### M3. Multi-board `mark_missing_inactive` scoping and HTTP 429 `Retry-After` handling
- **Locations**: `app/ingest.py:59-100`, `app/fetchers/base.py:83-96`.
- **Details**:
  - `run_ingest` invokes `mark_missing_inactive(company=company.name, source=company.source, ...)` inside the per-company loop. If multiple boards in `companies.yaml` ever shared the same `(company.name, company.source)`, the later entry would deactivate jobs inserted by the earlier entry.
  - `fetch_json_with_retry` (`app/fetchers/base.py:88-94`) uses fixed exponential backoff on HTTP `429` without reading the server's `Retry-After` header.

#### M4. Frontend chat/search state desync, modal accessibility, and Next.js build-time API URL
- **Locations**: `frontend/app/page.tsx:205-242, 428-452`, `frontend/Dockerfile:8-9`, `docker-compose.yml:86-90`.
- **Details**:
  - When `/chat` returns job results (`frontend/app/page.tsx:230-237`), `setPersonalized(false)` is not called, leaving any previous `"Rocchio Personalized"` pill visible; additionally, `data.jobs.length > 0` prevents clearing stale search cards when chat finds `0` jobs, and chat errors (`line 239`) only update the banner after already clearing `chatInput` (`line 206`).
  - The detail modal (`frontend/app/page.tsx:428-452`) lacks `Escape` key handling and ARIA dialog attributes (`role="dialog"`, `aria-modal="true"`).
  - `NEXT_PUBLIC_API_URL` is inlined during `npm run build` (`frontend/Dockerfile:8-9`), so changing runtime `environment:` in `docker-compose.yml:90` without passing `--build-arg NEXT_PUBLIC_API_URL=...` does not change client API calls.

#### M5. Role filter GRC/compliance exclusions and live eval runner gap
- **Locations**: `app/filters.py:7-58`, `evals/ranking_cases.py:37-44`, `evals/run_evals.py:130-161`, `evals/RESULTS.md:45-47`.
- **Details**:
  - `_INCLUDE_TITLE_PATTERNS` (`app/filters.py:52`) includes `\bsecurity\b`, while `_EXCLUDE_TITLE_PATTERNS` (`app/filters.py:7-35`) lacks non-engineering GRC/compliance titles (`grc`, `compliance`, `sox`, `governance`), which are explicitly penalized in `evals/ranking_cases.py:37-44`.
  - `evals/run_evals.py:153-160` hardcodes `llm_provider="mock", openai_api_key=""` and does not capture per-case latencies (`time.perf_counter()`), so `evals/RESULTS.md` remains an unmeasured template until `--live` support and an API key are added.

---

### Low Severity

- **Uncapped negative `limit` in `PostgresJobStore.list_jobs`** (`app/db.py:262`): Direct Python callers passing `limit=-1` generate `LIMIT -1`, which PostgreSQL rejects at runtime (HTTP routes validate `ge=1`).
- **Location query granularity** (`app/search.py:27-50`): Compound filter inputs like `location="Bengaluru, India"` match literally rather than splitting tokens/aliases (`"India"` matches `"Bengaluru"` via aliases, not the reverse when comma-joined).
- **UI message keys** (`frontend/app/page.tsx:279-280`): Uses array index `idx` as React key for chat messages.
- **Test client deprecation warning** (`app/api.py`, observed in pytest output): `starlette.testclient` emits `StarletteDeprecationWarning: Using httpx with starlette.testclient is deprecated; install httpx2 instead`.
