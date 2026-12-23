# Sift Codebase Bug & Risk Review

> Review scope: Static code inspection of `app/`, `evals/`, `frontend/`, `docker-compose.yml`, and `tests/` across branches `agent/sift-readme-review`, `agent/sift-bugfix`, and `agent/frontend-tests-bugfix`. Live PostgreSQL, Redis, Docker Compose, and live OpenAI API execution were **not** run in this environment; database/Redis/OpenAI findings are verified against source inspection and unit mocks where noted.

---

## 1. Fixed Bugs (Verified with Unit Tests)

### From `agent/sift-readme-review` (`fc22cd0`)
1. **Unclosed `np.load` file handle in `load_embedding_cache`** (`app/embeddings.py`) — Wrapped in `with np.load(...) as data:` to prevent descriptor leaks and Windows replacement locks.
2. **OpenAI `strict: true` tool schemas missing defaulted fields in `required`** (`app/agent.py`) — Set `schema["required"] = list(schema.get("properties", {}).keys())` in `_strict_tool_schema`.
3. **`parse_datetime` accepted booleans as epoch seconds** (`app/fetchers/base.py`) — Rejected `isinstance(value, bool)` cleanly.
4. **Lexical tokenizer trailing punctuation & asymmetric US location aliases** (`app/search.py`) — Updated `_TOKEN_RE` to strip trailing `.`/`-` while preserving `"next.js"`, `"c++"`, `"c#"`, `"full-stack"`, and added symmetric `"usa"` / `"united states"` aliases.

### From `agent/sift-bugfix` (`8454225`)
5. **H1 (Partial Fix — Legacy-row & completeness guards without DDL migration)** (`app/db.py`, `app/embeddings.py`) — Preserves non-empty `description`/`location` in Postgres `_UPSERT_SQL`/`_UPDATE_BY_ID_SQL`; updates legacy uncanonicalized URLs or canonical `(company, title, location)` rows in place by `id`; compares canonical active URLs in `mark_missing_inactive`; migrates legacy `.npz` keys without re-embedding.
6. **H2 (Fixed at App Dependency Layer)** (`app/api.py`) — Caches resolved stores on `application.state` under a lock keyed by active `Settings`.
7. **H3 (Fixed Safe Auth / CORS / Session Isolation)** (`app/config.py`, `.env.example`, `app/api.py`, `app/memory.py`, `app/agent.py`, `frontend/app/page.tsx`) — Optional `API_AUTH_TOKEN` constant-time Bearer/`X-API-Key` guard, explicit CORS (`allow_credentials=False`), `X-Sift-User-Id` mismatch `403`, session owner binding (`SessionOwnershipError` → `403`), and per-browser/per-tab frontend IDs with `"New chat"`.
8. **H4 (Fixed Concurrency Locks & Atomic Redis)** (`app/locks.py`, `app/db.py`, `app/memory.py`, `app/personalization.py`, `app/embeddings.py`) — Per-path `threading.RLock`, unique `tempfile.mkstemp(..., suffix=".tmp.npz")`, atomic Redis `pipeline(transaction=True)` (`RPUSH` + `LTRIM` + `EXPIRE`) + `SET ... NX EX` owner key, and thread-safe TTL-bounded `InMemorySessionStore`.
9. **M2 (Partial Fix — Rocchio PG subset fallback)** (`app/personalization.py`) — Falls back for `job_id`s missing from PostgreSQL embeddings instead of returning early.
10. **M4 (Partial Fix — Frontend chat/search state sync)** (`frontend/app/page.tsx`) — Resets `personalized` badge when chat updates results and clears stale cards when `search_jobs`/`get_job_details` returns 0 jobs.
11. **M5 (Partial Fix — Eval `--live` latency harness)** (`evals/run_evals.py`, `evals/RESULTS.md`) — Added `--live`, `--live-embedder`, and `--write-results` with per-case `time.perf_counter()` timing (`mean` / `median` p50 / `p95` ms). Refuses `--live` without credentials and refuses writing mock results.

### From `agent/frontend-tests-bugfix` (current branch)
12. **Windows transient `PermissionError` on concurrent `os.replace`** (`app/locks.py`, `app/db.py`, `app/memory.py`, `app/personalization.py`, `app/embeddings.py`) — Added `atomic_replace()` with bounded retries on `PermissionError` (caught by the new concurrent JSON store regression test on Windows).
13. **M1 (Partial Fix — OpenAI tool error recovery, max-round finalization & mock exclusion aliases)** (`app/agent.py`) — `_run_openai_agent` catches `(ValidationError, ValueError, json.JSONDecodeError)` returning `{"error": ...}` to the model and issues one final `tool_choice="none"` completion after 4 tool iterations; `_run_mock_planner` handles `avoid`/`skip`/`hide` alongside `exclude`.
14. **M2 (Fixed — Rocchio per-job click capping & newest polarity)** (`app/personalization.py`) — Aggregates events per `job_id` keeping newest polarity and capping cumulative weight at `3.0` so repeated clicks cannot dominate the centroid.
15. **M3 (Fixed — Multi-board `mark_missing_inactive` & HTTP 429 `Retry-After`)** (`app/ingest.py`, `app/fetchers/base.py`) — Groups `active_urls` per `(company.name, company.source)` before calling `mark_missing_inactive`; `fetch_json_with_retry` honors bounded numeric `Retry-After` headers on HTTP `429`.
16. **M4 (Fixed — Frontend modal accessibility & stable message keys)** (`frontend/app/page.tsx`, `frontend/app/components/JobCard.tsx`, `frontend/app/lib.ts`) — Added `Escape` dismissal and `role="dialog"` / `aria-modal="true"` / `aria-labelledby` on the detail modal, switched chat message keys from array index to stable `msg.id`, and extracted pure helpers + `JobCard` with `node:test` unit tests.
17. **M5 (Fixed — Role filter GRC/compliance exclusions)** (`app/filters.py`) — Added `\b(?:grc|compliance|sox|governance|controls?\s+specialist)\b` to `_EXCLUDE_TITLE_PATTERNS` while keeping real security engineering roles.
18. **Low (Fixed — Negative `limit` guard)** (`app/db.py`) — `PostgresJobStore.list_jobs` rejects `limit < 0` with `ValueError`.

---

## 2. Deferred Bugs & Risks (Ranked by Severity)

### High Severity
- **H1-deferred. PostgreSQL canonical unique constraint & historical backfill**: `POSTGRES_SCHEMA_SQL` (`app/db.py`) still enforces `UNIQUE` only on `url`. Requires a one-time DB migration/backfill.
- **H2-deferred. Database connection pooling & DDL ordering**: Postgres stores still open short-lived connections per call instead of `psycopg_pool`, and `POSTGRES_FEEDBACK_SCHEMA_SQL` (`REFERENCES jobs(id)`) must run after `PostgresJobStore.ensure_schema()` on fresh databases.
- **H3-deferred. Full user authentication**: Without a `users` table/identity provider, `X-Sift-User-Id` prevents naive cross-user mismatches when supplied rather than providing cryptographic multi-tenant accounts (pair with `API_AUTH_TOKEN` or an auth gateway in shared deployments).
- **H5. PostgreSQL vs JSON hybrid search parity & scaling**: `PostgresJobStore.hybrid_search` uses `websearch_to_tsquery` (`AND` semantics) vs partial-match BM25 in `app/search.py`; pre-filtering CTEs can inhibit HNSW scans depending on selectivity; score scales differ across hybrid/vector/lexical branches; `JsonJobStore.list_jobs` re-reads the full JSON file on every search.

### Medium Severity
- **M1-deferred. Live OpenAI strict schema numeric bounds & unused `ANTHROPIC_API_KEY`**: Verify `minimum`/`maximum` JSON Schema constraints against live OpenAI strict mode once a key is configured; `ANTHROPIC_API_KEY` remains unused dead config; `search_jobs` still reads only `preferred_locations[0]`.
- **M4-deferred. Build-time `NEXT_PUBLIC_API_URL`**: Next.js inlines `NEXT_PUBLIC_API_URL` at Docker build time (`frontend/Dockerfile`).

### Low Severity
- Compound location strings like `"Bengaluru, India"` match literally rather than splitting aliases (`app/search.py`).
- `starlette.testclient` emits `StarletteDeprecationWarning` regarding `httpx`.
