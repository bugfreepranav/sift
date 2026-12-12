# Sift — Morning Progress Report

> Updated after **Stage 8 (All 8 Stages Complete)**. Docker, PostgreSQL, Redis, live LLM calls, and browser E2E remain **UNTESTED** because Docker/PostgreSQL/Redis and an LLM API key are absent on this machine.

## Environment Status
- **Python**: `3.13.9` (`.venv` created inside repo)
- **Node.js / npm**: `v24.22.1` / `11.19.1`
- **Docker / PostgreSQL / Redis**: Not installed locally — full PostgreSQL (`pgvector`) code and `docker-compose.yml` are implemented and marked **UNTESTED** against a live container; local runtime uses the `data/jobs.json` fallback as requested.

---

## Stage 1 — Job Collection Pipeline (DONE — local JSON fallback verified; Postgres live connection UNTESTED)

### What Was Built
- `app/fetchers/` (`base.py`, `greenhouse.py`, `lever.py`, `ashby.py`) — Public ATS API fetchers with bounded retries, timeouts, polite delays, HTML entity unescaping + tag stripping, remote detection, and datetime normalization.
- `app/models.py` & `app/config.py` — Pydantic v2 schemas and `.env` settings loader (`.env.example` committed; `.env` kept untracked).
- `app/filters.py` — Tech role filter keeping software, SDE, data, ML/AI, DevOps/SRE, security, QA, and technical staff roles while excluding sales, HR/recruiting, finance, legal, marketing, and non-software engineering.
- `app/db.py` — PostgreSQL + `pgvector` schema and URL-based upsert / safe inactive marking (`PostgresJobStore`, **UNTESTED** without Docker/Postgres) plus atomic local JSON store (`JsonJobStore` writing `data/jobs.json`).
- `app/ingest.py` — Orchestrator (`python -m app.ingest`) that isolates company failures and marks missing jobs inactive only when a company's board fetch succeeded.
- `config/companies.yaml` — 34 live-verified companies across Greenhouse (12), Lever (6), and Ashby (16), including startups and companies hiring in India or remotely (28 startups, 6 large).
- `tests/` — Real sample fixtures in `tests/fixtures/` and 33 unit/pipeline tests covering parsing, filtering, duplicate URLs, retries, failure isolation, and inactive marking.
- `docker-compose.yml`, `requirements.txt` (pinned `==`), `AGENTS.md`, `README.md`.

### Commands Run & Observed Results
1. `.\.venv\Scripts\python.exe -m pytest -q` -> **33 passed in 1.85s**
2. `.\.venv\Scripts\python.exe -m app.ingest` (live run against all 34 boards):
   - Companies attempted: **34** | Succeeded: **34** | Failed: **0**
   - Raw jobs fetched: **4,864**
   - Tech roles kept (active in `data/jobs.json`): **2,049** (excluded: **2,815**)
   - By source: Greenhouse **1,433**, Ashby **398**, Lever **218**
   - By company type: Startup **949**, Large **1,100**
   - Remote roles: **515** | India-location roles: **147**
   - Second run verified idempotent upsert (`updated: 2049`, `inserted: 0`) and deactivated 41 filtered-out roles (`deactivated: 41`).

### Failures / Untested Items
- **0** fetcher failures during live ingestion.
- **PostgreSQL live execution (`PostgresJobStore`)**: **UNTESTED** (Docker and local PostgreSQL are not installed).

### Your Next Steps (when ready to run with Docker)
1. Install/start Docker Desktop, then run `docker compose up -d db`.
2. Set `USE_JSON_FALLBACK=false` in `.env`, run `python -m app.ingest`, and run `python -m app.embeddings` to populate PostgreSQL + pgvector.

---

## Stage 2 — Hybrid Search (DONE — local BGE embeddings + BM25/cosine RRF verified; Postgres tsvector/HNSW query execution UNTESTED)

### What Was Built
- `app/embeddings.py` — Free local CPU embedder (`BAAI/bge-small-en-v1.5`, 384 dims via `fastembed` / ONNX Runtime cached in `.cache/fastembed`), plus incremental `data/job_embeddings.npz` cache and `python -m app.embeddings` CLI.
- `app/db.py` — Extended PostgreSQL DDL with `search_tsv` (`tsvector` generated column + `GIN` index), `embedding vector(384)` (`HNSW` cosine index), and `PostgresJobStore.hybrid_search` combining `ts_rank_cd` and `embedding <=> query_vec` via Reciprocal Rank Fusion (`1 / (k + rank)`, **UNTESTED** live without Postgres).
- `app/search.py` — `reciprocal_rank_fusion`, weighted BM25 lexical scorer + cosine vector scorer for `JsonJobStore`, structured filters (`remote`, `company_type`, `source`, `location` with India/Bengaluru aliases, `company`), and unified `hybrid_search()`.
- `tests/test_search.py` — 5 new tests covering RRF scoring, BM25 ranking, filtered hybrid search, Postgres DDL verification, and live 384-d `BAAI/bge-small-en-v1.5` embeddings.

### Commands Run & Observed Results
1. `.\.venv\Scripts\python.exe -m pytest -v` -> **38 passed in 9.81s**
2. `.\.venv\Scripts\python.exe -m app.embeddings` -> **Indexed 2,049 jobs** locally into `data/job_embeddings.npz` using `BAAI/bge-small-en-v1.5`.
3. Live hybrid search verification against 2,049 jobs:
   - `"backend python distributed systems"` (`location="India"`, `company_type="startup"`) -> Top results: Sarvam AI SDE 2/3 roles in Bengaluru.
   - `"machine learning LLM inference"` (`remote=True`) -> Top results: Perplexity Machine Learning Engineer roles.

### Failures / Untested Items
- **PostgreSQL `tsvector` + `GIN` and `pgvector` + `HNSW` live query execution**: **UNTESTED** (Docker/PostgreSQL not installed locally; DDL and parameterized queries verified statically).

---

## Stage 3 — FastAPI Endpoints (DONE — verified via TestClient on unit fixtures and live 2,049 jobs)

### What Was Built
- `app/api.py` — FastAPI app with `GET /health`, `GET /jobs` (paginated + filtered), `GET /jobs/search` and `POST /jobs/search` (hybrid RRF search), and `GET /jobs/{job_id}` (job details / 404), plus CORS for `localhost:3000`.
- `tests/test_api.py` — 4 API tests verifying health, filtering, GET/POST hybrid search, 404 handling, and query limit validation.

### Commands Run & Observed Results
1. `.\.venv\Scripts\python.exe -m pytest -v` -> **42 passed in 3.34s**
2. Live FastAPI `TestClient` smoke test against 2,049 indexed jobs:
   - `GET /health` -> `{'status': 'ok', 'storage_backend': 'json', 'active_jobs': 2049}`
   - `GET /jobs/search?q=backend+python&location=India&limit=2` -> Top result ID `933` (`Databricks - Sr Software Engineer - Agentic Applications (Full Stack)`), fetched details via `GET /jobs/933`.

### Failures / Untested Items
- None for FastAPI endpoints against local JSON store (`PostgresJobStore` backend remains **UNTESTED** without Docker/Postgres).

---

## Stage 4 — Chat Agent & Dual-Tier Memory (DONE — tested with mock planner + local fallbacks; live Postgres/Redis/OpenAI UNTESTED)

### What Was Built
- `app/memory.py` — `PostgresPreferenceStore` (`user_preferences` table) with `JsonPreferenceStore` fallback for lasting constraints, and `RedisSessionStore` (`sift:session:{id}` with TTL) with `InMemorySessionStore` fallback for session context.
- `app/agent.py` — Pydantic v2 strict tool schemas (`ConfigDict(strict=True, extra="forbid")`) for `search_jobs`, `get_job_details`, `save_preferences`, and `get_preferences`, plus `SiftToolExecutor`, OpenAI tool-calling client (reads `OPENAI_API_KEY` from `.env`), and deterministic `MockAgentPlanner` (`is_mock=True`) when no API key is configured.
- `app/api.py` — Added `POST /chat`, `GET/PUT /preferences/{user_id}`, and `GET /sessions/{session_id}`.
- `tests/test_agent.py` — 5 tests covering strict Pydantic v2 validation, cross-session preference persistence, session follow-up context, company exclusions, and FastAPI chat/memory routes.

### Commands Run & Observed Results
1. `.\.venv\Scripts\python.exe -m pytest -v` -> **47 passed in 3.67s**
2. Live mock-agent `/chat` smoke checks against 2,049 jobs:
   - `"Find Python backend roles at startups in India"` -> 5 results (top: Sarvam AI SDE 2/3 in Bengaluru).
   - `"Find remote startup ML roles"` -> 5 results (Grafana Labs, Neon).

### Failures / Untested Items
- **Mock planner only**: `OPENAI_API_KEY` is unset, so agent reasoning ran with `MockAgentPlanner` (`is_mock=True`); live OpenAI tool-calling is **UNTESTED**.
- **Redis (`RedisSessionStore`) & PostgreSQL (`PostgresPreferenceStore`) live connections**: **UNTESTED** (Docker/Redis/PostgreSQL not installed locally).

---

## Stage 5 — Eval Suite & GitHub Actions CI (DONE — mock planner eval only, NOT live LLM accuracy)

### What Was Built
- `evals/cases.py` — 55 deterministic eval cases across 4 categories: hybrid search (`20`), agent tool routing (`15`), lasting & session memory (`10`), and filtering edge cases (`10`).
- `evals/run_evals.py` — Eval runner (`python -m evals.run_evals`) explicitly labeling results as `MOCK_AGENT_EVAL (mock planner, NOT live LLM accuracy)` with `live_llm_accuracy_measured: false`.
- `tests/test_evals.py` — Pytest check verifying >= 50 cases and mock labeling.
- `.github/workflows/ci.yml` — GitHub Actions workflow running `pytest -v` and `python -m evals.run_evals` on push/PR.

### Commands Run & Observed Results
1. `.\.venv\Scripts\python.exe -m evals.run_evals` -> **Mock eval (NOT real LLM accuracy): 55 / 55 passed (`pass_rate: 1.0`, `live_llm_accuracy_measured: false`)**.
2. `.\.venv\Scripts\python.exe -m pytest -v` -> **48 passed in 3.77s**.

### Failures / Untested Items
- **Live LLM eval accuracy**: **UNTESTED** (`OPENAI_API_KEY` not set; eval numbers measure mock tool routing, hybrid search, strict schemas, and memory only).
- **GitHub Actions CI remote runner**: Workflow YAML added locally; not pushed (`git push` prohibited by safety rules), so GitHub-hosted runner execution is **UNTESTED**.

---

## Stage 6 — Rocchio Personalization (DONE — local JSON store verified; Postgres `user_feedback` table UNTESTED)

### What Was Built
- `app/personalization.py` — Rocchio query vector updates ($q' = \alpha q + \beta D^+ - \gamma D^-$) weighted by click, save, dismiss, and log-scaled dwell time (short < 5s bounces act as negative feedback), backed by `PostgresFeedbackStore` (`user_feedback` table) + `JsonFeedbackStore` (`data/user_feedback.json`).
- `app/api.py` & `app/agent.py` — Added `POST /feedback`, `GET /feedback/{user_id}`, and `user_id`-aware Rocchio re-ranking across `/jobs/search` and `/chat`.
- `tests/test_personalization.py` — 4 tests verifying dwell weighting, Rocchio vector shift, FastAPI `/feedback` + personalized search integration, and Postgres DDL.

### Commands Run & Observed Results
1. `.\.venv\Scripts\python.exe -m pytest -v` -> **52 passed in 20.49s**
2. `.\.venv\Scripts\python.exe -m evals.run_evals` -> **Mock eval: 55 / 55 passed (`pass_rate: 1.0`)**.

### Failures / Untested Items
- **PostgreSQL `user_feedback` persistence**: **UNTESTED** (Docker/PostgreSQL not installed locally).

---

## Stage 7 — Next.js Chat & Job List Page (DONE — `next build` & `tsc --noEmit` verified; live browser E2E against running servers UNTESTED)

### What Was Built
- `frontend/package.json` — Pinned exact Next.js `16.5.1`, React `19.3.1`, React-DOM `19.3.1`, and TypeScript `5.9.3` versions (`package-lock.json` generated).
- `frontend/next.config.mjs` — Configured `output: "standalone"` for containerized deployment.
- `frontend/app/page.tsx`, `layout.tsx`, `globals.css`, `types.ts` — Interactive two-pane UI with job agent chat (showing saved constraints and explicit `Mock LLM Mode` badge), hybrid search + filters, job detail modal, and click/dwell/like/dismiss telemetry wired to `POST /feedback`.
- `.github/workflows/ci.yml` — Added `frontend-build` job (`npm ci`, `npm run build`, `npm run typecheck`).

### Commands Run & Observed Results
1. `Set-Location frontend; npm install` -> Added 28 packages, 0 vulnerabilities.
2. `npm run build` -> **Compiled and prerendered cleanly (`Next.js 16.5.1 Turbopack`, `/` static route)**.
3. `npm run typecheck` (`tsc --noEmit`) -> **0 errors**.

### Failures / Untested Items
- **Interactive browser UI rendering & live fetch against Uvicorn**: **UNTESTED** (static production build and TypeScript check passed; interactive browser session was not launched).

---

## Stage 8 — Full Docker Compose & Deployment Guide (DONE — YAML & configs validated; Docker build/runtime UNTESTED)

### What Was Built
- `Dockerfile` & `.dockerignore` — Python 3.13 backend image for FastAPI (`api`) and ingestion/indexing (`ingest`).
- `frontend/Dockerfile` & `frontend/.dockerignore` — Multi-stage Node 24 standalone Next.js production image.
- `docker-compose.yml` — Orchestrates all 5 services (`db` with `pgvector:pg16`, `redis:7-alpine`, `api`, `ingest` profile, and `frontend`), with healthchecks and named volumes (`pgdata`, `redisdata`, `fastembed_cache`).
- `app/api.py` & `app/config.py` — Configurable `CORS_ORIGINS` via `.env`.
- `DEPLOYMENT.md` & `README.md` — Docker Compose startup, local fallback dev instructions, and production deployment checklist (not deployed).
- `tests/test_config_compose.py` — Verifies pinned versions in `requirements.txt` and `frontend/package.json`, valid `docker-compose.yml` services, and `config/companies.yaml` loading.

### Final Verification Commands Run
1. `.\.venv\Scripts\python.exe -m pytest -v` -> **56 passed in 20.64s**
2. `.\.venv\Scripts\python.exe -m evals.run_evals` -> **Mock eval (NOT real LLM accuracy): 55 / 55 passed (`pass_rate: 1.0`, `live_llm_accuracy_measured: false`)**
3. `cd frontend; npm run typecheck` -> **0 errors**
4. `cd frontend; npm run build` -> **Next.js 16.5.1 production build succeeded**

### Summary of Untested Integrations
- **Docker / Docker Compose builds & container networking**: **UNTESTED** (Docker not installed).
- **Live PostgreSQL (`pgvector` HNSW, `tsvector` GIN, `user_preferences`, `user_feedback`)**: **UNTESTED** (PostgreSQL not installed).
- **Live Redis (`RedisSessionStore`)**: **UNTESTED** (Redis not installed).
- **Live OpenAI LLM tool-calling (`_run_openai_agent`)**: **UNTESTED** (`OPENAI_API_KEY` not provided).
- **GitHub Actions remote runner & live browser E2E**: **UNTESTED** (no `git push`, no live browser launch).

### Your Next Steps
1. To run immediately without Docker (using the 2,049 jobs already saved in `data/jobs.json` and vectors in `data/job_embeddings.npz`):
   - Terminal 1: `.\.venv\Scripts\uvicorn.exe app.api:app --reload`
   - Terminal 2: `cd frontend; npm run dev`
   - Open `http://localhost:3000`.
2. To run the full PostgreSQL + Redis + Docker stack:
   - Install/start Docker Desktop, then run `docker compose up -d --build` and `docker compose --profile ingest run --rm ingest`.
3. To enable real LLM reasoning instead of the mock planner:
   - Add `OPENAI_API_KEY=...` and set `LLM_PROVIDER=openai` in `.env`.
