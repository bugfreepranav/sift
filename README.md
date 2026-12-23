# Sift

Sift is a tech job-matching platform prioritising startups and India/remote software, data, ML, infrastructure, security, and QA roles.

---

## Architecture

- **Stage 1 — Ingestion, Filtering & Deduplication**
  - [`app/fetchers/`](app/fetchers/) (`base.py`, `greenhouse.py`, `lever.py`, `ashby.py`) — Public ATS JSON API fetchers with timeouts, retries/backoff, polite delays, HTML entity unescaping + tag stripping, remote detection, datetime normalization, URL canonicalization, and `external_id` extraction.
  - [`app/filters.py`](app/filters.py) — Tech role filter (`is_tech_role`, `filter_tech_jobs`) keeping engineering/data/ML/DevOps/security/QA roles and excluding sales, HR/recruiting, finance, legal, marketing, and non-software hardware engineering.
  - [`app/dedupe.py`](app/dedupe.py) — Canonical key normalization (`company + title + location`, normalized URL without tracking params, and `(source, company, external_id)`) plus completeness/recency winner selection (`deduplicate_jobs`).
  - [`app/ingest.py`](app/ingest.py) — Collection CLI (`python -m app.ingest`) using [`config/companies.yaml`](config/companies.yaml) (**34** companies: 12 Greenhouse, 6 Lever, 16 Ashby; 28 startups, 6 large), isolating board failures and marking missing jobs inactive only when their board fetch succeeded.
- **Stage 2 — Local Embeddings & Hybrid Search**
  - [`app/embeddings.py`](app/embeddings.py) — Local CPU embeddings via `fastembed` (`Embedder`, `LocalEmbedder`, `python -m app.embeddings`) stored in PostgreSQL `vector` column or incremental `.npz` cache.
  - [`app/db.py`](app/db.py) — Dual storage backends (`JobStore`): `PostgresJobStore` (`pgvector` HNSW cosine index + generated `tsvector` GIN index) and atomic JSON fallback `JsonJobStore`.
  - [`app/search.py`](app/search.py) — Hybrid search combining field-weighted BM25 (`lexical_search_jobs`) and cosine similarity (`vector_search_jobs`) merged with weighted Reciprocal Rank Fusion (`reciprocal_rank_fusion`, `rrf_k=20`, `lexical_weight=1.3`) plus whole-word location alias filters (`build_location_pattern`, `build_postgres_location_regex`).
- **Stage 3 — FastAPI Backend**
  - [`app/api.py`](app/api.py) — REST API exposing:
    - `GET /health`
    - `GET /jobs`, `GET /jobs/{job_id}`
    - `GET /jobs/search`, `POST /jobs/search`
    - `POST /chat`
    - `POST /feedback`, `GET /feedback/{user_id}`
    - `GET /preferences/{user_id}`, `PUT /preferences/{user_id}`
    - `GET /sessions/{session_id}`
- **Stage 4 — Chat Agent & Dual-Tier Memory**
  - [`app/agent.py`](app/agent.py) — Strict Pydantic v2 tool schemas (`SearchJobsToolInput`, `GetJobDetailsToolInput`, `SavePreferencesToolInput`, `GetPreferencesToolInput`) executed by `SiftToolExecutor`; routes to OpenAI Chat Completions when OpenAI credentials are active, or `_run_mock_planner` (`is_mock=True`) otherwise.
  - [`app/memory.py`](app/memory.py) — Lasting user constraints (`PostgresPreferenceStore` / `JsonPreferenceStore`) and bounded short-term conversation history (`RedisSessionStore` / `InMemorySessionStore`).
- **Stage 5 — Evaluations & CI**
  - [`evals/`](evals/) (`cases.py`, `run_evals.py`, `ranking_cases.py`, `ranking_report.py`, [`RESULTS.md`](evals/RESULTS.md)) — 55-case agent/search/memory/edge suite and 12-query Precision@10 ranking evaluation helper.
  - [`.github/workflows/ci.yml`](.github/workflows/ci.yml) — GitHub Actions workflow running backend `pytest`, the 55-case mock eval suite, and Next.js build/typecheck checks.
- **Stage 6 — Rocchio Personalization**
  - [`app/personalization.py`](app/personalization.py) — Rocchio query vector updates ($q' = \alpha q + \beta D^+ - \gamma D^-$) driven by `click`, `dwell`, `save`, and `dismiss` events (`PostgresFeedbackStore` / `JsonFeedbackStore`).
- **Stage 7 — Next.js Frontend**
  - [`frontend/`](frontend/) — Next.js App Router (`frontend/app/page.tsx`) providing debounced hybrid search, filters, job detail modal, chat assistant (with `Mock LLM Mode` indicator), saved constraint display, and click/dwell/save/dismiss feedback.
- **Stage 8 — Containerization & Review Docs**
  - [`Dockerfile`](Dockerfile), [`frontend/Dockerfile`](frontend/Dockerfile), [`docker-compose.yml`](docker-compose.yml) — Orchestrates `db` (`pgvector`), `redis`, `api`, `ingest` profile, and `frontend`.
  - [`DEPLOYMENT.md`](DEPLOYMENT.md) — Docker Compose, local fallback, and production deployment checklist.
  - [`docs/BUG_REVIEW.md`](docs/BUG_REVIEW.md) — Codebase bug and risk review (including legacy-row dedupe limitations).

---

## Configuration & Environment Variables

Copy `.env.example` to `.env` before running locally (`cp .env.example .env`). Never commit `.env` or secrets. Only variable names are listed below (see [`.env.example`](.env.example) and [`app/config.py`](app/config.py) / [`docker-compose.yml`](docker-compose.yml) for placeholder defaults):

- **Database & local JSON fallback**: `DATABASE_URL`, `USE_JSON_FALLBACK`, `JOBS_JSON_PATH`, `PREFERENCES_JSON_PATH`, `FEEDBACK_JSON_PATH`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`
- **Redis session memory**: `REDIS_URL`, `SESSION_TTL_SECONDS`
- **ATS fetcher settings**: `FETCH_TIMEOUT_SECONDS`, `FETCH_MAX_RETRIES`, `FETCH_DELAY_SECONDS`, `USER_AGENT`
- **Local embeddings**: `EMBEDDING_MODEL`, `EMBEDDING_DIM`, `EMBEDDING_CACHE_DIR`, `EMBEDDINGS_NPZ_PATH`
- **LLM agent**: `LLM_PROVIDER`, `OPENAI_API_KEY`, `OPENAI_MODEL`, `ANTHROPIC_API_KEY` *(note: currently unused in [`app/agent.py`](app/agent.py); only the OpenAI provider is wired for live tool calling while other settings run the mock planner)*
- **API, Security & Next.js frontend**: `API_HOST`, `API_PORT`, `API_AUTH_TOKEN` *(optional bearer / API key guard)*, `CORS_ORIGINS`, `NEXT_PUBLIC_API_URL` *(inlined into the frontend bundle at build time)*

---

## Setup & Run Commands

### Option A: Docker Compose (PostgreSQL + pgvector + Redis + API + Next.js)

```bash
cp .env.example .env
docker compose up -d --build
docker compose --profile ingest run --rm ingest
```

- API health check: `http://localhost:8000/health`
- Web UI: `http://localhost:3000`

### Option B: Local Python + Node.js (JSON & In-Memory Fallback Supported)

**Backend setup (Linux/macOS):**
```bash
cp .env.example .env
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m app.ingest
python -m app.embeddings
uvicorn app.api:app --reload
```

**Backend setup (Windows PowerShell):**
```powershell
Copy-Item .env.example .env
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m app.ingest
.\.venv\Scripts\python.exe -m app.embeddings
.\.venv\Scripts\uvicorn.exe app.api:app --reload
```

**Frontend setup:**
```bash
cd frontend
npm ci
npm run dev
```

Frontend verification commands:
```bash
cd frontend
npm run typecheck
npm run build
```

---

## Tests & Evaluations

### Test Suite

```bash
# Linux/macOS (with virtualenv activated)
pytest -v

# Windows PowerShell
.\.venv\Scripts\python.exe -m pytest -v
```

### Eval Suite Status

- **Live LLM Evaluation**: **Not yet run — no measured live LLM numbers exist yet.** See [`evals/RESULTS.md`](evals/RESULTS.md) for the exact results template. Once `LLM_PROVIDER` (set to OpenAI) and `OPENAI_API_KEY` are configured in `.env`, run:
  ```bash
  python -m evals.run_evals --live --live-embedder --write-results
  ```
- **Mock Agent Eval (`MOCK_AGENT_EVAL` — deterministic mock planner & deterministic eval embedder, NOT live LLM accuracy or live LLM latency)**:
  ```bash
  # Or with Windows venv: .\.venv\Scripts\python.exe -m evals.run_evals
  python -m evals.run_evals
  ```
  Measured in this run (`evals.run_evals`, `live_llm_accuracy_measured: false`): **55 / 55 mock cases passed** (`pass_rate: 1.0`, verifying deterministic tool routing, strict Pydantic v2 tool schemas, hybrid search filtering, and memory persistence — not real LLM accuracy).
- **Deterministic Ranking Check** (evaluates Precision@10 against locally ingested `data/jobs.json` rules in [`evals/ranking_cases.py`](evals/ranking_cases.py)):
  ```bash
  python -m evals.ranking_report
  ```
