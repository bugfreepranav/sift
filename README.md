# Sift

Sift is a tech job-matching platform prioritising startups and India/remote engineering roles.

## Stages 1–4 — Job Collection, Hybrid Search, FastAPI & Chat Agent

### Structure
- `app/fetchers/` (`base.py`, `greenhouse.py`, `lever.py`, `ashby.py`) — Public ATS JSON API fetchers with retries, timeouts, polite delays, HTML cleaning, and normalization.
- `app/models.py` — Pydantic v2 domain models.
- `app/filters.py` — Tech role filter (keeps software, data, ML, DevOps, security, QA; excludes sales, HR, finance, non-software engineering).
- `app/db.py` — PostgreSQL (`pgvector` HNSW + `tsvector` GIN) storage and hybrid search, plus atomic `data/jobs.json` fallback when PostgreSQL/Docker is unavailable.
- `app/embeddings.py` — Local `BAAI/bge-small-en-v1.5` embedding generator and incremental cache (`python -m app.embeddings`).
- `app/search.py` — Hybrid search (`tsvector`/BM25 + dense vector similarity merged via Reciprocal Rank Fusion).
- `app/memory.py` — Persistent user preferences (PostgreSQL / JSON fallback) and conversational session memory (Redis / in-memory fallback).
- `app/agent.py` — Chat agent with Pydantic v2 strict tools (`MockAgentPlanner` when `OPENAI_API_KEY` is unset).
- `app/personalization.py` — Rocchio relevance feedback from clicks, saves, dismissals, and dwell time.
- `app/api.py` — FastAPI server exposing `/health`, `/jobs`, `/jobs/search`, `/jobs/{job_id}`, `/chat`, `/preferences/{user_id}`, `/sessions/{session_id}`, and `/feedback`.
- `evals/` (`cases.py`, `run_evals.py`) & `.github/workflows/ci.yml` — 55-case eval suite (labeled as mock when no LLM key is set) and CI workflow.
- `frontend/` — Next.js App Router chat + hybrid job search UI with click/dwell feedback.
- `app/ingest.py` — Ingestion CLI (`python -m app.ingest`).
- `config/companies.yaml` — Live-verified company boards across Greenhouse, Lever, and Ashby.
- `tests/` — Unit and pipeline tests with saved sample API payloads.

### Setup & Run
1. Copy `.env.example` to `.env`.
2. Start PostgreSQL + pgvector if Docker is available:
   ```bash
   docker compose up -d db
   ```
   If Docker/PostgreSQL is unavailable and `USE_JSON_FALLBACK=true`, ingestion saves normalized jobs to `data/jobs.json` and vectors to `data/job_embeddings.npz`.
3. Install Python dependencies, ingest jobs, and index embeddings:
   ```bash
   pip install -r requirements.txt
   python -m app.ingest
   python -m app.embeddings
   ```
4. Run FastAPI locally:
   ```bash
   uvicorn app.api:app --reload
   ```
5. Run tests:
   ```bash
   pytest -q
   ```
