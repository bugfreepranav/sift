# Sift

Sift is a tech job-matching platform prioritising startups and India/remote engineering roles.

## Stage 1 — Job Collection Pipeline

### Structure
- `app/fetchers/` (`base.py`, `greenhouse.py`, `lever.py`, `ashby.py`) — Public ATS JSON API fetchers with retries, timeouts, polite delays, HTML cleaning, and normalization.
- `app/models.py` — Pydantic v2 domain models.
- `app/filters.py` — Tech role filter (keeps software, data, ML, DevOps, security, QA; excludes sales, HR, finance, non-software engineering).
- `app/db.py` — PostgreSQL (`pgvector`) storage layer plus atomic `data/jobs.json` fallback when PostgreSQL/Docker is unavailable.
- `app/ingest.py` — Ingestion CLI (`python -m app.ingest`).
- `config/companies.yaml` — Live-verified company boards across Greenhouse, Lever, and Ashby.
- `tests/` — Unit and pipeline tests with saved sample API payloads.

### Setup & Run
1. Copy `.env.example` to `.env`.
2. Start PostgreSQL + pgvector if Docker is available:
   ```bash
   docker compose up -d db
   ```
   If Docker/PostgreSQL is unavailable and `USE_JSON_FALLBACK=true`, ingestion saves normalized jobs to `data/jobs.json`.
3. Install Python dependencies and run ingestion:
   ```bash
   pip install -r requirements.txt
   python -m app.ingest
   ```
4. Run tests:
   ```bash
   pytest -q
   ```
